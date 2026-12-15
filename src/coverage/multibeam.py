"""Multi-beam co-channel SINR & NTN+TN multi-connectivity analysis (Papers [3], [4])."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.channel.link_budget import compute_link_budget_vectorized
from src.models import SatelliteState, ScenarioConfig, TERMINAL_PRESETS
from src.orbit.geometry import compute_link_geometry_matrix


@dataclass
class MultiConnectivityResult:
    """Snapshot SINR, dual-satellite diversity, and hybrid NTN+TN metrics."""

    serving_snr_db: float
    serving_sinr_db: float
    cochannel_interferers: int
    visible_sat_count: int
    dual_sat_available: bool
    differential_delay_ms: float | None
    recommended_rlc_buffer_ms: float
    terrestrial_stations: list[tuple[float, float]]
    terrestrial_covered_mask_2d: np.ndarray
    ntn_only_coverage_pct: float
    hybrid_ntn_tn_coverage_pct: float
    dual_sat_roi_pct: float
    roi_sinr_db: np.ndarray


def generate_terrestrial_gnbs(scenario: ScenarioConfig, count: int = 12) -> list[tuple[float, float]]:
    """Create deterministic terrestrial 5G gNB urban clusters inside the ROI (Paper [4])."""
    rng = np.random.default_rng(2026)
    # Place 1 gNB right near target city + clustered metro nodes across ROI
    gnbs = [(scenario.target_lat + 0.05, scenario.target_lon - 0.04)]
    for _ in range(max(0, count - 1)):
        lat = float(rng.uniform(scenario.lat_min + 1.0, scenario.lat_max - 1.0))
        lon = float(rng.uniform(scenario.lon_min + 1.0, scenario.lon_max - 1.0))
        gnbs.append((lat, lon))
    return gnbs


def evaluate_multibeam_and_connectivity(
    scenario: ScenarioConfig,
    sat_states: list[SatelliteState],
    lats_2d: np.ndarray,
    lons_2d: np.ndarray,
    steered_beam: bool = True,
    sidelobe_suppression_db: float = 15.0,
) -> MultiConnectivityResult:
    """Evaluate co-channel SINR, NTN dual-connectivity, and hybrid NTN+TN coverage."""
    grid_shape = lats_2d.shape
    flat_lats = lats_2d.ravel()
    flat_lons = lons_2d.ravel()
    m_pts = len(flat_lats)

    gnbs = generate_terrestrial_gnbs(scenario, count=14) if scenario.enable_terrestrial_layer else []
    # Terrestrial 5G coverage radius ~ 35 km (approx 0.35 deg) for macro/rural cluster visualization
    tn_cov_flat = np.zeros(m_pts, dtype=bool)
    if gnbs:
        for glat, glon in gnbs:
            d_deg = np.sqrt((flat_lats - glat) ** 2 + ((flat_lons - glon) * np.cos(np.radians(glat))) ** 2)
            tn_cov_flat |= d_deg <= 0.85

    if not sat_states:
        return MultiConnectivityResult(
            serving_snr_db=float("nan"),
            serving_sinr_db=float("nan"),
            cochannel_interferers=0,
            visible_sat_count=0,
            dual_sat_available=False,
            differential_delay_ms=None,
            recommended_rlc_buffer_ms=0.0,
            terrestrial_stations=gnbs,
            terrestrial_covered_mask_2d=tn_cov_flat.reshape(grid_shape),
            ntn_only_coverage_pct=0.0,
            hybrid_ntn_tn_coverage_pct=100.0 * float(np.mean(tn_cov_flat)),
            dual_sat_roi_pct=0.0,
            roi_sinr_db=np.full(grid_shape, np.nan),
        )

    sat_ecef = np.array([s.ecef_km for s in sat_states], dtype=float)
    sat_vel = np.array([s.vel_ecef_km_s for s in sat_states], dtype=float)
    term_prof = TERMINAL_PRESETS[scenario.terminal_type]
    rx_array_gain_db = 10.0 * np.log10(max(1, scenario.num_rx_antennas))
    g_over_t_eff = scenario.terminal_g_over_t_db_k + rx_array_gain_db

    # 1. Target terminal dual-connectivity & SINR
    t_geom = compute_link_geometry_matrix(
        ground_lats_deg=np.array([scenario.target_lat]),
        ground_lons_deg=np.array([scenario.target_lon]),
        sat_ecef_km=sat_ecef,
        sat_vel_ecef_km_s=sat_vel,
        freq_hz=scenario.freq_ghz * 1e9,
    )
    t_els = t_geom["elevation_deg"][0]
    t_vis = np.where(t_els >= scenario.min_elevation_deg)[0]
    t_vis_sorted = t_vis[np.argsort(-t_els[t_vis])]

    t_snr = float("nan")
    t_sinr = float("nan")
    co_cnt = 0
    diff_delay = None
    if len(t_vis_sorted) > 0:
        res_t = compute_link_budget_vectorized(
            elevation_deg=t_els[t_vis_sorted],
            slant_range_km=t_geom["slant_range_km"][0, t_vis_sorted],
            off_nadir_deg=t_geom["off_nadir_deg"][0, t_vis_sorted],
            lat_deg=np.full(len(t_vis_sorted), scenario.target_lat),
            lon_deg=np.full(len(t_vis_sorted), scenario.target_lon),
            freq_ghz=scenario.freq_ghz,
            bandwidth_mhz=scenario.bandwidth_mhz,
            eirp_dbw=scenario.eirp_dbw,
            beamwidth_deg=scenario.beamwidth_deg,
            terminal_profile=term_prof,
            terminal_g_over_t_override=g_over_t_eff,
            environment=scenario.environment,
            required_snr_db=scenario.required_snr_db,
            rain_unavailability_pct=scenario.rain_unavailability_pct,
            channel_condition=scenario.channel_condition,
            steered_beam=steered_beam,
        )
        t_snr = float(res_t["snr_db"][0])
        best_idx = int(t_vis_sorted[0])
        k_reuse = max(1, scenario.reuse_factor)
        best_color = best_idx % k_reuse
        co_mask = np.array([(int(idx) != best_idx) and (int(idx) % k_reuse == best_color) for idx in t_vis_sorted])
        co_cnt = int(np.sum(co_mask))
        if co_cnt > 0:
            s_lin = 10.0 ** (t_snr / 10.0)
            i_lin = float(np.sum((10.0 ** (res_t["snr_db"][co_mask] / 10.0)) * (10.0 ** (-sidelobe_suppression_db / 10.0))))
            t_sinr = 10.0 * np.log10(max(s_lin / (1.0 + i_lin), 1e-12))
        else:
            t_sinr = t_snr

        if len(t_vis_sorted) >= 2:
            d0 = float(t_geom["one_way_delay_ms"][0, t_vis_sorted[0]])
            d1 = float(t_geom["one_way_delay_ms"][0, t_vis_sorted[1]])
            diff_delay = abs(d0 - d1)

    # 2. ROI Grid Co-channel SINR & Dual-Connectivity
    g_geom = compute_link_geometry_matrix(
        ground_lats_deg=flat_lats,
        ground_lons_deg=flat_lons,
        sat_ecef_km=sat_ecef,
        sat_vel_ecef_km_s=sat_vel,
        freq_hz=scenario.freq_ghz * 1e9,
    )
    el_mat = g_geom["elevation_deg"]  # (M, N)
    vis_mat = el_mat >= scenario.min_elevation_deg
    vis_counts = np.sum(vis_mat, axis=1)
    dual_roi_pct = 100.0 * float(np.mean(vis_counts >= 2))

    best_sat_per_pt = np.argmax(el_mat, axis=1)
    has_vis = vis_counts > 0
    roi_sinr_flat = np.full(m_pts, np.nan)

    if np.any(has_vis):
        pts_v = np.where(has_vis)[0]
        b_sats = best_sat_per_pt[pts_v]
        res_best = compute_link_budget_vectorized(
            elevation_deg=el_mat[pts_v, b_sats],
            slant_range_km=g_geom["slant_range_km"][pts_v, b_sats],
            off_nadir_deg=g_geom["off_nadir_deg"][pts_v, b_sats],
            lat_deg=flat_lats[pts_v],
            lon_deg=flat_lons[pts_v],
            freq_ghz=scenario.freq_ghz,
            bandwidth_mhz=scenario.bandwidth_mhz,
            eirp_dbw=scenario.eirp_dbw,
            beamwidth_deg=scenario.beamwidth_deg,
            terminal_profile=term_prof,
            terminal_g_over_t_override=g_over_t_eff,
            environment=scenario.environment,
            required_snr_db=scenario.required_snr_db,
            rain_unavailability_pct=scenario.rain_unavailability_pct,
            channel_condition=scenario.channel_condition,
            steered_beam=steered_beam,
        )
        # Estimate interference from co-color visible satellites via FSPL + sidelobe ratio
        k_reuse = max(1, scenario.reuse_factor)
        sat_colors = np.arange(len(sat_states)) % k_reuse
        sidelobe_lin = 10.0 ** (-sidelobe_suppression_db / 10.0)
        sinr_vals = np.empty(len(pts_v), dtype=float)
        for idx_i, pt in enumerate(pts_v):
            b_sat = b_sats[idx_i]
            s_snr_db = float(res_best["snr_db"][idx_i])
            s_lin = 10.0 ** (s_snr_db / 10.0)
            co_sats = np.where(vis_mat[pt] & (sat_colors == sat_colors[b_sat]) & (np.arange(len(sat_states)) != b_sat))[0]
            if len(co_sats) > 0:
                d_b = g_geom["slant_range_km"][pt, b_sat]
                d_co = g_geom["slant_range_km"][pt, co_sats]
                inr_sum = float(np.sum(s_lin * ((d_b / np.maximum(d_co, 1.0)) ** 2) * sidelobe_lin))
                sinr_vals[idx_i] = 10.0 * np.log10(max(s_lin / (1.0 + inr_sum), 1e-12))
            else:
                sinr_vals[idx_i] = s_snr_db
        roi_sinr_flat[pts_v] = sinr_vals

    ntn_closed = has_vis & (roi_sinr_flat >= scenario.required_snr_db)
    hybrid_closed = ntn_closed | tn_cov_flat
    cos_w = np.maximum(np.cos(np.radians(flat_lats)), 0.05)
    ntn_pct = 100.0 * float(np.sum(cos_w * ntn_closed) / np.sum(cos_w))
    hybrid_pct = 100.0 * float(np.sum(cos_w * hybrid_closed) / np.sum(cos_w))

    rec_buf = (diff_delay * 1.5 + 5.0) if diff_delay is not None else 0.0

    return MultiConnectivityResult(
        serving_snr_db=t_snr,
        serving_sinr_db=t_sinr,
        cochannel_interferers=co_cnt,
        visible_sat_count=int(len(t_vis_sorted)),
        dual_sat_available=len(t_vis_sorted) >= 2,
        differential_delay_ms=diff_delay,
        recommended_rlc_buffer_ms=rec_buf,
        terrestrial_stations=gnbs,
        terrestrial_covered_mask_2d=tn_cov_flat.reshape(grid_shape),
        ntn_only_coverage_pct=ntn_pct,
        hybrid_ntn_tn_coverage_pct=hybrid_pct,
        dual_sat_roi_pct=dual_roi_pct,
        roi_sinr_db=roi_sinr_flat.reshape(grid_shape),
    )
