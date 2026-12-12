"""Regional grid and target-terminal coverage evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.channel.link_budget import (
    LinkBudgetResult,
    compute_link_budget,
    compute_link_budget_vectorized,
)
from src.models import SatelliteState, SatelliteVisibility, ScenarioConfig, TERMINAL_PRESETS
from src.orbit.geometry import compute_link_geometry_matrix


@dataclass
class TargetEvaluation:
    """Target ground-station visibility list and best-serving link budget."""

    all_satellites: list[SatelliteVisibility]
    visible_satellites: list[SatelliteVisibility]
    serving_satellite: SatelliteVisibility | None
    link_budget: LinkBudgetResult | None


@dataclass
class ROIGridResult:
    """2D regional evaluation arrays over the configured Region of Interest."""

    lats_1d: np.ndarray
    lons_1d: np.ndarray
    lats_2d: np.ndarray
    lons_2d: np.ndarray
    best_elevation_deg: np.ndarray
    visible_count: np.ndarray
    snr_db: np.ndarray
    link_margin_db: np.ndarray
    coverage_prob_sf: np.ndarray
    throughput_mbps: np.ndarray
    area_coverage_pct: float
    mean_snr_db: float
    mean_visible_sats: float
    mean_throughput_mbps: float


def evaluate_target_terminal(
    scenario: ScenarioConfig,
    sat_states: list[SatelliteState],
    steered_beam: bool = True,
) -> TargetEvaluation:
    """Compute visibility and Paper [5] link budget at the target ground terminal."""
    if not sat_states:
        return TargetEvaluation([], [], None, None)

    sat_ecef = np.array([s.ecef_km for s in sat_states], dtype=float)
    sat_vel = np.array([s.vel_ecef_km_s for s in sat_states], dtype=float)
    geom = compute_link_geometry_matrix(
        ground_lats_deg=np.array([scenario.target_lat]),
        ground_lons_deg=np.array([scenario.target_lon]),
        sat_ecef_km=sat_ecef,
        sat_vel_ecef_km_s=sat_vel,
        freq_hz=scenario.freq_ghz * 1e9,
    )

    el_arr = geom["elevation_deg"][0]
    az_arr = geom["azimuth_deg"][0]
    rng_arr = geom["slant_range_km"][0]
    off_arr = geom["off_nadir_deg"][0]
    del_arr = geom["one_way_delay_ms"][0]
    dop_arr = geom["doppler_shift_khz"][0]

    all_vis: list[SatelliteVisibility] = []
    for idx, sat in enumerate(sat_states):
        el_val = float(el_arr[idx])
        all_vis.append(
            SatelliteVisibility(
                sat_id=sat.sat_id,
                name=sat.name,
                sub_lat_deg=sat.lat_deg,
                sub_lon_deg=sat.lon_deg,
                alt_km=sat.alt_km,
                elevation_deg=el_val,
                azimuth_deg=float(az_arr[idx]),
                slant_range_km=float(rng_arr[idx]),
                off_nadir_deg=float(off_arr[idx]),
                one_way_delay_ms=float(del_arr[idx]),
                doppler_shift_khz=float(dop_arr[idx]),
                is_visible=el_val >= scenario.min_elevation_deg,
            )
        )

    all_vis.sort(key=lambda s: s.elevation_deg, reverse=True)
    visible = [s for s in all_vis if s.is_visible]
    serving = visible[0] if visible else (all_vis[0] if all_vis else None)

    lb: LinkBudgetResult | None = None
    if serving is not None and serving.elevation_deg > 0.0:
        term_prof = TERMINAL_PRESETS[scenario.terminal_type]
        lb = compute_link_budget(
            elevation_deg=serving.elevation_deg,
            slant_range_km=serving.slant_range_km,
            off_nadir_deg=serving.off_nadir_deg,
            lat_deg=scenario.target_lat,
            lon_deg=scenario.target_lon,
            freq_ghz=scenario.freq_ghz,
            bandwidth_mhz=scenario.bandwidth_mhz,
            eirp_dbw=scenario.eirp_dbw,
            beamwidth_deg=scenario.beamwidth_deg,
            terminal_profile=term_prof,
            terminal_g_over_t_override=scenario.terminal_g_over_t_db_k,
            environment=scenario.environment,
            required_snr_db=scenario.required_snr_db,
            rain_unavailability_pct=scenario.rain_unavailability_pct,
            channel_condition=scenario.channel_condition,
            steered_beam=steered_beam,
        )

    return TargetEvaluation(
        all_satellites=all_vis,
        visible_satellites=visible,
        serving_satellite=serving,
        link_budget=lb,
    )


def evaluate_roi_grid(
    scenario: ScenarioConfig,
    sat_states: list[SatelliteState],
    grid_n: int = 18,
    steered_beam: bool = True,
) -> ROIGridResult:
    """Evaluate spatial SNR, link margin, visibility count, and coverage over ROI."""
    lats_1d = np.linspace(scenario.lat_min, scenario.lat_max, grid_n)
    lons_1d = np.linspace(scenario.lon_min, scenario.lon_max, grid_n)
    lons_2d, lats_2d = np.meshgrid(lons_1d, lats_1d)
    flat_lats = lats_2d.ravel()
    flat_lons = lons_2d.ravel()
    m_pts = len(flat_lats)

    if not sat_states:
        nan_grid = np.full((grid_n, grid_n), np.nan)
        zeros_grid = np.zeros((grid_n, grid_n))
        return ROIGridResult(
            lats_1d=lats_1d,
            lons_1d=lons_1d,
            lats_2d=lats_2d,
            lons_2d=lons_2d,
            best_elevation_deg=nan_grid,
            visible_count=zeros_grid,
            snr_db=nan_grid,
            link_margin_db=nan_grid,
            coverage_prob_sf=zeros_grid,
            throughput_mbps=zeros_grid,
            area_coverage_pct=0.0,
            mean_snr_db=float("nan"),
            mean_visible_sats=0.0,
            mean_throughput_mbps=0.0,
        )

    sat_ecef = np.array([s.ecef_km for s in sat_states], dtype=float)
    sat_vel = np.array([s.vel_ecef_km_s for s in sat_states], dtype=float)
    geom = compute_link_geometry_matrix(
        ground_lats_deg=flat_lats,
        ground_lons_deg=flat_lons,
        sat_ecef_km=sat_ecef,
        sat_vel_ecef_km_s=sat_vel,
        freq_hz=scenario.freq_ghz * 1e9,
    )

    el_mat = geom["elevation_deg"]  # (M, N)
    vis_mask = el_mat >= scenario.min_elevation_deg
    vis_count_flat = np.sum(vis_mask, axis=1).astype(float)

    best_idx = np.argmax(el_mat, axis=1)
    row_idx = np.arange(m_pts)
    best_el_flat = el_mat[row_idx, best_idx]
    best_rng_flat = geom["slant_range_km"][row_idx, best_idx]
    best_off_flat = geom["off_nadir_deg"][row_idx, best_idx]
    has_vis = vis_count_flat > 0

    snr_flat = np.full(m_pts, np.nan)
    margin_flat = np.full(m_pts, np.nan)
    cov_flat = np.zeros(m_pts, dtype=float)
    tp_flat = np.zeros(m_pts, dtype=float)

    if np.any(has_vis):
        term_prof = TERMINAL_PRESETS[scenario.terminal_type]
        res = compute_link_budget_vectorized(
            elevation_deg=best_el_flat[has_vis],
            slant_range_km=best_rng_flat[has_vis],
            off_nadir_deg=best_off_flat[has_vis],
            lat_deg=flat_lats[has_vis],
            lon_deg=flat_lons[has_vis],
            freq_ghz=scenario.freq_ghz,
            bandwidth_mhz=scenario.bandwidth_mhz,
            eirp_dbw=scenario.eirp_dbw,
            beamwidth_deg=scenario.beamwidth_deg,
            terminal_profile=term_prof,
            terminal_g_over_t_override=scenario.terminal_g_over_t_db_k,
            environment=scenario.environment,
            required_snr_db=scenario.required_snr_db,
            rain_unavailability_pct=scenario.rain_unavailability_pct,
            channel_condition=scenario.channel_condition,
            steered_beam=steered_beam,
        )
        snr_flat[has_vis] = res["snr_db"]
        margin_flat[has_vis] = res["link_margin_db"]
        cov_flat[has_vis] = res["coverage_prob_sf"]
        tp_flat[has_vis] = res["throughput_mbps"]

    best_el_masked = np.where(has_vis, best_el_flat, np.nan)

    # Cosine-latitude weighted area coverage (link closes when visible AND margin >= 0)
    cos_weights = np.maximum(np.cos(np.radians(flat_lats)), 0.05)
    closed_mask = has_vis & (margin_flat >= 0.0)
    area_cov_pct = 100.0 * float(np.sum(cos_weights * closed_mask) / np.sum(cos_weights))

    mean_snr = float(np.nanmean(snr_flat)) if np.any(has_vis) else float("nan")

    return ROIGridResult(
        lats_1d=lats_1d,
        lons_1d=lons_1d,
        lats_2d=lats_2d,
        lons_2d=lons_2d,
        best_elevation_deg=best_el_masked.reshape(grid_n, grid_n),
        visible_count=vis_count_flat.reshape(grid_n, grid_n),
        snr_db=snr_flat.reshape(grid_n, grid_n),
        link_margin_db=margin_flat.reshape(grid_n, grid_n),
        coverage_prob_sf=cov_flat.reshape(grid_n, grid_n),
        throughput_mbps=tp_flat.reshape(grid_n, grid_n),
        area_coverage_pct=area_cov_pct,
        mean_snr_db=mean_snr,
        mean_visible_sats=float(np.mean(vis_count_flat)),
        mean_throughput_mbps=float(np.mean(tp_flat)),
    )
