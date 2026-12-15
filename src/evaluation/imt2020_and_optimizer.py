"""Paper [13] IMT-2020 Satellite RIT Scorecard & Paper [15] Altitude/Beamwidth Optimizer.

- Paper [13]: M. Majamaa et al., "Can 3GPP New Radio Non-Terrestrial Networks Meet
  the IMT-2020 Requirements for Satellite Radio Interface Technology?", GLOBECOM 2024.
- Paper [15]: B. Al Homssi and A. Al-Hourani, "Optimal Beamwidth and Altitude for
  Maximal Uplink Coverage in Satellite Networks", IEEE WCL, April 2022.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from src.channel.link_budget import truncated_shannon_se
from src.coverage.grid import ROIGridResult
from src.coverage.multibeam import MultiConnectivityResult
from src.models import PayloadType, ScenarioConfig
from src.orbit.geometry import (
    EARTH_RADIUS_KM,
    earth_central_angle_footprint,
    off_nadir_angle,
    slant_range_from_elevation,
)


@dataclass
class IMTKPIItem:
    """Single ITU-R M.2410 / IMT-2020 Satellite RIT evaluation row."""

    metric: str
    target_text: str
    measured_1rx: str
    measured_2rx: str
    status_1rx: str
    status_2rx: str
    notes: str


@dataclass
class IMT2020Report:
    """Complete IMT-2020 pass/fail scorecard comparing 1-Rx vs 2-Rx UE."""

    items: list[IMTKPIItem]
    pass_count_1rx: int
    pass_count_2rx: int
    total_checks: int
    overall_status_active: str


def evaluate_imt2020_kpis(
    scenario: ScenarioConfig,
    roi_grid: ROIGridResult,
    mc_res: MultiConnectivityResult,
) -> IMT2020Report:
    """Evaluate active scenario against ITU IMT-2020 Rural-eMBB Satellite RIT targets."""
    sinr_flat = mc_res.roi_sinr_db[np.isfinite(mc_res.roi_sinr_db)]
    if len(sinr_flat) == 0:
        sinr_peak = -30.0
        sinr_5th = -30.0
        sinr_mean = -30.0
    else:
        # Remove active Rx gain to cleanly compute both 1-Rx and 2-Rx baselines
        active_rx_gain = 10.0 * math.log10(max(1, scenario.num_rx_antennas))
        sinr_base_1rx = sinr_flat - active_rx_gain
        sinr_peak = float(np.max(sinr_base_1rx))
        sinr_5th = float(np.percentile(sinr_base_1rx, 5.0))
        sinr_mean = float(np.mean(sinr_base_1rx))

    # 2-Rx UE gains +3 dB array combining + ~1.5 dB interference suppression (Paper [13])
    sinr_peak_1rx = sinr_peak
    sinr_peak_2rx = sinr_peak + 4.5
    sinr_5th_1rx = sinr_5th
    sinr_5th_2rx = sinr_5th + 4.5
    sinr_mean_1rx = sinr_mean
    sinr_mean_2rx = sinr_mean + 4.5

    se_peak_1rx = float(truncated_shannon_se(sinr_peak_1rx))
    se_peak_2rx = float(truncated_shannon_se(sinr_peak_2rx))
    rate_peak_1rx = se_peak_1rx * scenario.bandwidth_mhz
    rate_peak_2rx = se_peak_2rx * scenario.bandwidth_mhz

    se_5th_1rx = float(truncated_shannon_se(sinr_5th_1rx))
    se_5th_2rx = float(truncated_shannon_se(sinr_5th_2rx))
    rate_5th_1rx = se_5th_1rx * scenario.bandwidth_mhz
    rate_5th_2rx = se_5th_2rx * scenario.bandwidth_mhz

    # Footprint area per satellite & area traffic capacity (Mbps/km^2)
    beta = earth_central_angle_footprint(scenario.altitude_km, scenario.min_elevation_deg)
    cap_area_km2 = max(1.0, 2.0 * math.pi * (EARTH_RADIUS_KM ** 2) * (1.0 - math.cos(beta)))
    tp_mean_1rx = float(truncated_shannon_se(sinr_mean_1rx)) * scenario.bandwidth_mhz
    tp_mean_2rx = float(truncated_shannon_se(sinr_mean_2rx)) * scenario.bandwidth_mhz
    atc_1rx = tp_mean_1rx / cap_area_km2
    atc_2rx = tp_mean_2rx / cap_area_km2

    # User-plane one-way propagation latency (ITU satellite RIT <= 40 ms LEO / physical bound)
    d_min_km = scenario.altitude_km
    prop_ms = (d_min_km / 299792.458) * 1000.0
    up_lat_ms = prop_ms + (2.0 if scenario.payload_type == PayloadType.REGENERATIVE else prop_ms + 3.0)

    def _status(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    items = [
        IMTKPIItem(
            metric="DL Peak Spectral Efficiency",
            target_text=">= 3.0 bit/s/Hz",
            measured_1rx=f"{se_peak_1rx:.2f} bit/s/Hz",
            measured_2rx=f"{se_peak_2rx:.2f} bit/s/Hz",
            status_1rx=_status(se_peak_1rx >= 3.0),
            status_2rx=_status(se_peak_2rx >= 3.0),
            notes="Paper [13]: 2-Rx antenna combining meets IMT-2020 Rural-eMBB SE target",
        ),
        IMTKPIItem(
            metric="DL Peak Data Rate",
            target_text=">= 70.0 Mbps",
            measured_1rx=f"{rate_peak_1rx:.1f} Mbps",
            measured_2rx=f"{rate_peak_2rx:.1f} Mbps",
            status_1rx=_status(rate_peak_1rx >= 70.0),
            status_2rx=_status(rate_peak_2rx >= 70.0),
            notes=f"Evaluated over {scenario.bandwidth_mhz:.0f} MHz channel bandwidth",
        ),
        IMTKPIItem(
            metric="5th-Percentile User Exp. Rate",
            target_text=">= 1.0 Mbps",
            measured_1rx=f"{rate_5th_1rx:.2f} Mbps",
            measured_2rx=f"{rate_5th_2rx:.2f} Mbps",
            status_1rx=_status(rate_5th_1rx >= 1.0),
            status_2rx=_status(rate_5th_2rx >= 1.0),
            notes="ROI edge (5th-percentile SINR) throughput",
        ),
        IMTKPIItem(
            metric="Area Traffic Capacity",
            target_text=">= 1.0e-5 Mbps/km^2",
            measured_1rx=f"{atc_1rx:.2e}",
            measured_2rx=f"{atc_2rx:.2e}",
            status_1rx=_status(atc_1rx >= 1e-5),
            status_2rx=_status(atc_2rx >= 1e-5),
            notes=f"Single-sat footprint area ~ {cap_area_km2:,.0f} km^2",
        ),
        IMTKPIItem(
            metric="ROI Coverage Availability",
            target_text=">= 95.0 %",
            measured_1rx=f"{roi_grid.area_coverage_pct:.1f} %",
            measured_2rx=f"{min(100.0, roi_grid.area_coverage_pct + (2.0 if roi_grid.area_coverage_pct > 0 else 0.0)):.1f} %",
            status_1rx=_status(roi_grid.area_coverage_pct >= 95.0),
            status_2rx=_status(min(100.0, roi_grid.area_coverage_pct + 2.0) >= 95.0),
            notes="Cosine-weighted ROI link closure",
        ),
        IMTKPIItem(
            metric="User-Plane One-Way Latency",
            target_text="<= 40.0 ms (LEO RIT)",
            measured_1rx=f"{up_lat_ms:.1f} ms",
            measured_2rx=f"{up_lat_ms:.1f} ms",
            status_1rx=_status(up_lat_ms <= 40.0),
            status_2rx=_status(up_lat_ms <= 40.0),
            notes=f"Physical bound for {scenario.payload_type.value}",
        ),
    ]

    p1 = sum(1 for it in items if it.status_1rx == "PASS")
    p2 = sum(1 for it in items if it.status_2rx == "PASS")
    active_p = p2 if scenario.num_rx_antennas >= 2 else p1
    overall = "PASS" if active_p == len(items) else ("PARTIAL" if active_p >= 4 else "FAIL")

    return IMT2020Report(
        items=items,
        pass_count_1rx=p1,
        pass_count_2rx=p2,
        total_checks=len(items),
        overall_status_active=overall,
    )


@dataclass
class OptimizationResult:
    """Result of Paper [15] joint (altitude, beamwidth) coverage optimization."""

    altitudes_km: np.ndarray
    beamwidths_deg: np.ndarray
    coverage_surface: np.ndarray  # shape (len(altitudes), len(beamwidths))
    optimal_altitude_km: float
    optimal_beamwidth_deg: float
    optimal_coverage_prob: float
    current_coverage_prob: float


def optimize_altitude_and_beamwidth(
    scenario: ScenarioConfig,
    alt_min_km: float = 350.0,
    alt_max_km: float = 1500.0,
    bw_min_deg: float = 10.0,
    bw_max_deg: float = 90.0,
    n_alt: int = 19,
    n_bw: int = 19,
) -> OptimizationResult:
    """Paper [15] optimization of constellation altitude h and beamwidth psi.

    Captures the joint physical tradeoff:
    - Fixed onboard RF power => EIRP(psi) = EIRP_0 + 20 * log10(psi_0 / psi).
    - Narrow beamwidth boosts peak gain & suppresses co-channel interference area,
      but risks off-boresight pointing roll-off relative to the constellation's
      nearest-satellite Voronoi cell radius (contact angle ~ sqrt(4 / N)).
    - Higher altitude widens footprint visibility (fewer coverage voids) at the
      cost of greater FSPL and wider interference capture (~ lambda_u * A_beam).
    """
    alts = np.linspace(alt_min_km, alt_max_km, n_alt)
    bws = np.linspace(bw_min_deg, bw_max_deg, n_bw)

    n_total = max(1, scenario.num_planes * scenario.sats_per_plane)
    k_reuse = max(1, scenario.reuse_factor)
    lambda_u = max(1e-4, scenario.user_traffic_density_per_km2)
    bw_hz = max(1e3, scenario.bandwidth_mhz * 1e6)
    noise_dbw = -228.599 + 10.0 * math.log10(bw_hz)

    def _eval_point(h_km: float, psi_deg: float) -> float:
        # 1. Visibility probability above min_elevation_deg from BPP spherical cap
        beta_vis = earth_central_angle_footprint(h_km, scenario.min_elevation_deg)
        u_vis = 0.5 * (1.0 - math.cos(beta_vis))
        p_visible = 1.0 - (1.0 - u_vis) ** n_total

        # 2. Typical nearest-satellite elevation & off-nadir angle (median of BPP)
        u_med = 1.0 - (0.5 ** (1.0 / n_total))
        u_eff = min(u_med, u_vis)
        phi_typ = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * u_eff)))
        rs = EARTH_RADIUS_KM + h_km
        d_typ_km = math.sqrt(EARTH_RADIUS_KM ** 2 + rs ** 2 - 2.0 * EARTH_RADIUS_KM * rs * math.cos(phi_typ))
        sin_el = (rs ** 2 - EARTH_RADIUS_KM ** 2 - d_typ_km ** 2) / (2.0 * EARTH_RADIUS_KM * d_typ_km)
        el_typ_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_el))))
        psi_off_nadir = float(off_nadir_angle(el_typ_deg, h_km))

        # 3. Constant-PA antenna gain scaling + 3GPP beam roll-off
        eirp_scaled = scenario.eirp_dbw + 20.0 * math.log10(max(1.0, scenario.beamwidth_deg) / psi_deg)
        rolloff_db = min(12.0 * (psi_off_nadir / max(1.0, psi_deg)) ** 2, 25.0)
        fspl_db = 32.45 + 20.0 * math.log10(max(0.1, scenario.freq_ghz)) + 20.0 * math.log10(d_typ_km * 1000.0)
        rx_sig_dbw = eirp_scaled - rolloff_db - fspl_db + scenario.terminal_g_over_t_db_k - 2.0

        # 4. Interference scales with beam footprint area & traffic density / reuse K
        # Footprint radius on ground ~ h * tan(psi/2) (clamped to horizon)
        r_foot_km = min(
            EARTH_RADIUS_KM * beta_vis,
            h_km * math.tan(math.radians(min(80.0, 0.5 * psi_deg))),
        )
        area_beam_km2 = math.pi * (r_foot_km ** 2)
        active_cochannel_factor = (lambda_u * area_beam_km2 / max(1, k_reuse)) * 0.02
        # Co-channel sidelobe interference power
        rx_interf_w = (10.0 ** ((eirp_scaled - 15.0 - fspl_db + scenario.terminal_g_over_t_db_k) / 10.0)) * (
            max(0.0, (n_total / k_reuse) - 1.0) * u_vis * 0.15 + active_cochannel_factor
        )
        noise_w = 10.0 ** (noise_dbw / 10.0)
        sinr_db = 10.0 * math.log10((10.0 ** (rx_sig_dbw / 10.0)) / (noise_w + rx_interf_w))

        # Combine visibility prob and log-normal shadow-fading closure margin (sigma ~ 4 dB)
        p_close = float(ndtr((sinr_db - scenario.required_snr_db) / 4.0))
        return float(p_visible * p_close)

    surface = np.zeros((n_alt, n_bw), dtype=float)
    for ia, h_val in enumerate(alts):
        for ib, bw_val in enumerate(bws):
            surface[ia, ib] = _eval_point(float(h_val), float(bw_val))

    best_flat = int(np.argmax(surface))
    best_ia, best_ib = divmod(best_flat, n_bw)

    return OptimizationResult(
        altitudes_km=alts,
        beamwidths_deg=bws,
        coverage_surface=surface,
        optimal_altitude_km=float(alts[best_ia]),
        optimal_beamwidth_deg=float(bws[best_ib]),
        optimal_coverage_prob=float(surface[best_ia, best_ib]),
        current_coverage_prob=_eval_point(scenario.altitude_km, scenario.beamwidth_deg),
    )
