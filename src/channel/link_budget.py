"""Paper [5] 3GPP NTN link-budget engine combining TR 38.811 & ITU-Rpy models."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from src.channel.atmospheric import (
    compute_atmospheric_losses_grid,
    compute_atmospheric_losses_point,
)
from src.channel.tr38811 import (
    clutter_and_shadow_params,
    free_space_path_loss_db,
    los_probability,
    scintillation_loss_db,
)
from src.models import EnvironmentType, TerminalProfile

K_BOLTZMANN_DBW_K_HZ = -228.599


@dataclass
class LinkBudgetResult:
    """Detailed single-link RF link budget breakdown (3GPP TR 38.811 + ITU-R)."""

    elevation_deg: float
    slant_range_km: float
    off_nadir_deg: float
    eirp_dbw: float
    beam_rolloff_loss_db: float
    effective_eirp_dbw: float
    fspl_db: float
    los_probability: float
    clutter_loss_nlos_db: float
    clutter_loss_applied_db: float
    sigma_sf_los_db: float
    sigma_sf_nlos_db: float
    sigma_sf_applied_db: float
    gas_loss_db: float
    cloud_loss_db: float
    rain_loss_db: float
    scintillation_loss_db: float
    atmospheric_total_db: float
    total_path_loss_los_db: float
    total_path_loss_nlos_db: float
    total_path_loss_db: float
    terminal_g_over_t_db_k: float
    impl_pol_loss_db: float
    c_over_n0_db_hz: float
    bandwidth_mhz: float
    snr_los_db: float
    snr_nlos_db: float
    snr_db: float
    required_snr_db: float
    link_margin_db: float
    coverage_prob_sf: float
    spectral_efficiency_bps_hz: float
    estimated_throughput_mbps: float
    shannon_capacity_mbps: float


def beam_rolloff_loss_db(
    off_nadir_deg: np.ndarray | float,
    beamwidth_deg: float,
    steered_beam: bool = True,
    max_rolloff_db: float = 25.0,
) -> np.ndarray:
    """Compute satellite antenna off-boresight roll-off [dB].

    When ``steered_beam`` is True (multi-beam steered toward UE), roll-off is 0 dB.
    Otherwise uses the 3GPP TR 38.811 / TR 36.873 parabolic pattern:
    A(theta) = min(12 * (theta / theta_3dB)^2, max_rolloff_db).
    """
    psi = np.asarray(off_nadir_deg, dtype=float)
    if steered_beam:
        return np.zeros_like(psi, dtype=float)
    bw = max(0.5, float(beamwidth_deg))
    return np.minimum(12.0 * (psi / bw) ** 2, max_rolloff_db)


def truncated_shannon_se(snr_db: np.ndarray | float, efficiency: float = 0.75, max_se: float = 6.0) -> np.ndarray:
    """3GPP-style attenuated & capped Shannon spectral efficiency [bps/Hz]."""
    snr_arr = np.asarray(snr_db, dtype=float)
    snr_lin = np.power(10.0, np.clip(snr_arr, -30.0, 60.0) / 10.0)
    raw = efficiency * np.log2(1.0 + snr_lin)
    return np.where(snr_arr >= -10.0, np.minimum(raw, max_se), 0.0)


def compute_link_budget(
    elevation_deg: float,
    slant_range_km: float,
    off_nadir_deg: float,
    lat_deg: float,
    lon_deg: float,
    freq_ghz: float,
    bandwidth_mhz: float,
    eirp_dbw: float,
    beamwidth_deg: float,
    terminal_profile: TerminalProfile,
    terminal_g_over_t_override: float | None,
    environment: EnvironmentType,
    required_snr_db: float = 3.0,
    rain_unavailability_pct: float = 1.0,
    channel_condition: str = "Expected (LoS/NLoS Blend)",
    steered_beam: bool = True,
    interpolate_tables: bool = False,
) -> LinkBudgetResult:
    """Compute complete 3GPP TR 38.811 + ITU-Rpy downlink link budget for a ground point."""
    el = float(np.clip(elevation_deg, 0.0, 90.0))
    d_km = max(1e-3, float(slant_range_km))
    g_over_t = float(
        terminal_profile.g_over_t_db_k
        if terminal_g_over_t_override is None
        else terminal_g_over_t_override
    )
    ant_diam_m = 0.6 if terminal_profile.terminal_type.value == "VSAT" else 0.05

    rolloff = float(beam_rolloff_loss_db(off_nadir_deg, beamwidth_deg, steered_beam=steered_beam))
    eff_eirp = eirp_dbw - rolloff

    fspl = float(free_space_path_loss_db(d_km, freq_ghz))
    p_los = float(los_probability(el, environment, interpolate=interpolate_tables))
    sig_los, sig_nlos, cl_nlos = clutter_and_shadow_params(
        el, environment, freq_ghz, interpolate=interpolate_tables
    )
    sig_los_f, sig_nlos_f, cl_nlos_f = float(sig_los), float(sig_nlos), float(cl_nlos)

    atm = compute_atmospheric_losses_point(
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        freq_ghz=freq_ghz,
        elevation_deg=el,
        unavailability_pct=rain_unavailability_pct,
        antenna_diameter_m=ant_diam_m,
    )
    scint_3gpp = float(scintillation_loss_db(el, freq_ghz, lat_deg))
    # Gas + rain + cloud from ITU-Rpy + 3GPP TR 38.811 Clause 6.6.6 scintillation
    atm_total = atm["gas_db"] + atm["cloud_db"] + atm["rain_db"] + scint_3gpp

    pl_los = fspl + atm_total
    pl_nlos = fspl + cl_nlos_f + atm_total

    if channel_condition == "Force LoS":
        cl_applied = 0.0
        sig_applied = sig_los_f
        pl_total = pl_los
    elif channel_condition == "Force NLoS":
        cl_applied = cl_nlos_f
        sig_applied = sig_nlos_f
        pl_total = pl_nlos
    else:
        cl_applied = (1.0 - p_los) * cl_nlos_f
        sig_applied = math.sqrt(p_los * sig_los_f ** 2 + (1.0 - p_los) * sig_nlos_f ** 2)
        pl_total = fspl + cl_applied + atm_total

    impl_pol = terminal_profile.implementation_loss_db + terminal_profile.polarization_loss_db
    bw_hz = max(1e3, bandwidth_mhz * 1e6)
    bw_db_hz = 10.0 * math.log10(bw_hz)

    def _snr_from_pl(pl_val: float) -> tuple[float, float]:
        cn0 = eff_eirp - pl_val + g_over_t - impl_pol - K_BOLTZMANN_DBW_K_HZ
        return cn0, cn0 - bw_db_hz

    cn0, snr = _snr_from_pl(pl_total)
    _, snr_los = _snr_from_pl(pl_los)
    _, snr_nlos = _snr_from_pl(pl_nlos)
    margin = snr - required_snr_db

    # Log-normal shadow fading coverage probability P(SNR + SF >= SNR_req)
    if channel_condition == "Force LoS":
        p_cov_sf = float(ndtr((snr_los - required_snr_db) / max(sig_los_f, 1e-6)))
    elif channel_condition == "Force NLoS":
        p_cov_sf = float(ndtr((snr_nlos - required_snr_db) / max(sig_nlos_f, 1e-6)))
    else:
        p_cov_los = float(ndtr((snr_los - required_snr_db) / max(sig_los_f, 1e-6)))
        p_cov_nlos = float(ndtr((snr_nlos - required_snr_db) / max(sig_nlos_f, 1e-6)))
        p_cov_sf = p_los * p_cov_los + (1.0 - p_los) * p_cov_nlos

    se = float(truncated_shannon_se(snr))
    est_tp = se * bandwidth_mhz
    shannon_tp = math.log2(1.0 + 10.0 ** (max(-30.0, snr) / 10.0)) * bandwidth_mhz

    return LinkBudgetResult(
        elevation_deg=el,
        slant_range_km=d_km,
        off_nadir_deg=float(off_nadir_deg),
        eirp_dbw=eirp_dbw,
        beam_rolloff_loss_db=rolloff,
        effective_eirp_dbw=eff_eirp,
        fspl_db=fspl,
        los_probability=p_los,
        clutter_loss_nlos_db=cl_nlos_f,
        clutter_loss_applied_db=cl_applied,
        sigma_sf_los_db=sig_los_f,
        sigma_sf_nlos_db=sig_nlos_f,
        sigma_sf_applied_db=sig_applied,
        gas_loss_db=atm["gas_db"],
        cloud_loss_db=atm["cloud_db"],
        rain_loss_db=atm["rain_db"],
        scintillation_loss_db=scint_3gpp,
        atmospheric_total_db=atm_total,
        total_path_loss_los_db=pl_los,
        total_path_loss_nlos_db=pl_nlos,
        total_path_loss_db=pl_total,
        terminal_g_over_t_db_k=g_over_t,
        impl_pol_loss_db=impl_pol,
        c_over_n0_db_hz=cn0,
        bandwidth_mhz=bandwidth_mhz,
        snr_los_db=snr_los,
        snr_nlos_db=snr_nlos,
        snr_db=snr,
        required_snr_db=required_snr_db,
        link_margin_db=margin,
        coverage_prob_sf=p_cov_sf,
        spectral_efficiency_bps_hz=se,
        estimated_throughput_mbps=est_tp,
        shannon_capacity_mbps=shannon_tp,
    )


def compute_link_budget_vectorized(
    elevation_deg: np.ndarray,
    slant_range_km: np.ndarray,
    off_nadir_deg: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    freq_ghz: float,
    bandwidth_mhz: float,
    eirp_dbw: float,
    beamwidth_deg: float,
    terminal_profile: TerminalProfile,
    terminal_g_over_t_override: float | None,
    environment: EnvironmentType,
    required_snr_db: float = 3.0,
    rain_unavailability_pct: float = 1.0,
    channel_condition: str = "Expected (LoS/NLoS Blend)",
    steered_beam: bool = True,
) -> dict[str, np.ndarray]:
    """Vectorized 3GPP TR 38.811 + ITU-Rpy evaluation across an array of links."""
    el = np.clip(np.asarray(elevation_deg, dtype=float), 0.0, 90.0)
    d_km = np.maximum(np.asarray(slant_range_km, dtype=float), 1e-3)
    g_over_t = float(
        terminal_profile.g_over_t_db_k
        if terminal_g_over_t_override is None
        else terminal_g_over_t_override
    )
    ant_diam_m = 0.6 if terminal_profile.terminal_type.value == "VSAT" else 0.05

    rolloff = beam_rolloff_loss_db(off_nadir_deg, beamwidth_deg, steered_beam=steered_beam)
    eff_eirp = eirp_dbw - rolloff

    fspl = free_space_path_loss_db(d_km, freq_ghz)
    p_los = los_probability(el, environment, interpolate=False)
    sig_los, sig_nlos, cl_nlos = clutter_and_shadow_params(el, environment, freq_ghz, interpolate=False)

    atm = compute_atmospheric_losses_grid(
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        freq_ghz=freq_ghz,
        elevation_deg=el,
        unavailability_pct=rain_unavailability_pct,
        antenna_diameter_m=ant_diam_m,
    )
    scint_3gpp = scintillation_loss_db(el, freq_ghz, lat_deg)
    atm_total = atm["gas_db"] + atm["cloud_db"] + atm["rain_db"] + scint_3gpp

    pl_los = fspl + atm_total
    pl_nlos = fspl + cl_nlos + atm_total
    if channel_condition == "Force LoS":
        pl_total = pl_los
    elif channel_condition == "Force NLoS":
        pl_total = pl_nlos
    else:
        pl_total = fspl + (1.0 - p_los) * cl_nlos + atm_total

    impl_pol = terminal_profile.implementation_loss_db + terminal_profile.polarization_loss_db
    bw_db_hz = 10.0 * math.log10(max(1e3, bandwidth_mhz * 1e6))

    snr_los = eff_eirp - pl_los + g_over_t - impl_pol - K_BOLTZMANN_DBW_K_HZ - bw_db_hz
    snr_nlos = eff_eirp - pl_nlos + g_over_t - impl_pol - K_BOLTZMANN_DBW_K_HZ - bw_db_hz
    snr = eff_eirp - pl_total + g_over_t - impl_pol - K_BOLTZMANN_DBW_K_HZ - bw_db_hz
    margin = snr - required_snr_db

    if channel_condition == "Force LoS":
        cov_prob = ndtr((snr_los - required_snr_db) / np.maximum(sig_los, 1e-6))
    elif channel_condition == "Force NLoS":
        cov_prob = ndtr((snr_nlos - required_snr_db) / np.maximum(sig_nlos, 1e-6))
    else:
        cov_prob = p_los * ndtr((snr_los - required_snr_db) / np.maximum(sig_los, 1e-6)) + (
            1.0 - p_los
        ) * ndtr((snr_nlos - required_snr_db) / np.maximum(sig_nlos, 1e-6))

    se = truncated_shannon_se(snr)
    throughput_mbps = se * bandwidth_mhz

    return {
        "fspl_db": fspl,
        "los_prob": p_los,
        "clutter_loss_nlos_db": cl_nlos,
        "atmospheric_total_db": atm_total,
        "total_path_loss_db": pl_total,
        "snr_db": snr,
        "link_margin_db": margin,
        "coverage_prob_sf": cov_prob,
        "throughput_mbps": throughput_mbps,
    }
