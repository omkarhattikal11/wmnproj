"""Paper [10] Orbit-Aware Cox Point Process (LEO/MEO) & Paper [12] Shadowing Analytics.

Implements:
- Paper [10] (Choi & Baccelli, IEEE TCOM April 2025): Orbit-aware Cox point process
  modeling P_orb circular orbital planes with satellites placed along each orbit,
  exact no-satellite (void) probability, intra/inter-orbit interference, and coverage.
- Paper [12] (Choi et al., IEEE ICC 2023): Distance/elevation-dependent shadowing
  extension over TR 38.811 LoS/NLoS clutter and log-normal shadow fading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss

from src.channel.tr38811 import clutter_and_shadow_params, los_probability
from src.models import EnvironmentType
from src.orbit.geometry import (
    EARTH_RADIUS_KM,
    earth_central_angle_footprint,
    elevation_from_slant_range,
)
from src.stochastic_geo.bpp_model import (
    BPPParams,
    _laplace_interference_unconditional,
    _quadrature_r0_nodes,
    _visible_interferer_prob,
)

_GL_NODES_32, _GL_WEIGHTS_32 = leggauss(32)
_GH_NODES_15, _GH_WEIGHTS_15 = hermgauss(15)


@dataclass
class CoxParams:
    """Parameters for the orbit-aware Cox point process (Paper [10])."""

    altitude_km: float
    num_orbits: int
    sats_per_orbit: float
    num_channels: int = 20
    ps_w: float = 10.0
    pi_w: float = 10.0
    noise_w: float = 10 ** ((-98.0 - 30.0) / 10.0)
    alpha: float = 2.0
    min_elevation_deg: float = 0.0


def _orbit_cap_angles(altitude_km: float, min_elevation_deg: float) -> tuple[float, float, float]:
    """Return (r_min, r_s, beta_max_rad) for the orbital shell."""
    rmin = float(altitude_km)
    rs = EARTH_RADIUS_KM + rmin
    beta_max = earth_central_angle_footprint(rmin, min_elevation_deg)
    return rmin, rs, beta_max


def _slant_from_central_angle(phi_rad: np.ndarray | float, rs: float) -> np.ndarray:
    """Slant distance [km] from Earth-central angle phi_rad."""
    return np.sqrt(EARTH_RADIUS_KM ** 2 + rs ** 2 - 2.0 * EARTH_RADIUS_KM * rs * np.cos(phi_rad))


def cox_no_satellite_probability(params: CoxParams) -> float:
    """Compute exact Cox no-satellite (coverage void) probability P(N_vis = 0) (Paper [10])."""
    _, _, beta_max = _orbit_cap_angles(params.altitude_km, params.min_elevation_deg)
    if beta_max <= 0.0:
        return 1.0
    sin_beta = math.sin(beta_max)
    cos_beta = math.cos(beta_max)

    # Single isotropic orbit normal n: u = |n_z| = sin(phi_min) ~ U(0, 1)
    # Orbit hits cap iff u <= sin_beta. On [0, sin_beta], visible arc half-angle is arccos(cos_beta / sqrt(1 - u^2))
    x_nodes = 0.5 * (1.0 + _GL_NODES_32)
    w_nodes = 0.5 * _GL_WEIGHTS_32
    u = sin_beta * x_nodes
    cos_phi_min = np.sqrt(np.maximum(1.0 - u * u, 1e-12))
    psi_max = np.arccos(np.clip(cos_beta / cos_phi_min, -1.0, 1.0))
    mean_vis_on_orbit = params.sats_per_orbit * (psi_max / math.pi)
    p_zero_given_hit = float(np.sum(np.exp(-mean_vis_on_orbit) * w_nodes))
    p_void_single_orbit = (1.0 - sin_beta) + sin_beta * p_zero_given_hit
    return float(np.clip(p_void_single_orbit ** max(1, params.num_orbits), 0.0, 1.0))


def _cox_void_cap_at_phi(phi_cap: float, params: CoxParams) -> float:
    """Void probability of no satellite within Earth-central angle phi_cap."""
    if phi_cap <= 0.0:
        return 1.0
    sin_c = math.sin(min(phi_cap, math.pi))
    cos_c = math.cos(min(phi_cap, math.pi))
    x_nodes = 0.5 * (1.0 + _GL_NODES_32)
    w_nodes = 0.5 * _GL_WEIGHTS_32
    u = sin_c * x_nodes
    cos_phi_min = np.sqrt(np.maximum(1.0 - u * u, 1e-12))
    psi_max = np.arccos(np.clip(cos_c / cos_phi_min, -1.0, 1.0))
    lam_arc = params.sats_per_orbit * (psi_max / math.pi)
    p_zero_hit = float(np.sum(np.exp(-lam_arc) * w_nodes))
    p_void_1 = (1.0 - sin_c) + sin_c * p_zero_hit
    return float(np.clip(p_void_1 ** max(1, params.num_orbits), 0.0, 1.0))


def cox_analytical_coverage_probability(
    thresholds_db: np.ndarray | float,
    params: CoxParams,
) -> np.ndarray:
    """Compute orbit-aware Cox downlink coverage probability P_c(T) under Rayleigh fading (Paper [10]).

    Uses the exact Cox void CDF F_phi0(phi) and splits interference into:
    - Inter-orbit interference from (P_orb - 1) independent orbits via PGFL
    - Intra-orbit interference along the serving orbit outside |psi| > psi_0
    """
    t_arr = np.atleast_1d(np.asarray(thresholds_db, dtype=float))
    t_lin = np.power(10.0, t_arr / 10.0)

    rmin, rs, beta_max = _orbit_cap_angles(params.altitude_km, params.min_elevation_deg)
    if beta_max <= 0.0 or params.num_orbits < 1:
        return np.zeros_like(t_arr) if np.ndim(thresholds_db) > 0 else 0.0

    # Discretize central angle phi0 in [0, beta_max] using 32-pt Gauss-Legendre and exact Cox CDF increments
    phi_edges = np.linspace(0.0, beta_max, 41)
    void_edges = np.array([_cox_void_cap_at_phi(float(ph), params) for ph in phi_edges])
    cdf_edges = 1.0 - void_edges
    d_prob = np.maximum(0.0, np.diff(cdf_edges))  # (40,), sum = 1 - P_void
    phi_mid = 0.5 * (phi_edges[:-1] + phi_edges[1:])  # (40,)
    r0_mid = _slant_from_central_angle(phi_mid, rs)  # (40,)

    # Precompute orbit geometry quadrature for inter-orbit interference (per phi_mid)
    sin_beta = math.sin(beta_max)
    cos_beta = math.cos(beta_max)
    x_q = 0.5 * (1.0 + _GL_NODES_32)
    w_q = 0.5 * _GL_WEIGHTS_32

    # Along each hitting orbit: u = sin(phi_min) in [0, sin_beta], psi in [0, psi_max(u)]
    u_orb = sin_beta * x_q  # (32,)
    cos_phimin = np.sqrt(np.maximum(1.0 - u_orb * u_orb, 1e-12))
    psi_max = np.arccos(np.clip(cos_beta / cos_phimin, -1.0, 1.0))  # (32,)
    # Map psi in [0, psi_max] with second 32-pt quadrature
    psi_grid = psi_max[:, None] * x_q[None, :]  # (32, 32)
    phi_grid = np.arccos(np.clip(cos_phimin[:, None] * np.cos(psi_grid), -1.0, 1.0))  # (32, 32)
    r_orb_grid = _slant_from_central_angle(phi_grid, rs)  # (32, 32)
    # Co-channel linear density factor along orbit: (S_orb / (pi * K)) * psi_max
    mu_co_orbit = (params.sats_per_orbit / (math.pi * max(1, params.num_channels))) * psi_max  # (32,)

    # Conditioning on nearest satellite at r0(phi0): each other orbit has 0 satellites in [0, phi0]
    # Inner arc half-angle psi_0(phi0, u) = arccos(cos(phi0)/cos(phi_min)) for u < sin(phi0), else 0
    cos_phi0 = np.cos(phi_mid)[:, None]  # (40, 1)
    ratio_inner = np.clip(cos_phi0 / cos_phimin[None, :], -1.0, 1.0)
    psi_inner = np.where(u_orb[None, :] < np.sin(phi_mid)[:, None], np.arccos(ratio_inner), 0.0)
    # Likelihood of zero satellites in [0, phi0] on an orbit at u
    w_cond_u = np.exp(-(params.sats_per_orbit / math.pi) * psi_inner)  # (40, 32)
    p_void_inner_1 = (1.0 - sin_beta) + sin_beta * np.sum(w_cond_u * w_q[None, :], axis=1)  # (40,)

    p_other_orbits = max(0, params.num_orbits - 1)
    pc_out = np.zeros(len(t_lin), dtype=float)

    for ti, t_val in enumerate(t_lin):
        # s = T * r0^alpha / ps : shape (40,)
        s_vec = (t_val * np.power(r0_mid, params.alpha)) / params.ps_w
        noise_term = np.exp(-s_vec * params.noise_w)  # (40,)

        # Evaluate Laplace transform on all (40, 32, 32) nodes
        arg = s_vec[:, None, None] * params.pi_w * np.power(r_orb_grid[None, :, :], -params.alpha)  # (40, 32, 32)
        mask_far = r_orb_grid[None, :, :] > r0_mid[:, None, None]
        integrand_psi = np.where(mask_far, arg / (1.0 + arg), 0.0)
        int_psi = np.sum(integrand_psi * w_q[None, None, :], axis=2)

        # Conditioned inter-orbit PGFL for ONE other orbit
        l_one_inter = ((1.0 - sin_beta) + sin_beta * np.sum(
            w_cond_u * np.exp(-mu_co_orbit[None, :] * int_psi) * w_q[None, :],
            axis=1,
        )) / np.maximum(p_void_inner_1, 1e-12)
        l_inter_total = np.power(l_one_inter, p_other_orbits) if p_other_orbits > 0 else np.ones(len(phi_mid))

        # Serving orbit intra-orbit PGFL: Palm-weighted by Jacobian 1/sqrt(sin^2(phi0) - u^2),
        # which via u = sin(phi0)*sin(pi/2 * x) reduces to uniform quadrature in x in [0, 1].
        sin_phi0 = np.sin(phi_mid)  # (40,)
        u_intra = sin_phi0[:, None] * np.sin(0.5 * math.pi * x_q[None, :])  # (40, 32)
        cos_pm_in = np.sqrt(np.maximum(1.0 - u_intra * u_intra, 1e-12))
        psi_max_in = np.arccos(np.clip(cos_beta / cos_pm_in, -1.0, 1.0))  # (40, 32)
        psi_in = psi_max_in[:, :, None] * x_q[None, None, :]  # (40, 32, 32)
        phi_in = np.arccos(np.clip(cos_pm_in[:, :, None] * np.cos(psi_in), -1.0, 1.0))
        r_in = _slant_from_central_angle(phi_in, rs)
        arg_in = s_vec[:, None, None] * params.pi_w * np.power(r_in, -params.alpha)
        far_in = r_in > r0_mid[:, None, None]
        int_psi_in = np.sum(np.where(far_in, arg_in / (1.0 + arg_in), 0.0) * w_q[None, None, :], axis=2)
        mu_co_in = (params.sats_per_orbit / (math.pi * max(1, params.num_channels))) * psi_max_in
        l_intra = np.sum(np.exp(-mu_co_in * int_psi_in) * w_q[None, :], axis=1)  # (40,)

        pc_out[ti] = float(np.sum(noise_term * l_inter_total * l_intra * d_prob))

    pc_out = np.clip(pc_out, 0.0, 1.0)
    return pc_out[0] if np.ndim(thresholds_db) == 0 else pc_out


def simulate_cox_monte_carlo(
    thresholds_db: np.ndarray | float,
    params: CoxParams,
    num_trials: int = 4000,
    seed: int = 314,
) -> tuple[np.ndarray, float]:
    """Run 3D spherical Cox Point Process Monte Carlo (random orbits + linear PPP satellites)."""
    rng = np.random.default_rng(seed)
    _, rs, beta_max = _orbit_cap_angles(params.altitude_km, params.min_elevation_deg)
    rmax = _slant_from_central_angle(beta_max, rs) if beta_max > 0 else 0.0
    t_arr = np.atleast_1d(np.asarray(thresholds_db, dtype=float))
    t_lin = np.power(10.0, t_arr / 10.0)

    sinr_vals = np.zeros(num_trials, dtype=float)
    void_count = 0
    k_ch = max(1, params.num_channels)

    for tr in range(num_trials):
        # Generate P_orb random great-circle orbit normals on unit sphere
        normals = rng.normal(size=(params.num_orbits, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)

        # User at north pole (0, 0, R_E): dot product with z-axis is n_z = sin(phi_min)
        # Orthonormal basis vectors (e1, e2) spanning each orbit plane
        sat_dists_all: list[float] = []
        sat_colors_all: list[int] = []
        for p_idx in range(params.num_orbits):
            nz = float(normals[p_idx, 2])
            # Closest approach central angle phi_min = arccos(sqrt(1 - nz^2))
            cos_pm = math.sqrt(max(0.0, 1.0 - nz * nz))
            # Check quickly if orbit can hit cap
            if math.acos(min(1.0, cos_pm)) > beta_max:
                continue
            n_sat_orb = int(rng.poisson(params.sats_per_orbit))
            if n_sat_orb == 0:
                continue
            psis = rng.uniform(0.0, 2.0 * math.pi, size=n_sat_orb)
            # Satellite z-coordinate on great circle with inclination cos_pm from z-axis
            cos_phis = cos_pm * np.cos(psis)
            d_orb = np.sqrt(EARTH_RADIUS_KM ** 2 + rs ** 2 - 2.0 * EARTH_RADIUS_KM * rs * cos_phis)
            vis = d_orb <= rmax
            if np.any(vis):
                d_vis = d_orb[vis]
                c_vis = rng.integers(0, k_ch, size=len(d_vis))
                sat_dists_all.extend(d_vis.tolist())
                sat_colors_all.extend(c_vis.tolist())

        if not sat_dists_all:
            void_count += 1
            sinr_vals[tr] = 0.0
            continue

        d_arr = np.array(sat_dists_all, dtype=float)
        c_arr = np.array(sat_colors_all, dtype=int)
        idx0 = int(np.argmin(d_arr))
        r0 = float(d_arr[idx0])
        serv_color = int(c_arr[idx0])

        g0 = float(rng.exponential(1.0))
        sig = params.ps_w * g0 * (r0 ** (-params.alpha))

        other_mask = (np.arange(len(d_arr)) != idx0) & (c_arr == serv_color)
        if np.any(other_mask):
            d_int = d_arr[other_mask]
            gn = rng.exponential(1.0, size=len(d_int))
            interf = float(np.sum(params.pi_w * gn * np.power(d_int, -params.alpha)))
        else:
            interf = 0.0

        sinr_vals[tr] = sig / (interf + params.noise_w)

    pc = np.mean(sinr_vals[:, None] > t_lin[None, :], axis=0)
    void_emp = void_count / float(num_trials)
    return (pc[0] if np.ndim(thresholds_db) == 0 else pc), void_emp


def shadowing_adjusted_bpp_coverage(
    thresholds_db: np.ndarray | float,
    params: BPPParams,
    environment: EnvironmentType,
    freq_ghz: float,
) -> np.ndarray:
    """Paper [12] shadowing-aware analytical coverage P_c(T) over TR 38.811 LoS/NLoS SF.

    At each serving distance r_0, maps elevation eps(r_0) -> P_LoS(eps), CL(eps),
    sigma_SF_LoS(eps), sigma_SF_NLoS(eps), and integrates over log-normal shadowing
    via 15-point Gauss-Hermite quadrature.
    """
    t_arr = np.atleast_1d(np.asarray(thresholds_db, dtype=float))
    t_lin = np.power(10.0, t_arr / 10.0)

    r0_nodes, dw, _, rmax, rant = _quadrature_r0_nodes(params)  # (64,)
    m_int = max(0.0, (params.num_satellites / max(1, params.num_channels)) - 1.0)

    els = elevation_from_slant_range(r0_nodes, params.altitude_km)  # (64,)
    p_los = los_probability(els, environment, interpolate=True)  # (64,)
    sig_los, sig_nlos, cl_nlos = clutter_and_shadow_params(els, environment, freq_ghz, interpolate=True)

    # Gauss-Hermite for Z ~ N(0, 1): E[f(Z)] = (1 / sqrt(pi)) * sum_k w_k * f(sqrt(2) * x_k)
    z_gh = math.sqrt(2.0) * _GH_NODES_15  # (15,)
    w_gh = _GH_WEIGHTS_15 / math.sqrt(math.pi)  # (15,)

    # Shadowing gain factor in linear power: 10^(Z * sigma / 10) for LoS, 10^((-CL + Z * sigma) / 10) for NLoS
    gain_los = np.power(10.0, (z_gh[None, :] * sig_los[:, None]) / 10.0)  # (64, 15)
    gain_nlos = np.power(10.0, (-cl_nlos[:, None] + z_gh[None, :] * sig_nlos[:, None]) / 10.0)  # (64, 15)

    pc_out = np.zeros(len(t_lin), dtype=float)
    r0_alpha = np.power(r0_nodes, params.alpha)  # (64,)

    for ti, t_val in enumerate(t_lin):
        # Effective s = T * r0^alpha / (ps * gain_sf) -> shape (64, 15)
        s_los = (t_val * r0_alpha[:, None]) / (params.ps_w * gain_los)
        s_nlos = (t_val * r0_alpha[:, None]) / (params.ps_w * gain_nlos)

        cond_los_z = np.exp(-s_los * params.noise_w) * _laplace_interference_unconditional(
            s=s_los,
            r0=r0_nodes[:, None],
            rmax=rmax,
            rant=rant,
            pi_w=params.pi_w,
            alpha=params.alpha,
            m_interferers=m_int,
            interf_fading="Rayleigh",
        )
        cond_nlos_z = np.exp(-s_nlos * params.noise_w) * _laplace_interference_unconditional(
            s=s_nlos,
            r0=r0_nodes[:, None],
            rmax=rmax,
            rant=rant,
            pi_w=params.pi_w,
            alpha=params.alpha,
            m_interferers=m_int,
            interf_fading="Rayleigh",
        )
        cond_r0 = p_los * np.sum(cond_los_z * w_gh[None, :], axis=1) + (1.0 - p_los) * np.sum(
            cond_nlos_z * w_gh[None, :], axis=1
        )
        pc_out[ti] = float(np.sum(cond_r0 * dw))

    pc_out = np.clip(pc_out, 0.0, 1.0)
    return pc_out[0] if np.ndim(thresholds_db) == 0 else pc_out
