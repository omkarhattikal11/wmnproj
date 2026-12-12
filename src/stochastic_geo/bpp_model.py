"""Paper [9] analytical downlink coverage and rate model for LEO constellations.

Implements the spherical Binomial Point Process (BPP) framework from:
  N. Okati, T. Riihonen, D. Korpi, I. Angervuori and R. Wichman,
  "Downlink Coverage and Rate Analysis of Low Earth Orbit Satellite Constellations
  Using Stochastic Geometry," IEEE Trans. Commun., vol. 68, no. 8, pp. 5120-5134,
  Aug. 2020.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar

from src.channel.link_budget import K_BOLTZMANN_DBW_K_HZ
from src.channel.tr38811 import free_space_path_loss_db
from src.models import ScenarioConfig
from src.orbit.geometry import EARTH_RADIUS_KM, slant_range_from_elevation

# Precompute Gauss-Legendre quadrature nodes/weights on [-1, 1]
_GL_NODES_64, _GL_WEIGHTS_64 = leggauss(64)
_GL_NODES_96, _GL_WEIGHTS_96 = leggauss(96)
_GL_NODES_32, _GL_WEIGHTS_32 = leggauss(32)


@dataclass
class BPPParams:
    """Parameters for the spherical BPP model (distances in km, powers in Watts)."""

    altitude_km: float
    num_satellites: float  # supports real-valued N_eff
    num_channels: int = 20
    ps_w: float = 10.0
    pi_w: float = 10.0
    noise_w: float = 10 ** ((-98.0 - 30.0) / 10.0)  # -98 dBm
    alpha: float = 2.0
    min_elevation_deg: float = 0.0
    fading: str = "Rayleigh"  # "Rayleigh" (Theorem 1/3) or "Non-fading" (Theorem 2/4)


def params_from_scenario(scenario: ScenarioConfig, sidelobe_suppression_db: float = 10.0) -> BPPParams:
    """Map real RF planner parameters to effective Paper [9] BPP parameters.

    With path-loss reference at r = 1 km:
      P_rx(1 km) [dBW] = EIRP - FSPL(1 km, fc) + (G/T) + 10*log10(k_B * T_0?) ->
    Specifically, SNR(r) = (EIRP + G_rx - FSPL(1 km, fc) - L_impl) / (k_B * T_sys * W) * r^{-alpha}.
    Fixing noise_w = k_B * T_sys * (B / K), we solve for effective ps_w at 1 km reference
    so that SNR(r_0) at alpha=2 matches the physical link budget FSPL at r_0 km!
    """
    n_total = max(1, scenario.num_planes * scenario.sats_per_plane)
    k_ch = max(1, scenario.reuse_factor)
    w_hz = max(1e3, (scenario.bandwidth_mhz * 1e6) / k_ch)

    # Effective thermal noise referenced to G/T: noise_w = k_B * W / (10^((G/T)/10))?
    # Better: split G_rx and T_sys cleanly, or normalize T_sys = 290 K and fold G/T into ps_w:
    # C/N = EIRP - FSPL(1km) - 10*alpha*log10(r_km) + (G/T) - impl - k_B - 10*log10(W)
    t_ref_k = 290.0
    noise_dbw = K_BOLTZMANN_DBW_K_HZ + 10.0 * math.log10(t_ref_k) + 10.0 * math.log10(w_hz)
    fspl_1km_db = float(free_space_path_loss_db(1.0, scenario.freq_ghz))
    # G/T = G_rx - 10*log10(T_sys) => G_rx_eff at T_ref = (G/T) + 10*log10(T_ref)
    g_rx_eff_db = scenario.terminal_g_over_t_db_k + 10.0 * math.log10(t_ref_k)
    ps_eff_dbw = scenario.eirp_dbw - fspl_1km_db + g_rx_eff_db - 2.0  # 2 dB misc/impl margin
    pi_eff_dbw = ps_eff_dbw - max(0.0, sidelobe_suppression_db)

    return BPPParams(
        altitude_km=scenario.altitude_km,
        num_satellites=float(n_total),
        num_channels=k_ch,
        ps_w=10.0 ** (ps_eff_dbw / 10.0),
        pi_w=10.0 ** (pi_eff_dbw / 10.0),
        noise_w=10.0 ** (noise_dbw / 10.0),
        alpha=scenario.path_loss_exponent,
        min_elevation_deg=scenario.min_elevation_deg,
        fading="Rayleigh" if scenario.path_loss_exponent > 2.2 else "Rayleigh",
    )


def _r_bounds(altitude_km: float, min_elevation_deg: float) -> tuple[float, float, float]:
    """Return (r_min, r_max, r_antipode) in km."""
    rmin = float(altitude_km)
    rmax = float(slant_range_from_elevation(min_elevation_deg, rmin))
    rant = 2.0 * EARTH_RADIUS_KM + rmin
    return rmin, rmax, rant


def _fr(r_km: np.ndarray | float, rmin: float) -> np.ndarray:
    """Lemma 1: CDF F_R(r) of distance to any satellite on the sphere."""
    r = np.asarray(r_km, dtype=float)
    denom = 4.0 * EARTH_RADIUS_KM * (EARTH_RADIUS_KM + rmin)
    return np.clip((r * r - rmin * rmin) / denom, 0.0, 1.0)


def _visible_interferer_prob(r0: np.ndarray, rmax: float, rant: float) -> np.ndarray:
    """Lemma 4: Probability P_I(r_0) that an independent satellite is within [r_0, r_max]."""
    return np.clip((rmax * rmax - r0 * r0) / np.maximum(rant * rant - r0 * r0, 1e-12), 0.0, 1.0)


def _laplace_interference_single_visible(
    s: np.ndarray,
    r0: np.ndarray,
    rmax: float,
    pi_w: float,
    alpha: float,
    interf_fading: str = "Rayleigh",
) -> np.ndarray:
    """Expected exp(-s * pi * G_n * R_n^{-alpha}) conditioned on r_0 < R_n <= r_max.

    Vectorized over arbitrary broadcast shapes of (s, r0).
    """
    s_arr = np.asarray(s)
    r0_arr = np.asarray(r0, dtype=float)
    span2 = np.maximum(rmax * rmax - r0_arr * r0_arr, 1e-12)

    if interf_fading == "Rayleigh":
        if abs(alpha - 2.0) < 1e-9:
            c = pi_w * s_arr
            # Real or complex c: handle c -> 0 safely
            ratio = np.where(
                np.abs(c) > 1e-15,
                1.0 - (c / span2) * np.log((c + rmax * rmax) / (c + r0_arr * r0_arr)),
                1.0,
            )
            return ratio
        if abs(alpha - 4.0) < 1e-9:
            # Closed form for real s >= 0; fallback to quadrature for complex s
            if not np.iscomplexobj(s_arr):
                c = np.sqrt(np.maximum(pi_w * s_arr, 0.0))
                ratio = np.where(
                    c > 1e-15,
                    1.0 - (c / span2) * (np.arctan(rmax * rmax / c) - np.arctan(r0_arr * r0_arr / c)),
                    1.0,
                )
                return ratio

    # General alpha or non-fading or complex s: 32-point Gauss-Legendre in u = r_n^2 in [r0^2, rmax^2]
    # Since (2 / (rmax^2 - r0^2)) int_{r0}^{rmax} g(r_n) r_n dr_n = int_0^1 g(sqrt(r0^2 + x*(rmax^2-r0^2))) dx
    x_nodes = 0.5 * (_GL_NODES_32 + 1.0)  # (32,)
    w_nodes = 0.5 * _GL_WEIGHTS_32  # (32,)
    rn2 = r0_arr[..., None] ** 2 + x_nodes * span2[..., None]  # (..., 32)
    rn_neg_alpha = np.power(rn2, -0.5 * alpha)
    arg = (pi_w * s_arr[..., None]) * rn_neg_alpha
    if interf_fading == "Rayleigh":
        integrand = 1.0 / (1.0 + arg)
    else:
        integrand = np.exp(-arg)
    return np.sum(integrand * w_nodes, axis=-1)


def _laplace_interference_unconditional(
    s: np.ndarray,
    r0: np.ndarray,
    rmax: float,
    rant: float,
    pi_w: float,
    alpha: float,
    m_interferers: float,
    interf_fading: str = "Rayleigh",
) -> np.ndarray:
    """Overall Laplace transform E[exp(-s * I) | R_0 = r_0] over Binomial N_I ~ Bin(M, P_I)."""
    if m_interferers <= 0.0:
        return np.ones_like(np.asarray(s), dtype=float)
    p_i = _visible_interferer_prob(r0, rmax, rant)
    l_vis = _laplace_interference_single_visible(s, r0, rmax, pi_w, alpha, interf_fading=interf_fading)
    base = (1.0 - p_i) + p_i * l_vis
    return np.power(base, m_interferers)


def _quadrature_r0_nodes(params: BPPParams) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Transform u = F_R(r0), w = 1 - (1 - u)^N so f_{R0}(r0) dr0 = dw uniformly over [0, w_max]."""
    rmin, rmax, rant = _r_bounds(params.altitude_km, params.min_elevation_deg)
    u_max = float(_fr(rmax, rmin))
    n = max(1e-6, float(params.num_satellites))
    # 1 - (1 - u_max)^N = -expm1(N * log1p(-u_max))
    w_max = -math.expm1(n * math.log1p(-min(u_max, 1.0 - 1e-12)))

    w_nodes = 0.5 * w_max * (_GL_NODES_64 + 1.0)
    dw = 0.5 * w_max * _GL_WEIGHTS_64
    u_nodes = -np.expm1(np.log1p(-np.clip(w_nodes, 0.0, 1.0 - 1e-15)) / n)
    r0_nodes = np.sqrt(rmin * rmin + 4.0 * EARTH_RADIUS_KM * (EARTH_RADIUS_KM + rmin) * u_nodes)
    return r0_nodes, dw, rmin, rmax, rant


def analytical_coverage_probability(
    thresholds_db: np.ndarray | float,
    params: BPPParams,
) -> np.ndarray:
    """Compute analytical downlink coverage probability P_c(T) from Paper [9].

    Supports both Rayleigh fading (Theorem 1) and Non-fading LoS (Theorem 2).
    """
    t_arr = np.atleast_1d(np.asarray(thresholds_db, dtype=float))
    t_lin = np.power(10.0, t_arr / 10.0)  # (T,)

    r0_nodes, dw, _, rmax, rant = _quadrature_r0_nodes(params)  # (64,)
    m_int = max(0.0, (params.num_satellites / max(1, params.num_channels)) - 1.0)

    if params.fading == "Rayleigh":
        # Shape (T, 64)
        s = (t_lin[:, None] * np.power(r0_nodes[None, :], params.alpha)) / params.ps_w
        noise_term = np.exp(-s * params.noise_w)
        lap = _laplace_interference_unconditional(
            s=s,
            r0=r0_nodes[None, :],
            rmax=rmax,
            rant=rant,
            pi_w=params.pi_w,
            alpha=params.alpha,
            m_interferers=m_int,
            interf_fading="Rayleigh",
        )
        cond_prob = noise_term * lap
    else:
        # Theorem 2 (Non-fading serving & interfering links):
        # Conditioned on r_0: P(I < thresh_I | r_0) where thresh_I = ps/(T * r0^alpha) - noise
        thresh_i = (params.ps_w / (t_lin[:, None] * np.power(r0_nodes[None, :], params.alpha))) - params.noise_w
        p_i = _visible_interferer_prob(r0_nodes, rmax, rant)[None, :]  # (1, 64)
        p_zero = np.power(1.0 - p_i, m_int) if m_int > 0 else np.ones_like(p_i)

        cond_prob = np.zeros_like(thresh_i, dtype=float)
        pos_mask = thresh_i > 0.0
        if np.any(pos_mask):
            if m_int <= 0.0:
                cond_prob[pos_mask] = 1.0
            else:
                # Split discrete atom at I=0 (P_0) from continuous part (I | N_I > 0) so L_{I|N_I>0}(-jw) -> 0
                scale_i = params.pi_w * (r0_nodes[None, :] ** (-params.alpha))
                # Substitute w_norm = exp(y) => dw / w_norm = dy, cancelling the 1/w pole completely
                y_min, y_max = -8.0, 4.0
                y_nodes = y_min + 0.5 * (y_max - y_min) * (_GL_NODES_96 + 1.0)
                dy_weights = 0.5 * (y_max - y_min) * _GL_WEIGHTS_96
                w_norm = np.exp(y_nodes)  # (96,)

                # Adaptive scaling by max(scale_i, |thresh_i|) avoids oscillatory aliasing at low T
                w_scale = np.maximum(scale_i, np.abs(thresh_i))  # (T, 64)
                p0_3d = p_zero[:, :, None]  # (1, 64, 1)
                cond_prob = np.zeros_like(thresh_i, dtype=float)
                # Evaluate in small batches over T to keep array footprint minimal
                batch_t = 12
                for t0 in range(0, len(t_lin), batch_t):
                    t1 = min(len(t_lin), t0 + batch_t)
                    th_slice = thresh_i[t0:t1, :]  # (B, 64)
                    ws_slice = w_scale[t0:t1, :]  # (B, 64)
                    w_vals = w_norm[None, None, :] / ws_slice[:, :, None]  # (B, 64, 96)
                    l_uncond = _laplace_interference_unconditional(
                        s=-1j * w_vals,
                        r0=r0_nodes[None, :, None],
                        rmax=rmax,
                        rant=rant,
                        pi_w=params.pi_w,
                        alpha=params.alpha,
                        m_interferers=m_int,
                        interf_fading="Non-fading",
                    )
                    l_cont = (l_uncond - p0_3d) / np.maximum(1.0 - p0_3d, 1e-12)
                    phase = np.exp(-1j * w_vals * th_slice[:, :, None])
                    integrand = np.imag(phase * l_cont)
                    cdf_cont = 0.5 - (1.0 / math.pi) * np.sum(integrand * dy_weights[None, None, :], axis=-1)
                    cdf_val = p_zero + (1.0 - p_zero) * np.clip(cdf_cont, 0.0, 1.0)
                    cond_prob[t0:t1, :] = np.where(th_slice > 0.0, np.clip(cdf_val, 0.0, 1.0), 0.0)

    pc = np.sum(cond_prob * dw[None, :], axis=1)
    pc = np.clip(pc, 0.0, 1.0)
    return pc[0] if np.ndim(thresholds_db) == 0 else pc


def analytical_average_rate_bps_hz(params: BPPParams) -> float:
    """Compute average achievable rate C_bar [bit/s/Hz] (Theorems 3 & 4 of Paper [9]).

    Uses the exact log-threshold substitution C_bar = (1 / (K ln 2)) * int P_c(e^x) * (e^x / (1 + e^x)) dx.
    """
    # x = ln(T) over [-25, 25] covers T_dB from -108.6 dB to +108.6 dB
    x_nodes = 0.5 * 50.0 * _GL_NODES_64  # [-25, 25]
    dx_weights = 0.5 * 50.0 * _GL_WEIGHTS_64
    t_db = x_nodes * (10.0 / math.log(10.0))
    pc_vals = analytical_coverage_probability(t_db, params)
    # Logistic weight e^x / (1 + e^x) = 1 / (1 + e^-x)
    logistic = 1.0 / (1.0 + np.exp(-x_nodes))
    integral = float(np.sum(pc_vals * logistic * dx_weights))
    return integral / (max(1, params.num_channels) * math.log(2.0))


def simulate_bpp_monte_carlo(
    thresholds_db: np.ndarray | float,
    params: BPPParams,
    num_trials: int = 8000,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Run 3D spherical BPP Monte Carlo simulation for coverage P_c(T) and average rate [bit/s/Hz]."""
    rng = np.random.default_rng(seed)
    n_int = int(round(params.num_satellites))
    n_total = max(1, n_int)
    m_co = max(1, int(round(n_total / max(1, params.num_channels))))
    m_int = m_co - 1

    rmin, rmax, _ = _r_bounds(params.altitude_km, params.min_elevation_deg)
    rs = EARTH_RADIUS_KM + rmin

    # Exact uniform distribution on sphere: cos(theta) ~ U(-1, 1)
    # Process in chunks to keep memory small even for large N
    chunk_size = min(num_trials, max(200, 1_500_000 // max(1, n_total)))
    sinr_samples: list[np.ndarray] = []

    remaining = num_trials
    while remaining > 0:
        b = min(chunk_size, remaining)
        remaining -= b
        z = rng.uniform(-1.0, 1.0, size=(b, n_total))
        dists = np.sqrt(EARTH_RADIUS_KM ** 2 + rs ** 2 - 2.0 * EARTH_RADIUS_KM * rs * z)
        idx0 = np.argmin(dists, axis=1)
        r0 = dists[np.arange(b), idx0]

        if m_int > 0 and n_total > 1:
            # Sample m_int other satellites without replacement (or slicing after random index removal)
            mask = np.ones((b, n_total), dtype=bool)
            mask[np.arange(b), idx0] = False
            others = dists[mask].reshape(b, n_total - 1)[:, :m_int]
        else:
            others = np.empty((b, 0), dtype=float)

        if params.fading == "Rayleigh":
            g0 = rng.exponential(1.0, size=b)
            gn = rng.exponential(1.0, size=(b, m_int)) if m_int > 0 else np.empty((b, 0))
        else:
            g0 = np.ones(b, dtype=float)
            gn = np.ones((b, m_int), dtype=float)

        sig = np.where(r0 <= rmax, params.ps_w * g0 * np.power(r0, -params.alpha), 0.0)
        if m_int > 0:
            interf = np.sum(
                np.where(others <= rmax, params.pi_w * gn * np.power(others, -params.alpha), 0.0),
                axis=1,
            )
        else:
            interf = np.zeros(b, dtype=float)

        sinr_samples.append(sig / (interf + params.noise_w))

    sinr = np.concatenate(sinr_samples)
    t_arr = np.atleast_1d(np.asarray(thresholds_db, dtype=float))
    t_lin = np.power(10.0, t_arr / 10.0)
    pc = np.mean(sinr[:, None] > t_lin[None, :], axis=0)
    avg_rate = float(np.mean(np.log2(1.0 + sinr)) / max(1, params.num_channels))
    return (pc[0] if np.ndim(thresholds_db) == 0 else pc), avg_rate


def simulate_walker_latitude_sinr(
    thresholds_db: np.ndarray,
    altitude_km: float,
    inclination_deg: float,
    num_planes: int,
    sats_per_plane: int,
    user_lat_deg: float,
    params: BPPParams,
    num_snapshots: int = 160,
    seed: int = 7,
) -> tuple[np.ndarray, float]:
    """Simulate a phase-randomized Walker-Delta constellation at a given user latitude."""
    rng = np.random.default_rng(seed)
    n_total = max(1, num_planes * sats_per_plane)
    m_co = max(1, int(round(n_total / max(1, params.num_channels))))
    m_int = m_co - 1

    rmin, rmax, _ = _r_bounds(altitude_km, params.min_elevation_deg)
    rs = EARTH_RADIUS_KM + altitude_km
    inc = math.radians(inclination_deg)
    cos_inc, sin_inc = math.cos(inc), math.sin(inc)

    user_lat = math.radians(user_lat_deg)
    ux, uy, uz = EARTH_RADIUS_KM * math.cos(user_lat), 0.0, EARTH_RADIUS_KM * math.sin(user_lat)

    p_idx = np.arange(num_planes)[:, None]
    s_idx = np.arange(sats_per_plane)[None, :]
    phasing = 1
    raan_base = 2.0 * math.pi * p_idx / max(1, num_planes)
    u_base = 2.0 * math.pi * (s_idx / max(1, sats_per_plane) + phasing * p_idx / n_total)

    t_lin = np.power(10.0, np.asarray(thresholds_db, dtype=float) / 10.0)
    sinr_all: list[float] = []

    for _ in range(num_snapshots):
        # Randomize Earth longitude & orbital mean anomaly phase over orbital period
        raan_shift = rng.uniform(0.0, 2.0 * math.pi)
        anom_shift = rng.uniform(0.0, 2.0 * math.pi)
        om = raan_base + raan_shift
        u = u_base + anom_shift

        sx = rs * (np.cos(om) * np.cos(u) - np.sin(om) * np.sin(u) * cos_inc)
        sy = rs * (np.sin(om) * np.cos(u) + np.cos(om) * np.sin(u) * cos_inc)
        sz = rs * (np.sin(u) * sin_inc)

        dists = np.sqrt((sx - ux) ** 2 + (sy - uy) ** 2 + (sz - uz) ** 2).ravel()
        idx0 = int(np.argmin(dists))
        r0 = float(dists[idx0])

        # Randomly assign co-channel interferers
        other_idx = np.delete(np.arange(n_total), idx0)
        if m_int > 0 and len(other_idx) > 0:
            chosen = rng.choice(other_idx, size=min(m_int, len(other_idx)), replace=False)
            other_d = dists[chosen]
        else:
            other_d = np.empty(0, dtype=float)

        if params.fading == "Rayleigh":
            g0 = float(rng.exponential(1.0))
            gn = rng.exponential(1.0, size=len(other_d))
        else:
            g0 = 1.0
            gn = np.ones(len(other_d), dtype=float)

        sig = params.ps_w * g0 * (r0 ** (-params.alpha)) if r0 <= rmax else 0.0
        vis_other = other_d[other_d <= rmax]
        vis_gn = gn[other_d <= rmax]
        interf = float(np.sum(params.pi_w * vis_gn * np.power(vis_other, -params.alpha))) if len(vis_other) else 0.0
        sinr_all.append(sig / (interf + params.noise_w))

    sinr_arr = np.array(sinr_all, dtype=float)
    pc = np.mean(sinr_arr[:, None] > t_lin[None, :], axis=0)
    avg_rate = float(np.mean(np.log2(1.0 + sinr_arr)) / max(1, params.num_channels))
    return pc, avg_rate


def estimate_effective_satellites(
    altitude_km: float,
    inclination_deg: float,
    num_planes: int,
    sats_per_plane: int,
    user_lat_deg: float,
    base_params: BPPParams,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate N_eff(phi_i, phi_u) per Paper [9] Section V-B via MAE minimization."""
    fit_thresholds_db = np.array([-10.0, -5.0, 0.0, 5.0, 10.0, 15.0], dtype=float)
    pc_walker, _ = simulate_walker_latitude_sinr(
        thresholds_db=fit_thresholds_db,
        altitude_km=altitude_km,
        inclination_deg=inclination_deg,
        num_planes=num_planes,
        sats_per_plane=sats_per_plane,
        user_lat_deg=user_lat_deg,
        params=base_params,
        num_snapshots=180,
        seed=19,
    )

    n_actual = max(1.0, float(num_planes * sats_per_plane))
    lower = max(float(base_params.num_channels), 0.1 * n_actual)
    upper = max(lower + 10.0, 3.5 * n_actual)

    def _mae(n_candidate: float) -> float:
        cand_params = BPPParams(
            altitude_km=base_params.altitude_km,
            num_satellites=float(n_candidate),
            num_channels=base_params.num_channels,
            ps_w=base_params.ps_w,
            pi_w=base_params.pi_w,
            noise_w=base_params.noise_w,
            alpha=base_params.alpha,
            min_elevation_deg=base_params.min_elevation_deg,
            fading=base_params.fading,
        )
        pc_ana = analytical_coverage_probability(fit_thresholds_db, cand_params)
        return float(np.mean(np.abs(pc_ana - pc_walker)))

    res = minimize_scalar(_mae, bounds=(lower, upper), method="bounded", options={"xatol": 0.5, "maxiter": 35})
    return float(res.x), fit_thresholds_db, pc_walker
