"""Reference checks: the planner's results compared with published or independent values.

Each check returns a dict that the API sends to the website's Validation tab and that
the test suite asserts on. Groups:

- 3GPP TR 38.811 (Paper [5] channel tables): spot values from the specification tables.
- 3GPP TR 38.821 (reference scenarios): slant range and delay at 10 deg elevation, terminal G/T.
- Physics: FSPL formula vs. the first-principles Friis expression.
- Paper [9]: analytical BPP results vs. Monte Carlo simulation, and a closed-form limit case.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.channel.tr38811 import (
    clutter_and_shadow_params,
    free_space_path_loss_db,
    los_probability,
    scintillation_loss_db,
)
from src.models import EnvironmentType, TERMINAL_PRESETS, TerminalType
from src.orbit.geometry import EARTH_RADIUS_KM, SPEED_OF_LIGHT_M_S, slant_range_from_elevation
from src.stochastic_geo.bpp_model import (
    BPPParams,
    _fr,
    _r_bounds,
    analytical_average_rate_bps_hz,
    analytical_coverage_probability,
    simulate_bpp_monte_carlo,
)


def _check(
    check_id: str,
    group: str,
    name: str,
    source: str,
    expected: float,
    computed: float,
    tolerance: float,
    unit: str,
    relative: bool = False,
    note: str = "",
) -> dict[str, Any]:
    err = abs(computed - expected)
    limit = tolerance * abs(expected) if relative else tolerance
    tol_txt = f"±{tolerance * 100:.2g}%" if relative else f"±{tolerance:g} {unit}".strip()
    return {
        "id": check_id,
        "group": group,
        "name": name,
        "source": source,
        "expected": round(float(expected), 4),
        "computed": round(float(computed), 4),
        "unit": unit,
        "tolerance": tol_txt,
        "error": round(float(err), 4),
        "passed": bool(err <= limit),
        "note": note,
    }


def _terminal_g_over_t(term: TerminalType) -> float:
    """G/T from antenna gain, noise figure and antenna temperature: G - 10 log10(T_a + T_0 (F - 1))."""
    p = TERMINAL_PRESETS[term]
    t_sys = p.antenna_temp_k + 290.0 * (10.0 ** (p.noise_figure_db / 10.0) - 1.0)
    return p.antenna_gain_dbi - 10.0 * math.log10(t_sys)


def run_reference_checks(include_monte_carlo: bool = True) -> list[dict[str, Any]]:
    """Run all reference checks. Monte Carlo checks take a few seconds."""
    out: list[dict[str, Any]] = []
    g811 = "3GPP TR 38.811"
    g821 = "3GPP TR 38.821"

    # ---- TR 38.811 Table 6.6.1-1: LoS probability (%)
    for cid, env, el, exp in [
        ("los_du_70", EnvironmentType.DENSE_URBAN, 70.0, 72.6),
        ("los_u_30", EnvironmentType.URBAN, 30.0, 49.3),
        ("los_sub_50", EnvironmentType.SUBURBAN, 50.0, 93.5),
        ("los_du_90", EnvironmentType.DENSE_URBAN, 90.0, 91.9),
    ]:
        out.append(_check(
            cid, g811, f"LoS probability, {env.value}, {el:.0f}°", "Table 6.6.1-1",
            exp, 100.0 * float(los_probability(el, env)), 0.05, "%",
        ))

    # ---- TR 38.811 Tables 6.6.2-1..3: clutter loss and shadow fading (dB)
    _, sig_nlos_du_s, cl_du_s = clutter_and_shadow_params(10.0, EnvironmentType.DENSE_URBAN, 2.0)
    _, _, cl_sub_ka = clutter_and_shadow_params(10.0, EnvironmentType.SUBURBAN, 20.0)
    _, _, cl_du_ka_90 = clutter_and_shadow_params(90.0, EnvironmentType.DENSE_URBAN, 20.0)
    out += [
        _check("cl_du_s_10", g811, "NLoS clutter loss, Dense Urban, S-band, 10°", "Table 6.6.2-1",
               34.3, float(cl_du_s), 0.05, "dB"),
        _check("sf_du_s_10", g811, "NLoS shadow fading σ, Dense Urban, S-band, 10°", "Table 6.6.2-1",
               15.5, float(sig_nlos_du_s), 0.05, "dB"),
        _check("cl_sub_ka_10", g811, "NLoS clutter loss, Suburban/Rural, Ka-band, 10°", "Table 6.6.2-3",
               29.5, float(cl_sub_ka), 0.05, "dB"),
        _check("cl_du_ka_90", g811, "NLoS clutter loss, Dense Urban, Ka-band, 90°", "Table 6.6.2-1",
               32.9, float(cl_du_ka_90), 0.05, "dB"),
        _check("scint_ka_10", g811, "Tropospheric scintillation, Ka-band, 10°", "Table 6.6.6.2.1-1",
               1.08, float(scintillation_loss_db(10.0, 20.0, 45.0)), 0.005, "dB"),
        _check("scint_s_eq", g811, "Ionospheric scintillation, S-band (2 GHz), equatorial", "Clause 6.6.6.1",
               1.1 * (2.0 / 4.0) ** -1.5 / math.sqrt(2.0), float(scintillation_loss_db(30.0, 2.0, 10.0)), 0.005, "dB",
               note="P_fluc(4 GHz) = 1.1 dB scaled by (f/4)^-1.5, loss = P_fluc/√2"),
    ]

    # ---- Physics: FSPL formula vs Friis 20 log10(4 pi d f / c)
    for f_ghz, d_km in [(2.0, 1932.0), (20.0, 643.252)]:
        friis = 20.0 * math.log10(4.0 * math.pi * d_km * 1e3 * f_ghz * 1e9 / SPEED_OF_LIGHT_M_S)
        out.append(_check(
            f"fspl_{f_ghz:g}", "Physics", f"FSPL at {f_ghz:g} GHz, {d_km:g} km (TR 38.811 Eq. 6.6-2 vs Friis)",
            "Friis free-space equation", friis, float(free_space_path_loss_db(d_km, f_ghz)), 0.01, "dB",
        ))

    # ---- TR 38.821 reference scenarios: slant range and RTD at 10 deg elevation
    for cid, label, h_km, d_ref, rtd_ref in [
        ("geo", "GEO (35,786 km)", 35786.0, 40586.0, 270.73),
        ("leo1200", "LEO-1200", 1200.0, 3131.0, 20.89),
        ("leo600", "LEO-600", 600.0, 1932.0, 12.89),
    ]:
        d = float(slant_range_from_elevation(10.0, h_km))
        out.append(_check(
            f"range_{cid}", g821, f"Max slant range at 10° elevation, {label}", "Reference scenario parameters",
            d_ref, d, 0.001, "km", relative=True,
            note=f"Spherical Earth R_E = {EARTH_RADIUS_KM:.0f} km",
        ))
        rtd = 2.0 * d * 1e3 / SPEED_OF_LIGHT_M_S * 1e3
        out.append(_check(
            f"rtd_{cid}", g821, f"Service-link round-trip delay at 10°, {label}", "Reference scenario parameters",
            rtd_ref, rtd, 0.002, "ms", relative=True,
        ))

    # ---- TR 38.821 terminal G/T from gain, noise figure, antenna temperature
    for term, ref in [(TerminalType.HANDHELD, -31.6), (TerminalType.VSAT, 15.9)]:
        out.append(_check(
            f"gt_{term.value.lower()}", g821, f"{term.value} G/T from G, NF and T_a", "UE characteristics",
            ref, _terminal_g_over_t(term), 0.1, "dB/K",
            note="G/T = G − 10·log10(T_a + 290·(10^(NF/10) − 1))",
        ))

    # ---- Paper [9]: closed-form limit and Monte Carlo agreement
    g9 = "Paper [9]"
    # Limit case: no co-channel interferers (K = N) and negligible noise -> P_c = P(at least one visible)
    lim = BPPParams(altitude_km=550.0, num_satellites=100, num_channels=100, noise_w=1e-30,
                    min_elevation_deg=10.0, fading="Rayleigh")
    rmin, rmax, _ = _r_bounds(lim.altitude_km, lim.min_elevation_deg)
    p_vis = 1.0 - (1.0 - float(_fr(rmax, rmin))) ** lim.num_satellites
    out.append(_check(
        "bpp_limit", g9, "P_c with no interference & no noise = P(≥1 satellite visible)", "Lemma 1 (closed form)",
        p_vis, float(analytical_coverage_probability(0.0, lim)), 0.002, "",
        note="1 − (1 − F_R(r_max))^N, N = 100, h = 550 km, ε_min = 10°",
    ))

    if include_monte_carlo:
        bench = BPPParams(altitude_km=1200.0, num_satellites=720, num_channels=20, alpha=2.0, fading="Rayleigh")
        ths = np.array([-10.0, -5.0, 0.0, 5.0, 10.0, 20.0])
        ana = analytical_coverage_probability(ths, bench)
        mc, rate_mc = simulate_bpp_monte_carlo(ths, bench, num_trials=12000, seed=101)
        out.append(_check(
            "bpp_pc_mc", g9, "Coverage P_c(T), analytical vs Monte Carlo (max gap over T)", "Theorem 1 (Rayleigh)",
            0.0, float(np.max(np.abs(ana - mc))), 0.025, "",
            note="N = 720, h = 1200 km, K = 20, α = 2, 12,000 trials",
        ))
        rate_ana = analytical_average_rate_bps_hz(bench)
        out.append(_check(
            "bpp_rate_mc", g9, "Average rate C̄, analytical vs Monte Carlo", "Theorem 3 (Rayleigh)",
            rate_mc, rate_ana, 0.06, "bit/s/Hz", relative=True,
        ))
        nf = BPPParams(altitude_km=1200.0, num_satellites=720, num_channels=20, alpha=2.0, fading="Non-fading")
        ana_nf = analytical_coverage_probability(ths, nf)
        mc_nf, _ = simulate_bpp_monte_carlo(ths, nf, num_trials=12000, seed=202)
        out.append(_check(
            "bpp_nf_mc", g9, "Coverage P_c(T) without fading, analytical vs Monte Carlo (max gap)", "Theorem 2 (no fading)",
            0.0, float(np.max(np.abs(ana_nf - mc_nf))), 0.025, "",
        ))
    return out
