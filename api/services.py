"""Backend services: run the Paper [5] / Paper [9] engine and shape JSON responses.

Every function returns plain JSON-safe data (lists, floats, None for NaN), including the
intermediate quantities the website needs to explain each result step by step.
"""

from __future__ import annotations

import dataclasses
import enum
import math
import time
from datetime import datetime
from typing import Any

import numpy as np

from api.schemas import BPPIn, ScenarioIn, SnapshotIn, TimelineIn
from src.channel.link_budget import K_BOLTZMANN_DBW_K_HZ, compute_link_budget_vectorized
from src.channel.tr38811 import (
    LOS_PROB_TABLE,
    REFERENCE_ANGLES_DEG,
    SF_CL_TABLES,
    TROPO_SCINTILLATION_DB,
    _table_indices,
    infer_band,
)
from src.coverage.grid import evaluate_roi_grid, evaluate_target_terminal
from src.models import (
    CONSTELLATION_PRESETS,
    ROI_PRESETS,
    TERMINAL_PRESETS,
    EnvironmentType,
    FrequencyBand,
    SatelliteState,
    TerminalType,
)
from src.orbit.geometry import (
    EARTH_RADIUS_KM,
    SPEED_OF_LIGHT_M_S,
    compute_footprint_segments,
    earth_central_angle_footprint,
    off_nadir_angle,
    slant_range_from_elevation,
)
from src.orbit.propagator import (
    fetch_celestrak_tle_triples,
    generate_walker_states,
    load_bundled_tle_triples,
    propagate_tle_triples,
)
from src.orbit.timeseries import simulate_pass_timeseries
from src.stochastic_geo.bpp_model import (
    BPPParams,
    _fr,
    _r_bounds,
    _visible_interferer_prob,
    analytical_average_rate_bps_hz,
    analytical_coverage_probability,
    estimate_effective_satellites,
    params_from_scenario,
    simulate_bpp_monte_carlo,
    simulate_walker_latitude_sinr,
)
from src.validation.exports import generate_matlab_validation_script, generate_stk_and_json_report
from src.validation.reference_checks import run_reference_checks


# --------------------------------------------------------------------------- helpers
def clean(obj: Any) -> Any:
    """Convert numpy / dataclass / enum / datetime values into JSON-safe Python values."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, datetime):
        return obj.isoformat()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return clean(dataclasses.asdict(obj))
    return obj


def _db(x: float) -> float:
    return 10.0 * math.log10(max(x, 1e-300))


_CELESTRAK_CACHE: dict[str, tuple[float, list[tuple[str, str, str]]]] = {}


def _load_satellites(scn: ScenarioIn) -> tuple[list[SatelliteState], str, str | None, list | None]:
    """Return (states, status message, warning, live TLE triples or None)."""
    cfg = scn.to_config()
    if scn.source_mode == "Walker Parametric":
        sats = generate_walker_states(
            cfg.altitude_km, cfg.inclination_deg, cfg.num_planes, cfg.sats_per_plane,
            cfg.timestamp_utc, name_prefix=cfg.orbit_type.value,
        )
        return sats, f"Walker-Delta {cfg.num_planes}×{cfg.sats_per_plane} = {len(sats)} satellites at {cfg.altitude_km:.0f} km", None, None
    if scn.source_mode == "Bundled TLE":
        sats = propagate_tle_triples(load_bundled_tle_triples(cfg.celestrak_group), cfg.timestamp_utc)
        return sats, f"Bundled synthetic TLEs ({len(sats)} satellites, group '{cfg.celestrak_group}')", None, None
    try:
        cached = _CELESTRAK_CACHE.get(cfg.celestrak_group)
        if cached and time.time() - cached[0] < 600:
            triples = cached[1]
        else:
            triples = fetch_celestrak_tle_triples(cfg.celestrak_group, max_sats=120)
            _CELESTRAK_CACHE[cfg.celestrak_group] = (time.time(), triples)
        sats = propagate_tle_triples(triples, cfg.timestamp_utc)
        return sats, f"Live CelesTrak TLEs ({len(sats)} satellites, group '{cfg.celestrak_group}')", None, triples
    except Exception as exc:  # network failure -> offline fallback
        sats = propagate_tle_triples(load_bundled_tle_triples(cfg.celestrak_group), cfg.timestamp_utc)
        warn = f"Live CelesTrak unavailable ({exc.__class__.__name__}); using bundled synthetic TLEs instead."
        return sats, f"Bundled synthetic TLEs ({len(sats)} satellites)", warn, None


# --------------------------------------------------------------------------- presets
def presets() -> dict[str, Any]:
    """Static configuration data plus the 3GPP TR 38.811 tables used by the channel model."""
    tables: dict[str, Any] = {}
    for env in EnvironmentType:
        tables[env.value] = {
            "los_probability_pct": (LOS_PROB_TABLE[env] * 100.0).round(1),
            "bands": {
                band.value: {k: v for k, v in SF_CL_TABLES[env][band].items()} for band in FrequencyBand
            },
        }
    return clean({
        "constellations": {k: dataclasses.asdict(v) for k, v in CONSTELLATION_PRESETS.items()},
        "rois": {k: dataclasses.asdict(v) for k, v in ROI_PRESETS.items()},
        "terminals": {k.value: dataclasses.asdict(v) for k, v in TERMINAL_PRESETS.items()},
        "environments": [e.value for e in EnvironmentType],
        "bands": [b.value for b in FrequencyBand],
        "tr38811": {
            "reference_elevations_deg": REFERENCE_ANGLES_DEG,
            "tables": tables,
            "tropo_scintillation_db": TROPO_SCINTILLATION_DB,
        },
        "constants": {
            "earth_radius_km": EARTH_RADIUS_KM,
            "speed_of_light_m_s": SPEED_OF_LIGHT_M_S,
            "k_boltzmann_dbw_k_hz": K_BOLTZMANN_DBW_K_HZ,
        },
    })


# --------------------------------------------------------------------------- snapshot
def snapshot(req: SnapshotIn) -> dict[str, Any]:
    """Satellites, target link budget, ROI grid and KPIs at one instant."""
    scn = req.scenario
    cfg = scn.to_config()
    sats, status, warning, _ = _load_satellites(scn)
    target = evaluate_target_terminal(cfg, sats, steered_beam=scn.steered_beam)
    grid = evaluate_roi_grid(cfg, sats, grid_n=req.grid_n, steered_beam=scn.steered_beam)

    # Satellites for the 2D map: nearest to the ROI centre (LEO shells are dense)
    c_lat = 0.5 * (cfg.lat_min + cfg.lat_max)
    c_lon = 0.5 * (cfg.lon_min + cfg.lon_max)
    def _dist(s: SatelliteState) -> float:
        return (s.lat_deg - c_lat) ** 2 + (((s.lon_deg - c_lon + 180.0) % 360.0) - 180.0) ** 2
    near = sorted(sats, key=_dist)[: (40 if cfg.altitude_km < 3000 else len(sats))]
    map_sats = [
        {
            "name": s.name, "lat": s.lat_deg, "lon": s.lon_deg, "alt_km": s.alt_km,
            "footprint": compute_footprint_segments(s.lat_deg, s.lon_deg, s.alt_km, cfg.min_elevation_deg, 61),
        }
        for s in near
    ]
    all_sats = [{"name": s.name, "lat": s.lat_deg, "lon": s.lon_deg, "alt_km": s.alt_km} for s in sats[:1500]]

    lb = target.link_budget
    srv = target.serving_satellite
    link = None
    if lb is not None:
        band = infer_band(cfg.freq_ghz)
        row = int(_table_indices(lb.elevation_deg))
        link = {
            **dataclasses.asdict(lb),
            "noise_bandwidth_db_hz": 10.0 * math.log10(cfg.bandwidth_mhz * 1e6),
            "k_boltzmann_dbw_k_hz": K_BOLTZMANN_DBW_K_HZ,
            "table_band": band.value,
            "table_row_index": row,
            "table_row_elevation_deg": float(REFERENCE_ANGLES_DEG[row]),
            "wavelength_m": SPEED_OF_LIGHT_M_S / (cfg.freq_ghz * 1e9),
            "serving_name": srv.name if srv else None,
            "serving_visible": bool(srv.is_visible) if srv else False,
        }

    # Paper [9] coverage probability for the same RF settings (scenario bridge)
    bpp_params = params_from_scenario(cfg)
    bpp_pc = float(analytical_coverage_probability(cfg.required_snr_db, bpp_params))

    beta = earth_central_angle_footprint(cfg.altitude_km, cfg.min_elevation_deg)
    geometry = {
        "earth_central_angle_deg": math.degrees(beta),
        "footprint_radius_km": EARTH_RADIUS_KM * beta,
        "footprint_area_km2": 2.0 * math.pi * EARTH_RADIUS_KM ** 2 * (1.0 - math.cos(beta)),
        "max_slant_range_km": float(slant_range_from_elevation(cfg.min_elevation_deg, cfg.altitude_km)),
        "max_off_nadir_deg": float(off_nadir_angle(cfg.min_elevation_deg, cfg.altitude_km)),
        "orbital_period_min": 2.0 * math.pi * math.sqrt((EARTH_RADIUS_KM + cfg.altitude_km) ** 3 / 398600.4418) / 60.0,
        "orbital_speed_km_s": math.sqrt(398600.4418 / (EARTH_RADIUS_KM + cfg.altitude_km)),
        "total_satellites": len(sats),
    }

    return clean({
        "status": status,
        "warning": warning,
        "timestamp_utc": cfg.timestamp_utc,
        "geometry": geometry,
        "map_satellites": map_sats,
        "all_satellites": all_sats,
        "visible": [dataclasses.asdict(v) for v in target.visible_satellites[:25]],
        "best_below_mask": dataclasses.asdict(srv) if (srv and not srv.is_visible) else None,
        "link_budget": link,
        "roi": {
            "lats": grid.lats_1d, "lons": grid.lons_1d,
            "snr_db": grid.snr_db, "link_margin_db": grid.link_margin_db,
            "coverage_prob_sf": grid.coverage_prob_sf, "visible_count": grid.visible_count,
            "throughput_mbps": grid.throughput_mbps, "best_elevation_deg": grid.best_elevation_deg,
            "area_coverage_pct": grid.area_coverage_pct, "mean_snr_db": grid.mean_snr_db,
            "mean_visible_sats": grid.mean_visible_sats, "mean_throughput_mbps": grid.mean_throughput_mbps,
        },
        "bpp_pc_at_required_snr": bpp_pc,
    })


# --------------------------------------------------------------------------- Paper [5] sweeps
def channel_sweep(scn: ScenarioIn) -> dict[str, Any]:
    """Path loss, LoS probability, clutter and margin versus elevation (10..90 deg)."""
    cfg = scn.to_config()
    els = np.arange(10.0, 90.01, 2.0)
    ranges = slant_range_from_elevation(els, cfg.altitude_km)
    offs = off_nadir_angle(els, cfg.altitude_km)
    lats = np.full_like(els, cfg.target_lat)
    lons = np.full_like(els, cfg.target_lon)
    term = TERMINAL_PRESETS[cfg.terminal_type]

    def _run(env: EnvironmentType, cond: str, profile=term, gt=cfg.terminal_g_over_t_db_k):
        return compute_link_budget_vectorized(
            els, ranges, offs, lats, lons, cfg.freq_ghz, cfg.bandwidth_mhz, cfg.eirp_dbw,
            cfg.beamwidth_deg, profile, gt, env, cfg.required_snr_db, cfg.rain_unavailability_pct,
            cond, scn.steered_beam,
        )

    envs = {}
    for env in EnvironmentType:
        blend = _run(env, "Expected (LoS/NLoS Blend)")
        los = _run(env, "Force LoS")
        nlos = _run(env, "Force NLoS")
        envs[env.value] = {
            "los_probability": blend["los_prob"],
            "clutter_loss_nlos_db": blend["clutter_loss_nlos_db"],
            "path_loss_blend_db": blend["total_path_loss_db"],
            "path_loss_los_db": los["total_path_loss_db"],
            "path_loss_nlos_db": nlos["total_path_loss_db"],
        }
    active = _run(cfg.environment, cfg.channel_condition)
    terminals = {}
    for t in TerminalType:
        prof = TERMINAL_PRESETS[t]
        res = _run(cfg.environment, cfg.channel_condition, prof, prof.g_over_t_db_k)
        terminals[t.value] = {"g_over_t_db_k": prof.g_over_t_db_k, "link_margin_db": res["link_margin_db"]}

    return clean({
        "elevation_deg": els,
        "slant_range_km": ranges,
        "fspl_db": active["fspl_db"],
        "atmospheric_db": active["atmospheric_total_db"],
        "environments": envs,
        "terminals": terminals,
        "active_snr_db": active["snr_db"],
        "active_coverage_prob_sf": active["coverage_prob_sf"],
    })


# --------------------------------------------------------------------------- Paper [9]
def _bpp_params(req: BPPIn) -> BPPParams:
    if req.mode == "benchmark":
        return BPPParams(
            altitude_km=req.altitude_km, num_satellites=float(req.num_satellites),
            num_channels=req.num_channels, ps_w=10.0, pi_w=10.0,
            noise_w=10 ** ((-98.0 - 30.0) / 10.0), alpha=req.alpha,
            min_elevation_deg=0.0, fading=req.fading,
        )
    p = params_from_scenario(req.scenario.to_config(), fading=req.fading)
    p.alpha = req.alpha
    return p


def bpp_analysis(req: BPPIn) -> dict[str, Any]:
    """Paper [9] coverage probability, rate, distance distribution and N_eff fit."""
    p = _bpp_params(req)
    cfg = req.scenario.to_config()
    if req.mode == "benchmark":
        walker_p = req.walker_planes
        walker_s = max(1, round(req.num_satellites / walker_p))
    else:
        walker_p, walker_s = cfg.num_planes, cfg.sats_per_plane

    ths = np.linspace(-20.0, 30.0, 51)
    ths_mc = np.linspace(-20.0, 30.0, 11)
    pc = analytical_coverage_probability(ths, p)
    pc_mc, rate_mc = simulate_bpp_monte_carlo(ths_mc, p, num_trials=req.mc_trials, seed=42)
    rate = analytical_average_rate_bps_hz(p)

    rmin, rmax, rant = _r_bounds(p.altitude_km, p.min_elevation_deg)
    n = float(p.num_satellites)
    u_max = float(_fr(rmax, rmin))
    m_int = max(0.0, n / max(1, p.num_channels) - 1.0)

    # Serving-distance distribution (Lemma 2): f(r0) = N (1 - F_R(r0))^(N-1) f_R(r0), r0 in [rmin, rmax]
    r_grid = np.linspace(rmin, rmax, 120)
    f_r = 2.0 * r_grid / (4.0 * EARTH_RADIUS_KM * (EARTH_RADIUS_KM + rmin))
    pdf = n * np.power(1.0 - _fr(r_grid, rmin), n - 1.0) * f_r
    rng = np.random.default_rng(7)
    rs = EARTH_RADIUS_KM + rmin
    n_int = max(1, int(round(n)))
    z = rng.uniform(-1.0, 1.0, size=(min(4000, max(200, 2_000_000 // n_int)), n_int))
    r0_samples = np.sqrt(EARTH_RADIUS_KM ** 2 + rs ** 2 - 2.0 * EARTH_RADIUS_KM * rs * z).min(axis=1)
    r0_samples = r0_samples[r0_samples <= rmax]

    median_r0 = float(np.median(r0_samples)) if len(r0_samples) else float("nan")
    snr_at = lambda r: _db(p.ps_w * r ** (-p.alpha) / p.noise_w)  # noqa: E731

    out: dict[str, Any] = {
        "params": {
            "altitude_km": p.altitude_km, "num_satellites": n, "num_channels": p.num_channels,
            "alpha": p.alpha, "fading": p.fading, "min_elevation_deg": p.min_elevation_deg,
            "ps_dbw": _db(p.ps_w), "pi_dbw": _db(p.pi_w), "noise_dbw": _db(p.noise_w),
        },
        "geometry": {
            "r_min_km": rmin, "r_max_km": rmax, "r_antipode_km": rant,
            "visible_cap_fraction": u_max,
            "expected_visible_sats": n * u_max,
            "p_no_satellite": (1.0 - u_max) ** n,
            "co_channel_interferers": m_int,
            "p_interferer_visible_at_median_r0": float(_visible_interferer_prob(np.array(median_r0), rmax, rant))
            if math.isfinite(median_r0) else None,
            "median_serving_distance_km": median_r0,
            "snr_at_r_min_db": snr_at(rmin),
            "snr_at_median_r0_db": snr_at(median_r0) if math.isfinite(median_r0) else None,
        },
        "thresholds_db": ths,
        "pc_analytical": pc,
        "thresholds_mc_db": ths_mc,
        "pc_monte_carlo": pc_mc,
        "rate_analytical": rate,
        "rate_monte_carlo": rate_mc,
        "pc_at_0db": float(analytical_coverage_probability(0.0, p)),
        "distance": {"r_km": r_grid, "pdf": pdf, "mc_samples_km": r0_samples[:3000]},
        "neff": None,
    }

    if req.fit_neff and n >= 6:
        pc_walker, _ = simulate_walker_latitude_sinr(
            ths_mc, p.altitude_km, cfg.inclination_deg, walker_p, walker_s, cfg.target_lat, p,
            num_snapshots=160, seed=7,
        )
        n_eff, _, _ = estimate_effective_satellites(
            p.altitude_km, cfg.inclination_deg, walker_p, walker_s, cfg.target_lat, p,
        )
        p_eff = BPPParams(**{**p.__dict__, "num_satellites": n_eff})
        out["neff"] = {
            "n_eff": n_eff, "n_actual": walker_p * walker_s,
            "walker_planes": walker_p, "walker_sats_per_plane": walker_s,
            "inclination_deg": cfg.inclination_deg, "user_lat_deg": cfg.target_lat,
            "pc_walker": pc_walker, "pc_fitted": analytical_coverage_probability(ths, p_eff),
        }
    return clean(out)


def bpp_sweeps(req: BPPIn) -> dict[str, Any]:
    """Paper [9] design sweeps: rate vs K, P_c vs altitude, P_c vs number of satellites."""
    p = _bpp_params(req)
    n = int(round(p.num_satellites))

    k_vals = np.unique(np.linspace(1, min(80, max(10, n // 4)), 18).astype(int))
    rates = np.array([analytical_average_rate_bps_hz(BPPParams(**{**p.__dict__, "num_channels": int(k)})) for k in k_vals])

    h_vals = np.linspace(300.0, 2000.0, 24)
    alt_curves = []
    for n_curve in sorted({n, 300, 720, 1500}):
        pcs = np.array([
            float(analytical_coverage_probability(0.0, BPPParams(**{**p.__dict__, "altitude_km": float(h), "num_satellites": float(n_curve)})))
            for h in h_vals
        ])
        i = int(np.argmax(pcs))
        alt_curves.append({"n": n_curve, "pc": pcs, "best_altitude_km": h_vals[i], "best_pc": pcs[i]})

    n_vals = np.unique(np.geomspace(max(p.num_channels + 1, 20), 6000, 26).astype(int))
    pc_n = np.array([
        float(analytical_coverage_probability(0.0, BPPParams(**{**p.__dict__, "num_satellites": float(nv)})))
        for nv in n_vals
    ])
    i_n = int(np.argmax(pc_n))
    return clean({
        "k_values": k_vals, "rate_vs_k": rates, "best_k": int(k_vals[int(np.argmax(rates))]),
        "altitudes_km": h_vals, "altitude_curves": alt_curves,
        "n_values": n_vals, "pc_vs_n": pc_n, "best_n": int(n_vals[i_n]), "best_pc_vs_n": pc_n[i_n],
        "altitude_km": p.altitude_km, "num_channels": p.num_channels,
    })


# --------------------------------------------------------------------------- timeline & exports
def timeline(req: TimelineIn) -> dict[str, Any]:
    scn = req.scenario
    _, _, warning, live = _load_satellites(scn) if scn.source_mode == "Live CelesTrak" else (None, None, None, None)
    ts = simulate_pass_timeseries(
        scn.to_config(), duration_min=req.duration_min, step_s=req.step_s,
        steered_beam=scn.steered_beam, tle_triples_override=live,
    )
    res = dataclasses.asdict(ts)
    res["timestamps_utc"] = [t.isoformat() for t in ts.timestamps_utc]
    res["warning"] = warning
    return clean(res)


def export(scn: ScenarioIn, kind: str, grid_n: int = 12) -> tuple[str, str, str]:
    """Return (content, filename, media type) for a validation export."""
    cfg = scn.to_config()
    sats, _, _, _ = _load_satellites(scn)
    target = evaluate_target_terminal(cfg, sats, steered_beam=scn.steered_beam)
    if kind == "matlab":
        return generate_matlab_validation_script(cfg, target), "validate_ntn_scenario.m", "text/plain"
    if kind == "stk":
        grid = evaluate_roi_grid(cfg, sats, grid_n=grid_n, steered_beam=scn.steered_beam)
        return generate_stk_and_json_report(cfg, target, grid), "ntn_stk_benchmark.json", "application/json"
    lb = target.link_budget
    rows = ["metric,value"]
    if lb is not None:
        for k, v in dataclasses.asdict(lb).items():
            rows.append(f"{k},{v}")
    return "\n".join(rows) + "\n", "ntn_link_budget.csv", "text/csv"


def validation() -> dict[str, Any]:
    checks = run_reference_checks(include_monte_carlo=True)
    return clean({"checks": checks, "passed": sum(c["passed"] for c in checks), "total": len(checks)})
