"""Satellite pass timeline over the target terminal.

Propagates the constellation over a time window and evaluates, at each step, the
serving (highest-elevation) satellite's geometry and the Paper [5] TR 38.811
link budget. This shows how elevation, path loss, SNR, delay and Doppler change
as satellites rise and set, and lists the visibility windows (passes).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from src.channel.link_budget import compute_link_budget_vectorized
from src.models import ScenarioConfig, TERMINAL_PRESETS
from src.orbit.geometry import compute_link_geometry_matrix
from src.orbit.propagator import (
    generate_walker_states,
    load_bundled_tle_triples,
    propagate_tle_triples,
)


@dataclass
class PassWindow:
    """Single contiguous visibility pass over the target terminal."""

    sat_name: str
    start_utc: datetime
    end_utc: datetime
    duration_min: float
    max_elevation_deg: float
    min_slant_range_km: float
    peak_abs_doppler_khz: float


@dataclass
class TimeSeriesResult:
    """Time-series link metrics and pass summary over the simulation horizon."""

    timestamps_utc: list[datetime]
    elapsed_min: np.ndarray
    serving_sat_names: list[str]
    elevation_deg: np.ndarray
    slant_range_km: np.ndarray
    one_way_delay_ms: np.ndarray
    doppler_shift_khz: np.ndarray
    doppler_rate_hz_s: np.ndarray
    total_path_loss_db: np.ndarray
    snr_db: np.ndarray
    link_margin_db: np.ndarray
    visible_count: np.ndarray
    passes: list[PassWindow]
    serving_changes: int
    availability_pct: float


def simulate_pass_timeseries(
    scenario: ScenarioConfig,
    duration_min: int = 120,
    step_s: int = 60,
    steered_beam: bool = True,
    tle_triples_override: list[tuple[str, str, str]] | None = None,
) -> TimeSeriesResult:
    """Propagate the constellation across [t0, t0 + duration_min] and evaluate target metrics."""
    n_steps = max(2, int((duration_min * 60) // max(10, step_s)) + 1)
    timestamps = [scenario.timestamp_utc + timedelta(seconds=i * step_s) for i in range(n_steps)]
    elapsed_min = np.array([i * step_s / 60.0 for i in range(n_steps)], dtype=float)

    triples = tle_triples_override
    if triples is None and scenario.source_mode != "Walker Parametric":
        triples = load_bundled_tle_triples(scenario.celestrak_group)

    term_prof = TERMINAL_PRESETS[scenario.terminal_type]

    serving_names: list[str] = []
    el_arr = np.full(n_steps, np.nan)
    rng_arr = np.full(n_steps, np.nan)
    delay_arr = np.full(n_steps, np.nan)
    dop_arr = np.full(n_steps, np.nan)
    pl_arr = np.full(n_steps, np.nan)
    snr_arr = np.full(n_steps, np.nan)
    margin_arr = np.full(n_steps, np.nan)
    vis_cnt_arr = np.zeros(n_steps, dtype=int)

    active_passes: dict[str, dict] = {}
    completed_passes: list[PassWindow] = []

    def _close_pass(name: str, p: dict) -> None:
        completed_passes.append(
            PassWindow(
                sat_name=name,
                start_utc=p["start"],
                end_utc=p["end"],
                duration_min=(p["end"] - p["start"]).total_seconds() / 60.0 + (step_s / 60.0),
                max_elevation_deg=p["max_el"],
                min_slant_range_km=p["min_rng"],
                peak_abs_doppler_khz=p["peak_dop"],
            )
        )

    target_lat_a = np.array([scenario.target_lat])
    target_lon_a = np.array([scenario.target_lon])

    for k, ts in enumerate(timestamps):
        if scenario.source_mode == "Walker Parametric" or not triples:
            sats = generate_walker_states(
                altitude_km=scenario.altitude_km,
                inclination_deg=scenario.inclination_deg,
                num_planes=scenario.num_planes,
                sats_per_plane=scenario.sats_per_plane,
                timestamp_utc=ts,
                name_prefix=scenario.orbit_type.value,
            )
        else:
            sats = propagate_tle_triples(triples, ts)

        if not sats:
            serving_names.append("None")
            continue

        sat_ecef = np.array([s.ecef_km for s in sats], dtype=float)
        sat_vel = np.array([s.vel_ecef_km_s for s in sats], dtype=float)
        geom = compute_link_geometry_matrix(
            ground_lats_deg=target_lat_a,
            ground_lons_deg=target_lon_a,
            sat_ecef_km=sat_ecef,
            sat_vel_ecef_km_s=sat_vel,
            freq_hz=scenario.freq_ghz * 1e9,
        )

        els = geom["elevation_deg"][0]
        rngs = geom["slant_range_km"][0]
        offs = geom["off_nadir_deg"][0]
        dels = geom["one_way_delay_ms"][0]
        dops = geom["doppler_shift_khz"][0]

        vis_indices = np.where(els >= scenario.min_elevation_deg)[0]
        vis_cnt_arr[k] = int(len(vis_indices))

        # Update pass windows for all visible satellites at step k
        vis_names_now = set()
        for idx in vis_indices:
            sname = sats[idx].name
            vis_names_now.add(sname)
            if sname not in active_passes:
                active_passes[sname] = {
                    "start": ts,
                    "end": ts,
                    "max_el": float(els[idx]),
                    "min_rng": float(rngs[idx]),
                    "peak_dop": abs(float(dops[idx])),
                }
            else:
                p = active_passes[sname]
                p["end"] = ts
                p["max_el"] = max(p["max_el"], float(els[idx]))
                p["min_rng"] = min(p["min_rng"], float(rngs[idx]))
                p["peak_dop"] = max(p["peak_dop"], abs(float(dops[idx])))

        for closed_name in [n for n in list(active_passes.keys()) if n not in vis_names_now]:
            _close_pass(closed_name, active_passes.pop(closed_name))

        if len(vis_indices) == 0:
            serving_names.append("Outage")
            continue

        best = int(vis_indices[np.argmax(els[vis_indices])])
        serving_names.append(sats[best].name)
        el_arr[k] = float(els[best])
        rng_arr[k] = float(rngs[best])
        delay_arr[k] = float(dels[best])
        dop_arr[k] = float(dops[best])

        # Paper [5] TR 38.811 + ITU-R link budget for the serving satellite
        res = compute_link_budget_vectorized(
            elevation_deg=np.array([els[best]]),
            slant_range_km=np.array([rngs[best]]),
            off_nadir_deg=np.array([offs[best]]),
            lat_deg=target_lat_a,
            lon_deg=target_lon_a,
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
        pl_arr[k] = float(res["total_path_loss_db"][0])
        snr_arr[k] = float(res["snr_db"][0])
        margin_arr[k] = float(res["link_margin_db"][0])

    for name, p in active_passes.items():
        _close_pass(name, p)
    completed_passes.sort(key=lambda pw: pw.start_utc)

    # Doppler rate (Hz/s) where consecutive serving satellite is the same
    dop_rate = np.full(n_steps, np.nan)
    for k in range(1, n_steps):
        if serving_names[k] == serving_names[k - 1] and serving_names[k] not in ("None", "Outage"):
            dop_rate[k] = ((dop_arr[k] - dop_arr[k - 1]) * 1000.0) / step_s

    # Number of times the highest-elevation (serving) satellite changes
    changes = 0
    prev_valid = None
    for sname in serving_names:
        if sname in ("None", "Outage"):
            continue
        if prev_valid is not None and sname != prev_valid:
            changes += 1
        prev_valid = sname

    return TimeSeriesResult(
        timestamps_utc=timestamps,
        elapsed_min=elapsed_min,
        serving_sat_names=serving_names,
        elevation_deg=el_arr,
        slant_range_km=rng_arr,
        one_way_delay_ms=delay_arr,
        doppler_shift_khz=dop_arr,
        doppler_rate_hz_s=dop_rate,
        total_path_loss_db=pl_arr,
        snr_db=snr_arr,
        link_margin_db=margin_arr,
        visible_count=vis_cnt_arr,
        passes=completed_passes,
        serving_changes=changes,
        availability_pct=100.0 * float(np.mean(vis_cnt_arr > 0)),
    )
