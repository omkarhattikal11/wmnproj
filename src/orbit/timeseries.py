"""Dynamic time-series propagation, visibility windows, delay/Doppler, and handovers.

Covers Review 1 Papers [1], [8], and [14]:
- Transparent (bent-pipe) vs. Regenerative (on-board gNB) payload RTT & HARQ checks
- Dynamic satellite pass timelines, Doppler shift & Doppler rate, and visibility windows
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from src.channel.link_budget import compute_link_budget_vectorized
from src.models import PayloadType, ScenarioConfig, TERMINAL_PRESETS
from src.orbit.geometry import (
    SPEED_OF_LIGHT_M_S,
    compute_link_geometry_matrix,
    slant_range_from_elevation,
)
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
    payload_rtt_ms: np.ndarray
    doppler_shift_khz: np.ndarray
    doppler_rate_hz_s: np.ndarray
    snr_db: np.ndarray
    sinr_db: np.ndarray
    link_margin_db: np.ndarray
    visible_count: np.ndarray
    differential_delay_ms: np.ndarray
    passes: list[PassWindow]
    handover_count: int
    availability_pct: float
    dual_connectivity_pct: float
    harq_processes_needed: int


def _payload_rtt_ms(
    service_range_km: float,
    payload_type: PayloadType,
    altitude_km: float,
    gateway_elevation_deg: float,
) -> float:
    """Compute physical RTT [ms] for Transparent vs. Regenerative payload (Paper [1])."""
    tau_service_ms = (service_range_km * 1000.0 / SPEED_OF_LIGHT_M_S) * 1000.0
    if payload_type == PayloadType.REGENERATIVE:
        # On-board gNB terminates L1/L2/HARQ at satellite (+ ~3 ms baseband processing)
        return 2.0 * tau_service_ms + 3.0
    # Transparent (bent-pipe): Service link + Feeder link round trip (+ ~4 ms gNB+GW processing)
    feeder_range_km = float(slant_range_from_elevation(gateway_elevation_deg, altitude_km))
    tau_feeder_ms = (feeder_range_km * 1000.0 / SPEED_OF_LIGHT_M_S) * 1000.0
    return 2.0 * (tau_service_ms + tau_feeder_ms) + 4.0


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
    rx_array_gain_db = 10.0 * np.log10(max(1, scenario.num_rx_antennas))

    serving_names: list[str] = []
    el_arr = np.full(n_steps, np.nan)
    rng_arr = np.full(n_steps, np.nan)
    delay_arr = np.full(n_steps, np.nan)
    rtt_arr = np.full(n_steps, np.nan)
    dop_arr = np.full(n_steps, np.nan)
    snr_arr = np.full(n_steps, np.nan)
    sinr_arr = np.full(n_steps, np.nan)
    margin_arr = np.full(n_steps, np.nan)
    vis_cnt_arr = np.zeros(n_steps, dtype=int)
    diff_delay_arr = np.full(n_steps, np.nan)

    # Track per-satellite pass intervals
    active_passes: dict[str, dict] = {}
    completed_passes: list[PassWindow] = []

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

        # Close passes that exited visibility
        for closed_name in [n for n in list(active_passes.keys()) if n not in vis_names_now]:
            p = active_passes.pop(closed_name)
            dur = (p["end"] - p["start"]).total_seconds() / 60.0 + (step_s / 60.0)
            completed_passes.append(
                PassWindow(
                    sat_name=closed_name,
                    start_utc=p["start"],
                    end_utc=p["end"],
                    duration_min=dur,
                    max_elevation_deg=p["max_el"],
                    min_slant_range_km=p["min_rng"],
                    peak_abs_doppler_khz=p["peak_dop"],
                )
            )

        if len(vis_indices) == 0:
            serving_names.append("Outage")
            continue

        # Sort visible satellites descending by elevation
        vis_sorted = vis_indices[np.argsort(-els[vis_indices])]
        best = int(vis_sorted[0])
        serving_names.append(sats[best].name)
        el_arr[k] = float(els[best])
        rng_arr[k] = float(rngs[best])
        delay_arr[k] = float(dels[best])
        rtt_arr[k] = _payload_rtt_ms(
            float(rngs[best]),
            scenario.payload_type,
            sats[best].alt_km,
            scenario.gateway_elevation_deg,
        )
        dop_arr[k] = float(dops[best])

        if len(vis_sorted) >= 2:
            second = int(vis_sorted[1])
            diff_delay_arr[k] = abs(float(dels[best]) - float(dels[second]))

        # Compute serving SNR (+ multi-Rx array gain)
        res_all = compute_link_budget_vectorized(
            elevation_deg=els[vis_sorted],
            slant_range_km=rngs[vis_sorted],
            off_nadir_deg=offs[vis_sorted],
            lat_deg=np.full(len(vis_sorted), scenario.target_lat),
            lon_deg=np.full(len(vis_sorted), scenario.target_lon),
            freq_ghz=scenario.freq_ghz,
            bandwidth_mhz=scenario.bandwidth_mhz,
            eirp_dbw=scenario.eirp_dbw,
            beamwidth_deg=scenario.beamwidth_deg,
            terminal_profile=term_prof,
            terminal_g_over_t_override=scenario.terminal_g_over_t_db_k + rx_array_gain_db,
            environment=scenario.environment,
            required_snr_db=scenario.required_snr_db,
            rain_unavailability_pct=scenario.rain_unavailability_pct,
            channel_condition=scenario.channel_condition,
            steered_beam=steered_beam,
        )
        snr_best_lin = 10.0 ** (res_all["snr_db"][0] / 10.0)
        snr_arr[k] = float(res_all["snr_db"][0])

        # Co-channel interference from other visible satellites assigned to same color (idx % K)
        best_color = best % max(1, scenario.reuse_factor)
        co_mask = np.array([(int(idx) != best) and (int(idx) % max(1, scenario.reuse_factor) == best_color) for idx in vis_sorted])
        if np.any(co_mask):
            # Interfering satellites radiate off-boresight / sidelobe (~15 dB suppression)
            sidelobe_factor = 10.0 ** (-15.0 / 10.0)
            inr_sum = float(np.sum(np.power(10.0, res_all["snr_db"][co_mask] / 10.0) * sidelobe_factor))
            sinr_lin = snr_best_lin / (1.0 + inr_sum)
            sinr_arr[k] = 10.0 * np.log10(max(sinr_lin, 1e-12))
        else:
            sinr_arr[k] = snr_arr[k]

        margin_arr[k] = sinr_arr[k] - scenario.required_snr_db

    # Close remaining open passes at horizon end
    for name, p in active_passes.items():
        dur = (p["end"] - p["start"]).total_seconds() / 60.0 + (step_s / 60.0)
        completed_passes.append(
            PassWindow(
                sat_name=name,
                start_utc=p["start"],
                end_utc=p["end"],
                duration_min=dur,
                max_elevation_deg=p["max_el"],
                min_slant_range_km=p["min_rng"],
                peak_abs_doppler_khz=p["peak_dop"],
            )
        )
    completed_passes.sort(key=lambda pw: pw.start_utc)

    # Doppler rate (Hz/s) where consecutive serving sat is the same
    dop_rate = np.full(n_steps, np.nan)
    for k in range(1, n_steps):
        if serving_names[k] == serving_names[k - 1] and serving_names[k] not in ("None", "Outage"):
            dop_rate[k] = ((dop_arr[k] - dop_arr[k - 1]) * 1000.0) / step_s

    # Handovers between consecutive valid serving satellites
    handovers = 0
    prev_valid = None
    for sname in serving_names:
        if sname in ("None", "Outage"):
            continue
        if prev_valid is not None and sname != prev_valid:
            handovers += 1
        prev_valid = sname

    avail_pct = 100.0 * float(np.mean(vis_cnt_arr > 0))
    dual_pct = 100.0 * float(np.mean(vis_cnt_arr >= 2))

    # 3GPP Rel-17 NR-NTN HARQ processes required ~= ceil(max_RTT_ms / 1ms slot)
    max_rtt = float(np.nanmax(rtt_arr)) if np.any(np.isfinite(rtt_arr)) else 0.0
    harq_needed = int(np.ceil(max_rtt))

    return TimeSeriesResult(
        timestamps_utc=timestamps,
        elapsed_min=elapsed_min,
        serving_sat_names=serving_names,
        elevation_deg=el_arr,
        slant_range_km=rng_arr,
        one_way_delay_ms=delay_arr,
        payload_rtt_ms=rtt_arr,
        doppler_shift_khz=dop_arr,
        doppler_rate_hz_s=dop_rate,
        snr_db=snr_arr,
        sinr_db=sinr_arr,
        link_margin_db=margin_arr,
        visible_count=vis_cnt_arr,
        differential_delay_ms=diff_delay_arr,
        passes=completed_passes,
        handover_count=handovers,
        availability_pct=avail_pct,
        dual_connectivity_pct=dual_pct,
        harq_processes_needed=harq_needed,
    )
