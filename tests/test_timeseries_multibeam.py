"""Tests for time-series pass windows, payload RTT/HARQ, and multi-connectivity."""

from __future__ import annotations

import numpy as np
import pytest

from src.coverage.grid import evaluate_roi_grid
from src.coverage.multibeam import evaluate_multibeam_and_connectivity
from src.models import PayloadType, ScenarioConfig
from src.orbit.propagator import generate_walker_states
from src.orbit.timeseries import simulate_pass_timeseries


def test_timeseries_passes_handovers_and_payload_rtt() -> None:
    sc_trans = ScenarioConfig(
        num_planes=8,
        sats_per_plane=10,
        payload_type=PayloadType.TRANSPARENT,
        min_elevation_deg=15.0,
    )
    sc_regen = ScenarioConfig(**{**sc_trans.__dict__, "payload_type": PayloadType.REGENERATIVE})

    ts_trans = simulate_pass_timeseries(sc_trans, duration_min=60, step_s=120)
    ts_regen = simulate_pass_timeseries(sc_regen, duration_min=60, step_s=120)

    assert len(ts_trans.timestamps_utc) == 31
    assert len(ts_trans.passes) > 0
    assert ts_trans.availability_pct > 50.0
    assert np.nanmean(ts_trans.payload_rtt_ms) > np.nanmean(ts_regen.payload_rtt_ms)
    assert ts_trans.harq_processes_needed > ts_regen.harq_processes_needed


def test_multibeam_sinr_and_hybrid_ntn_tn() -> None:
    sc = ScenarioConfig(
        num_planes=12,
        sats_per_plane=12,
        reuse_factor=2,
        enable_terrestrial_layer=True,
        min_elevation_deg=15.0,
    )
    sats = generate_walker_states(sc.altitude_km, sc.inclination_deg, sc.num_planes, sc.sats_per_plane)
    roi = evaluate_roi_grid(sc, sats, grid_n=8)
    mc = evaluate_multibeam_and_connectivity(sc, sats, roi.lats_2d, roi.lons_2d)

    assert mc.visible_sat_count >= 1
    assert mc.serving_sinr_db <= mc.serving_snr_db + 1e-6
    assert mc.hybrid_ntn_tn_coverage_pct >= mc.ntn_only_coverage_pct
    assert len(mc.terrestrial_stations) > 0
