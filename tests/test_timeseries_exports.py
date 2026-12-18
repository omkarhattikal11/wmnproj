"""Tests for the satellite pass timeline and MATLAB/STK validation exports."""

from __future__ import annotations

import json

import numpy as np

from src.coverage.grid import evaluate_roi_grid, evaluate_target_terminal
from src.models import ScenarioConfig
from src.orbit.propagator import generate_walker_states
from src.orbit.timeseries import simulate_pass_timeseries
from src.validation.exports import (
    generate_matlab_validation_script,
    generate_stk_and_json_report,
)


def test_timeseries_passes_and_link_metrics() -> None:
    sc = ScenarioConfig(num_planes=8, sats_per_plane=10, min_elevation_deg=15.0)
    ts = simulate_pass_timeseries(sc, duration_min=60, step_s=120)

    assert len(ts.timestamps_utc) == 31
    assert len(ts.passes) > 0
    assert ts.availability_pct > 50.0
    valid = np.isfinite(ts.elevation_deg)
    assert np.all(ts.elevation_deg[valid] >= sc.min_elevation_deg)
    # Link budget consistency: margin = SNR - required SNR
    assert np.allclose(ts.link_margin_db[valid], ts.snr_db[valid] - sc.required_snr_db)
    # Delay is slant range / speed of light
    assert np.allclose(ts.one_way_delay_ms[valid], ts.slant_range_km[valid] / 299.792458, rtol=1e-6)


def test_matlab_and_stk_exports() -> None:
    sc = ScenarioConfig(num_planes=12, sats_per_plane=12)
    sats = generate_walker_states(sc.altitude_km, sc.inclination_deg, sc.num_planes, sc.sats_per_plane)
    target = evaluate_target_terminal(sc, sats)
    roi = evaluate_roi_grid(sc, sats, grid_n=8)

    m_script = generate_matlab_validation_script(sc, target)
    assert "satelliteScenario" in m_script
    assert "walkerDelta" in m_script

    parsed = json.loads(generate_stk_and_json_report(sc, target, roi))
    assert "stk_walker_commands" in parsed
    assert "imt2020_summary" not in parsed
