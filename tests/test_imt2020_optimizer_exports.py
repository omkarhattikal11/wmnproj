"""Tests for Paper [13] IMT-2020 KPIs, Paper [15] optimizer, and MATLAB/STK exports."""

from __future__ import annotations

import json

import numpy as np

from src.coverage.grid import evaluate_roi_grid, evaluate_target_terminal
from src.coverage.multibeam import evaluate_multibeam_and_connectivity
from src.evaluation.imt2020_and_optimizer import (
    evaluate_imt2020_kpis,
    optimize_altitude_and_beamwidth,
)
from src.models import ScenarioConfig
from src.orbit.propagator import generate_walker_states
from src.validation.exports import (
    generate_matlab_validation_script,
    generate_stk_and_json_report,
)


def test_imt2020_scorecard_and_exports() -> None:
    sc = ScenarioConfig(num_planes=12, sats_per_plane=12, num_rx_antennas=2)
    sats = generate_walker_states(sc.altitude_km, sc.inclination_deg, sc.num_planes, sc.sats_per_plane)
    target = evaluate_target_terminal(sc, sats)
    roi = evaluate_roi_grid(sc, sats, grid_n=8)
    mc = evaluate_multibeam_and_connectivity(sc, sats, roi.lats_2d, roi.lons_2d)

    report = evaluate_imt2020_kpis(sc, roi, mc)
    assert report.total_checks == 6
    assert report.pass_count_2rx >= report.pass_count_1rx

    m_script = generate_matlab_validation_script(sc, target)
    assert "satelliteScenario" in m_script
    assert "walkerDelta" in m_script

    json_str = generate_stk_and_json_report(sc, target, roi, report)
    parsed = json.loads(json_str)
    assert "stk_walker_commands" in parsed
    assert parsed["imt2020_summary"]["total_checks"] == 6


def test_paper15_constellation_optimizer() -> None:
    sc = ScenarioConfig(num_planes=12, sats_per_plane=12, eirp_dbw=34.0, beamwidth_deg=45.0)
    opt = optimize_altitude_and_beamwidth(sc, n_alt=9, n_bw=9)
    assert opt.coverage_surface.shape == (9, 9)
    assert np.all((opt.coverage_surface >= 0.0) & (opt.coverage_surface <= 1.0))
    assert opt.optimal_coverage_prob >= opt.current_coverage_prob - 1e-6
    assert 350.0 <= opt.optimal_altitude_km <= 1500.0
    assert 10.0 <= opt.optimal_beamwidth_deg <= 90.0
