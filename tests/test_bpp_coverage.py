"""Tests for Paper [9] BPP stochastic geometry coverage & rate and regional ROI grid."""

from __future__ import annotations

import numpy as np
import pytest

from src.coverage.grid import evaluate_roi_grid, evaluate_target_terminal
from src.models import ScenarioConfig
from src.orbit.propagator import generate_walker_states
from src.stochastic_geo.bpp_model import (
    BPPParams,
    analytical_average_rate_bps_hz,
    analytical_coverage_probability,
    estimate_effective_satellites,
    params_from_scenario,
    simulate_bpp_monte_carlo,
)


@pytest.mark.parametrize("alpha", [2.0, 4.0])
def test_paper9_rayleigh_matches_monte_carlo(alpha: float) -> None:
    params = BPPParams(altitude_km=1200.0, num_satellites=720, num_channels=20, alpha=alpha, fading="Rayleigh")
    ths = np.array([-10.0, 0.0, 5.0, 10.0, 20.0, 25.0])
    ana = analytical_coverage_probability(ths, params)
    mc, rate_mc = simulate_bpp_monte_carlo(ths, params, num_trials=12000, seed=101)
    rate_ana = analytical_average_rate_bps_hz(params)

    np.testing.assert_allclose(ana, mc, atol=0.025)
    assert rate_ana == pytest.approx(rate_mc, abs=0.012)


def test_paper9_non_fading_matches_monte_carlo() -> None:
    params = BPPParams(altitude_km=1200.0, num_satellites=720, num_channels=20, alpha=2.0, fading="Non-fading")
    ths = np.array([-10.0, -5.0, 0.0, 5.0, 10.0, 20.0])
    ana = analytical_coverage_probability(ths, params)
    mc, _ = simulate_bpp_monte_carlo(ths, params, num_trials=12000, seed=202)
    np.testing.assert_allclose(ana, mc, atol=0.025)


def test_paper9_channel_reuse_rate_tradeoff_and_neff() -> None:
    p_k1 = BPPParams(altitude_km=1200.0, num_satellites=720, num_channels=1, alpha=2.0, fading="Rayleigh")
    p_k20 = BPPParams(altitude_km=1200.0, num_satellites=720, num_channels=20, alpha=2.0, fading="Rayleigh")
    # Reusing 20 channels instead of 1 improves per-user rate by suppressing interference (Paper [9] Fig. 4)
    assert analytical_average_rate_bps_hz(p_k20) > analytical_average_rate_bps_hz(p_k1)

    n_eff, _, _ = estimate_effective_satellites(1200.0, 53.2, 24, 30, 30.0, p_k20)
    assert 300.0 <= n_eff <= 1500.0


def test_scenario_rf_bridge_and_roi_grid_evaluation() -> None:
    scenario = ScenarioConfig()
    bpp_rf = params_from_scenario(scenario)
    pc_rf = float(analytical_coverage_probability(scenario.required_snr_db, bpp_rf))
    assert 0.0 <= pc_rf <= 1.0

    sat_states = generate_walker_states(
        altitude_km=scenario.altitude_km,
        inclination_deg=scenario.inclination_deg,
        num_planes=scenario.num_planes,
        sats_per_plane=scenario.sats_per_plane,
        timestamp_utc=scenario.timestamp_utc,
    )
    target = evaluate_target_terminal(scenario, sat_states)
    assert target.serving_satellite is not None
    assert target.link_budget is not None
    assert target.link_budget.snr_db > 0.0

    roi = evaluate_roi_grid(scenario, sat_states, grid_n=10)
    assert roi.snr_db.shape == (10, 10)
    assert 0.0 <= roi.area_coverage_pct <= 100.0
    assert roi.mean_visible_sats > 0.0
