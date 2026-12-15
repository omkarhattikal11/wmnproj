"""Tests for Paper [10] Cox point process (LEO/MEO) and Paper [12] shadowing."""

from __future__ import annotations

import numpy as np
import pytest

from src.models import EnvironmentType
from src.stochastic_geo.bpp_model import BPPParams, analytical_coverage_probability
from src.stochastic_geo.cox_and_shadowing import (
    CoxParams,
    cox_analytical_coverage_probability,
    cox_no_satellite_probability,
    shadowing_adjusted_bpp_coverage,
    simulate_cox_monte_carlo,
)


@pytest.mark.parametrize(
    "params",
    [
        CoxParams(altitude_km=1200.0, num_orbits=24, sats_per_orbit=30.0, num_channels=20, min_elevation_deg=10.0),
        CoxParams(altitude_km=8062.0, num_orbits=4, sats_per_orbit=6.0, num_channels=4, min_elevation_deg=10.0),
    ],
)
def test_cox_leo_and_meo_match_monte_carlo(params: CoxParams) -> None:
    ths = np.array([-10.0, 0.0, 5.0, 10.0, 20.0])
    p_void = cox_no_satellite_probability(params)
    ana = cox_analytical_coverage_probability(ths, params)
    mc, void_mc = simulate_cox_monte_carlo(ths, params, num_trials=2500, seed=77)

    assert p_void == pytest.approx(void_mc, abs=0.015)
    np.testing.assert_allclose(ana, mc, atol=0.035)


def test_paper12_shadowing_reduces_coverage_in_dense_urban() -> None:
    bpp_p = BPPParams(altitude_km=550.0, num_satellites=528, num_channels=4)
    ths = np.array([-5.0, 0.0, 5.0])
    pc_clean = analytical_coverage_probability(ths, bpp_p)
    pc_sub = shadowing_adjusted_bpp_coverage(ths, bpp_p, EnvironmentType.SUBURBAN, 20.0)
    pc_du = shadowing_adjusted_bpp_coverage(ths, bpp_p, EnvironmentType.DENSE_URBAN, 20.0)

    assert np.all(pc_du <= pc_sub + 1e-6)
    assert np.all(pc_du[:2] < pc_clean[:2])
    assert np.any(np.abs(pc_sub - pc_clean) > 0.01)
