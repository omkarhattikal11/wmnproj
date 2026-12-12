"""Tests for Paper [5] 3GPP TR 38.811 channel model and RF link budget."""

from __future__ import annotations

import numpy as np
import pytest

from src.channel.atmospheric import compute_atmospheric_losses_point
from src.channel.link_budget import compute_link_budget
from src.channel.tr38811 import (
    clutter_and_shadow_params,
    free_space_path_loss_db,
    los_probability,
    scintillation_loss_db,
)
from src.models import EnvironmentType, TERMINAL_PRESETS, TerminalType


def test_tr38811_los_probability_tables() -> None:
    els = np.array([10.0, 30.0, 60.0, 90.0])
    p_du = los_probability(els, EnvironmentType.DENSE_URBAN)
    p_sub = los_probability(els, EnvironmentType.SUBURBAN)
    assert np.all(np.diff(p_du) > 0)
    assert np.all(np.diff(p_sub) > 0)
    assert np.all(p_sub >= p_du)
    assert p_du[0] == pytest.approx(0.282)
    assert p_sub[-1] == pytest.approx(0.998)


def test_clutter_loss_and_shadow_fading_scaling() -> None:
    _, _, cl_s = clutter_and_shadow_params(20.0, EnvironmentType.DENSE_URBAN, 2.0)
    _, _, cl_ka = clutter_and_shadow_params(20.0, EnvironmentType.DENSE_URBAN, 20.0)
    assert float(cl_ka) > float(cl_s) > 0.0

    _, _, cl_sub = clutter_and_shadow_params(20.0, EnvironmentType.SUBURBAN, 20.0)
    assert float(cl_ka) > float(cl_sub)

    assert float(scintillation_loss_db(20.0, 20.0, 45.0)) == pytest.approx(0.48)
    assert float(scintillation_loss_db(20.0, 2.0, 10.0)) > 0.0
    assert float(scintillation_loss_db(20.0, 2.0, 45.0)) == pytest.approx(0.0)


def test_itur_atmospheric_losses_physical_ordering() -> None:
    s_low = compute_atmospheric_losses_point(12.97, 77.59, 2.0, 20.0, 1.0, 0.6)
    ka_low = compute_atmospheric_losses_point(12.97, 77.59, 20.0, 20.0, 1.0, 0.6)
    ka_high = compute_atmospheric_losses_point(12.97, 77.59, 20.0, 70.0, 1.0, 0.6)
    assert ka_low["itur_total_db"] > s_low["itur_total_db"] > 0.0
    assert ka_low["itur_total_db"] > ka_high["itur_total_db"]


def test_link_budget_elevation_and_terminal_ordering() -> None:
    # VSAT must strictly outperform Handheld; higher elevation must beat lower elevation
    lb_low = compute_link_budget(
        elevation_deg=20.0,
        slant_range_km=1250.0,
        off_nadir_deg=50.0,
        lat_deg=12.97,
        lon_deg=77.59,
        freq_ghz=20.0,
        bandwidth_mhz=30.0,
        eirp_dbw=34.0,
        beamwidth_deg=45.0,
        terminal_profile=TERMINAL_PRESETS[TerminalType.VSAT],
        terminal_g_over_t_override=None,
        environment=EnvironmentType.SUBURBAN,
    )
    lb_high = compute_link_budget(
        elevation_deg=70.0,
        slant_range_km=580.0,
        off_nadir_deg=15.0,
        lat_deg=12.97,
        lon_deg=77.59,
        freq_ghz=20.0,
        bandwidth_mhz=30.0,
        eirp_dbw=34.0,
        beamwidth_deg=45.0,
        terminal_profile=TERMINAL_PRESETS[TerminalType.VSAT],
        terminal_g_over_t_override=None,
        environment=EnvironmentType.SUBURBAN,
    )
    lb_handheld = compute_link_budget(
        elevation_deg=70.0,
        slant_range_km=580.0,
        off_nadir_deg=15.0,
        lat_deg=12.97,
        lon_deg=77.59,
        freq_ghz=2.0,
        bandwidth_mhz=10.0,
        eirp_dbw=34.0,
        beamwidth_deg=45.0,
        terminal_profile=TERMINAL_PRESETS[TerminalType.HANDHELD],
        terminal_g_over_t_override=None,
        environment=EnvironmentType.SUBURBAN,
    )
    assert lb_high.total_path_loss_db < lb_low.total_path_loss_db
    assert lb_high.snr_db > lb_low.snr_db
    assert lb_high.snr_los_db > lb_high.snr_db > lb_high.snr_nlos_db
    assert lb_high.snr_db > lb_handheld.snr_db
    assert lb_high.fspl_db == pytest.approx(float(free_space_path_loss_db(580.0, 20.0)), rel=1e-6)
