"""Tests for satellite-ground geometry and Skyfield/SGP4 propagation."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from src.orbit.geometry import (
    SPEED_OF_LIGHT_M_S,
    compute_footprint_segments,
    compute_link_geometry_matrix,
    ecef_to_geodetic,
    elevation_from_slant_range,
    geodetic_to_ecef,
    slant_range_from_elevation,
)
from src.orbit.propagator import (
    generate_walker_states,
    load_bundled_tle_triples,
    propagate_tle_triples,
)


def test_slant_range_zenith_and_inverse() -> None:
    alt_km = 550.0
    d_zenith = float(slant_range_from_elevation(90.0, alt_km))
    assert d_zenith == pytest.approx(alt_km, rel=1e-9)

    els = np.array([10.0, 25.0, 45.0, 70.0, 90.0])
    d_arr = slant_range_from_elevation(els, alt_km)
    assert np.all(np.diff(d_arr) < 0)
    el_rec = elevation_from_slant_range(d_arr, alt_km)
    np.testing.assert_allclose(el_rec, els, atol=1e-5)


def test_geodetic_ecef_roundtrip() -> None:
    lats = np.array([-33.86, 0.0, 12.97, 64.14])
    lons = np.array([151.21, -78.5, 77.59, -21.94])
    alts = np.array([550.0, 1200.0, 8062.0, 35786.0])
    x, y, z = geodetic_to_ecef(lats, lons, alts)
    lat2, lon2, alt2 = ecef_to_geodetic(x, y, z)
    np.testing.assert_allclose(lat2, lats, atol=1e-6)
    np.testing.assert_allclose(lon2, lons, atol=1e-6)
    np.testing.assert_allclose(alt2, alts, atol=1e-6)


def test_link_geometry_zenith_satellite() -> None:
    lat, lon, alt = 12.97, 77.59, 600.0
    sx, sy, sz = geodetic_to_ecef(lat, lon, alt)
    geom = compute_link_geometry_matrix(
        ground_lats_deg=np.array([lat]),
        ground_lons_deg=np.array([lon]),
        sat_ecef_km=np.array([[sx, sy, sz]]),
        sat_vel_ecef_km_s=np.array([[0.0, 0.0, 0.0]]),
        freq_hz=20e9,
    )
    assert geom["elevation_deg"][0, 0] == pytest.approx(90.0, abs=1e-5)
    assert geom["slant_range_km"][0, 0] == pytest.approx(alt, abs=1e-5)
    assert geom["off_nadir_deg"][0, 0] == pytest.approx(0.0, abs=1e-4)
    expected_delay_ms = (alt * 1000.0 / SPEED_OF_LIGHT_M_S) * 1000.0
    assert geom["one_way_delay_ms"][0, 0] == pytest.approx(expected_delay_ms, rel=1e-6)


def test_bundled_tles_propagate_via_skyfield() -> None:
    epoch = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)
    for group in ("starlink", "oneweb", "other-comm", "geo"):
        triples = load_bundled_tle_triples(group)
        assert len(triples) > 0
        states = propagate_tle_triples(triples, epoch)
        assert len(states) == len(triples)


def test_walker_generation_and_footprint_wrapping() -> None:
    states = generate_walker_states(550.0, 53.2, 6, 8)
    assert len(states) == 48
    assert all(549.0 <= s.alt_km <= 551.0 for s in states)

    segs = compute_footprint_segments(0.0, 178.0, 1200.0, 10.0)
    assert len(segs) >= 2
    for seg in segs:
        for i in range(1, len(seg)):
            assert abs(seg[i][1] - seg[i - 1][1]) <= 180.0
