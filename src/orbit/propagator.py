"""Satellite orbit propagation via Skyfield/SGP4 and Walker-Delta generators."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import requests
from skyfield.api import EarthSatellite, load
from skyfield.framelib import itrs

from src.models import SatelliteState
from src.orbit.geometry import (
    EARTH_MU_KM3_S2,
    EARTH_OMEGA_RAD_S,
    EARTH_RADIUS_KM,
    ecef_to_geodetic,
)

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "sample_tles.json"

_TS = load.timescale(builtin=True)


def tle_checksum(line: str) -> str:
    """Compute standard NORAD TLE modulo-10 checksum on first 68 characters."""
    total = 0
    for ch in line[:68]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return str(total % 10)


def build_walker_tle_triples(
    altitude_km: float,
    inclination_deg: float,
    num_planes: int,
    sats_per_plane: int,
    phasing: int = 1,
    epoch_utc: datetime | None = None,
    name_prefix: str = "NTN-WALKER",
) -> list[tuple[str, str, str]]:
    """Build valid SGP4 TLE triples for a circular Walker-Delta constellation (i: T/P/F)."""
    if epoch_utc is None:
        epoch_utc = datetime(2026, 12, 12, 0, 0, 0, tzinfo=timezone.utc)
    else:
        epoch_utc = epoch_utc.astimezone(timezone.utc)

    year_2d = epoch_utc.year % 100
    day_of_year = (epoch_utc - datetime(epoch_utc.year, 1, 1, tzinfo=timezone.utc)).total_seconds() / 86400.0 + 1.0
    epoch_str = f"{year_2d:02d}{day_of_year:012.8f}"

    a_km = EARTH_RADIUS_KM + altitude_km
    n_rad_s = math.sqrt(EARTH_MU_KM3_S2 / (a_km ** 3))
    mean_motion_rev_day = n_rad_s * 86400.0 / (2.0 * math.pi)
    total_sats = max(1, num_planes * sats_per_plane)

    triples: list[tuple[str, str, str]] = []
    sat_idx = 0
    for p in range(num_planes):
        raan_deg = (360.0 * p / max(1, num_planes)) % 360.0
        for s in range(sats_per_plane):
            sat_idx += 1
            mean_anom_deg = (360.0 * s / max(1, sats_per_plane) + 360.0 * phasing * p / total_sats) % 360.0
            cat_num = 90000 + sat_idx
            l1_body = f"1 {cat_num:05d}U 26001A   {epoch_str}  .00000000  00000-0  00000-0 0  999"
            l2_body = (
                f"2 {cat_num:05d} {inclination_deg:8.4f} {raan_deg:8.4f} 0001000 "
                f"  0.0000 {mean_anom_deg:8.4f} {mean_motion_rev_day:11.8f}00001"
            )
            l1 = l1_body[:68] + tle_checksum(l1_body)
            l2 = l2_body[:68] + tle_checksum(l2_body)
            name = f"{name_prefix}-P{p+1:02d}-S{s+1:02d}"
            triples.append((name, l1, l2))
    return triples


def generate_walker_states(
    altitude_km: float,
    inclination_deg: float,
    num_planes: int,
    sats_per_plane: int,
    timestamp_utc: datetime | None = None,
    phasing: int = 1,
    name_prefix: str = "NTN",
) -> list[SatelliteState]:
    """Propagate an idealized circular Walker-Delta constellation directly in ECEF.

    Exact spherical orbital radius r = R_E + h ensures clean consistency with Paper [9]
    and 3GPP TR 38.811 geometry across LEO, MEO, and GEO altitudes.
    """
    if timestamp_utc is None:
        timestamp_utc = datetime.now(timezone.utc)
    else:
        timestamp_utc = timestamp_utc.astimezone(timezone.utc)

    t_ref = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    dt_s = (timestamp_utc - t_ref).total_seconds()

    r_km = EARTH_RADIUS_KM + altitude_km
    n_rad_s = math.sqrt(EARTH_MU_KM3_S2 / (r_km ** 3))
    v_orb_km_s = math.sqrt(EARTH_MU_KM3_S2 / r_km)
    inc = math.radians(inclination_deg)
    cos_inc, sin_inc = math.cos(inc), math.sin(inc)
    total_sats = max(1, num_planes * sats_per_plane)

    states: list[SatelliteState] = []
    idx = 0
    for p in range(num_planes):
        # Right ascension shifted by Earth rotation angle so ground track advances over time
        omega_node = math.radians(360.0 * p / max(1, num_planes)) - EARTH_OMEGA_RAD_S * dt_s
        cos_o, sin_o = math.cos(omega_node), math.sin(omega_node)
        for s in range(sats_per_plane):
            idx += 1
            u0 = math.radians(360.0 * s / max(1, sats_per_plane) + 360.0 * phasing * p / total_sats)
            u = u0 + n_rad_s * dt_s
            cos_u, sin_u = math.cos(u), math.sin(u)

            # Position in ECEF
            x = r_km * (cos_o * cos_u - sin_o * sin_u * cos_inc)
            y = r_km * (sin_o * cos_u + cos_o * sin_u * cos_inc)
            z = r_km * (sin_u * sin_inc)

            # Inertial velocity rotated into ECEF, minus Earth rotation (omega_E x r)
            vx_in = v_orb_km_s * (-cos_o * sin_u - sin_o * cos_u * cos_inc)
            vy_in = v_orb_km_s * (-sin_o * sin_u + cos_o * cos_u * cos_inc)
            vz_in = v_orb_km_s * (cos_u * sin_inc)

            vx = vx_in + EARTH_OMEGA_RAD_S * y
            vy = vy_in - EARTH_OMEGA_RAD_S * x
            vz = vz_in

            lat_deg, lon_deg, alt_out = ecef_to_geodetic(x, y, z)
            states.append(
                SatelliteState(
                    sat_id=f"WALKER-{idx:04d}",
                    name=f"{name_prefix}-P{p+1:02d}-S{s+1:02d}",
                    lat_deg=float(lat_deg),
                    lon_deg=float(lon_deg),
                    alt_km=float(alt_out),
                    ecef_km=(float(x), float(y), float(z)),
                    vel_ecef_km_s=(float(vx), float(vy), float(vz)),
                )
            )
    return states


def propagate_tle_triples(
    triples: Iterable[tuple[str, str, str]],
    timestamp_utc: datetime | None = None,
) -> list[SatelliteState]:
    """Propagate TLE triples using Skyfield/SGP4 into ITRS (ECEF) states."""
    if timestamp_utc is None:
        dt = datetime.now(timezone.utc)
    else:
        dt = timestamp_utc.astimezone(timezone.utc)

    t = _TS.utc(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond / 1e6)

    states: list[SatelliteState] = []
    for idx, (name, l1, l2) in enumerate(triples, start=1):
        try:
            sat = EarthSatellite(l1, l2, name, _TS)
            pos, vel = sat.at(t).frame_xyz_and_velocity(itrs)
            x, y, z = pos.km
            vx, vy, vz = vel.km_per_s
            if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                continue
            lat_deg, lon_deg, alt_km = ecef_to_geodetic(x, y, z)
            if alt_km < 100.0:
                continue
            sat_num = l1[2:7].strip() or f"{idx:04d}"
            states.append(
                SatelliteState(
                    sat_id=f"NORAD-{sat_num}",
                    name=name.strip(),
                    lat_deg=float(lat_deg),
                    lon_deg=float(lon_deg),
                    alt_km=float(alt_km),
                    ecef_km=(float(x), float(y), float(z)),
                    vel_ecef_km_s=(float(vx), float(vy), float(vz)),
                )
            )
        except Exception:
            continue
    return states


def load_bundled_tle_triples(group: str) -> list[tuple[str, str, str]]:
    """Load offline TLE snapshot from data/sample_tles.json for the given group."""
    if not DATA_PATH.exists():
        return []
    with open(DATA_PATH, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    raw = payload.get(group, [])
    return [(str(t[0]), str(t[1]), str(t[2])) for t in raw if len(t) == 3]


def fetch_celestrak_tle_triples(group: str, max_sats: int = 120, timeout_s: float = 8.0) -> list[tuple[str, str, str]]:
    """Fetch live TLE triples from CelesTrak GP API."""
    url = f"https://celestrak.org/NORAD/elements/gp.php?GROUP={group}&FORMAT=tle"
    resp = requests.get(url, timeout=timeout_s)
    resp.raise_for_status()
    lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
    triples: list[tuple[str, str, str]] = []
    for i in range(0, len(lines) - 2, 3):
        if lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            triples.append((lines[i], lines[i + 1], lines[i + 2]))
            if len(triples) >= max_sats:
                break
    return triples
