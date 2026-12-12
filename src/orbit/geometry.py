"""Spherical-Earth and satellite-to-ground RF geometry calculations.

Implements geometry relations consistent with 3GPP TR 38.811 Eq. (6.6-3) and
Okati et al. (IEEE TCOM 2020) spherical shell modeling (R_E = 6371 km).
"""

from __future__ import annotations

import math
import numpy as np

EARTH_RADIUS_KM = 6371.0
SPEED_OF_LIGHT_M_S = 299_792_458.0
EARTH_MU_KM3_S2 = 398_600.4418
EARTH_OMEGA_RAD_S = 7.2921150e-5


def geodetic_to_ecef(
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
    alt_km: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert spherical geodetic coordinates (deg, km) to ECEF (km)."""
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    r = EARTH_RADIUS_KM + np.asarray(alt_km, dtype=float)
    cos_lat = np.cos(lat)
    x = r * cos_lat * np.cos(lon)
    y = r * cos_lat * np.sin(lon)
    z = r * np.sin(lat)
    return x, y, z


def ecef_to_geodetic(
    x_km: np.ndarray | float,
    y_km: np.ndarray | float,
    z_km: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert spherical ECEF coordinates (km) to (lat_deg, lon_deg, alt_km)."""
    x = np.asarray(x_km, dtype=float)
    y = np.asarray(y_km, dtype=float)
    z = np.asarray(z_km, dtype=float)
    r = np.sqrt(x * x + y * y + z * z)
    lat_deg = np.degrees(np.arcsin(np.clip(z / np.maximum(r, 1e-12), -1.0, 1.0)))
    lon_deg = np.degrees(np.arctan2(y, x))
    alt_km = r - EARTH_RADIUS_KM
    return lat_deg, lon_deg, alt_km


def slant_range_from_elevation(
    elevation_deg: np.ndarray | float,
    altitude_km: np.ndarray | float,
) -> np.ndarray:
    """Compute 3D slant range [km] from elevation angle [deg] and altitude [km].

    Uses the numerically stable cancellation-free form of 3GPP TR 38.811 Eq. (6.6-3).
    """
    el_rad = np.radians(np.clip(elevation_deg, 0.0, 90.0))
    sin_el = np.sin(el_rad)
    h = np.asarray(altitude_km, dtype=float)
    h_term = h * h + 2.0 * h * EARTH_RADIUS_KM
    denom = np.sqrt(EARTH_RADIUS_KM * EARTH_RADIUS_KM * sin_el * sin_el + h_term) + EARTH_RADIUS_KM * sin_el
    return h_term / denom


def elevation_from_slant_range(
    slant_range_km: np.ndarray | float,
    altitude_km: np.ndarray | float,
) -> np.ndarray:
    """Compute elevation angle [deg] from slant range [km] and altitude [km]."""
    d = np.asarray(slant_range_km, dtype=float)
    h = np.asarray(altitude_km, dtype=float)
    rs = EARTH_RADIUS_KM + h
    # Law of cosines at Earth center / ground station: rs^2 = RE^2 + d^2 + 2*RE*d*sin(el)
    sin_el = (rs * rs - EARTH_RADIUS_KM * EARTH_RADIUS_KM - d * d) / (2.0 * EARTH_RADIUS_KM * np.maximum(d, 1e-9))
    return np.degrees(np.arcsin(np.clip(sin_el, -1.0, 1.0)))


def earth_central_angle_footprint(altitude_km: float, min_elevation_deg: float) -> float:
    """Return Earth central half-angle [rad] of the visibility cap for a given min elevation."""
    el_rad = math.radians(max(0.0, min(90.0, min_elevation_deg)))
    ratio = EARTH_RADIUS_KM / (EARTH_RADIUS_KM + altitude_km)
    return math.acos(max(-1.0, min(1.0, ratio * math.cos(el_rad)))) - el_rad


def off_nadir_angle(elevation_deg: np.ndarray | float, altitude_km: np.ndarray | float) -> np.ndarray:
    """Return off-nadir angle [deg] at the satellite toward the ground terminal."""
    el_rad = np.radians(np.clip(elevation_deg, 0.0, 90.0))
    ratio = EARTH_RADIUS_KM / (EARTH_RADIUS_KM + np.asarray(altitude_km, dtype=float))
    sin_psi = np.clip(ratio * np.cos(el_rad), -1.0, 1.0)
    return np.degrees(np.arcsin(sin_psi))


def compute_link_geometry_matrix(
    ground_lats_deg: np.ndarray,
    ground_lons_deg: np.ndarray,
    sat_ecef_km: np.ndarray,
    sat_vel_ecef_km_s: np.ndarray,
    freq_hz: float,
) -> dict[str, np.ndarray]:
    """Compute vectorized link geometry between M ground points and N satellites.

    Parameters
    ----------
    ground_lats_deg, ground_lons_deg : shape (M,)
    sat_ecef_km, sat_vel_ecef_km_s : shape (N, 3)
    freq_hz : carrier frequency in Hz

    Returns
    -------
    dict with arrays of shape (M, N):
      elevation_deg, azimuth_deg, slant_range_km, off_nadir_deg,
      one_way_delay_ms, doppler_shift_khz
    """
    lat = np.radians(np.asarray(ground_lats_deg, dtype=float))
    lon = np.radians(np.asarray(ground_lons_deg, dtype=float))
    gx, gy, gz = geodetic_to_ecef(ground_lats_deg, ground_lons_deg, 0.0)
    g_pos = np.stack([gx, gy, gz], axis=1)  # (M, 3)

    # Line-of-sight vector from ground (M, 1, 3) to satellite (1, N, 3)
    los = sat_ecef_km[None, :, :] - g_pos[:, None, :]  # (M, N, 3)
    slant_range_km = np.linalg.norm(los, axis=2)  # (M, N)
    los_unit = los / np.maximum(slant_range_km[:, :, None], 1e-12)

    # Local East, North, Up unit vectors at each ground point (M, 3)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)

    east = np.stack([-sin_lon, cos_lon, np.zeros_like(lat)], axis=1)
    north = np.stack([-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat], axis=1)
    up = np.stack([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat], axis=1)

    e_comp = np.einsum("mni,mi->mn", los_unit, east)
    n_comp = np.einsum("mni,mi->mn", los_unit, north)
    u_comp = np.einsum("mni,mi->mn", los_unit, up)

    elevation_deg = np.degrees(np.arcsin(np.clip(u_comp, -1.0, 1.0)))
    azimuth_deg = np.mod(np.degrees(np.arctan2(e_comp, n_comp)), 360.0)

    # Satellite radial unit vector from Earth center (outward)
    sat_norm = np.linalg.norm(sat_ecef_km, axis=1, keepdims=True)
    nadir_unit = -sat_ecef_km / np.maximum(sat_norm, 1e-12)  # points toward Earth center
    # Angle between nadir_unit and -los_unit (sat -> ground)
    cos_psi = np.einsum("ni,mni->mn", nadir_unit, -los_unit)
    off_nadir_deg = np.degrees(np.arccos(np.clip(cos_psi, -1.0, 1.0)))

    # One-way delay [ms]
    one_way_delay_ms = (slant_range_km * 1000.0 / SPEED_OF_LIGHT_M_S) * 1000.0

    # Relative radial velocity (positive = receding => negative Doppler)
    # In ECEF, ground station velocity is 0 since ECEF rotates with Earth;
    # sat_vel_ecef_km_s is already Earth-fixed velocity.
    radial_vel_km_s = np.einsum("mni,ni->mn", los_unit, sat_vel_ecef_km_s)
    doppler_shift_khz = -(radial_vel_km_s * 1000.0 / SPEED_OF_LIGHT_M_S) * (freq_hz / 1000.0)

    return {
        "elevation_deg": elevation_deg,
        "azimuth_deg": azimuth_deg,
        "slant_range_km": slant_range_km,
        "off_nadir_deg": off_nadir_deg,
        "one_way_delay_ms": one_way_delay_ms,
        "doppler_shift_khz": doppler_shift_khz,
    }


def compute_footprint_segments(
    sub_lat_deg: float,
    sub_lon_deg: float,
    alt_km: float,
    min_elevation_deg: float,
    num_points: int = 73,
) -> list[list[tuple[float, float]]]:
    """Return spherical geodesic footprint ring segments [(lat, lon), ...] split across +-180 lon."""
    beta = earth_central_angle_footprint(alt_km, min_elevation_deg)
    if beta <= 0:
        return []

    lat1 = math.radians(sub_lat_deg)
    lon1 = math.radians(sub_lon_deg)
    sin_lat1, cos_lat1 = math.sin(lat1), math.cos(lat1)
    sin_beta, cos_beta = math.sin(beta), math.cos(beta)

    bearings = np.linspace(0.0, 2.0 * math.pi, num_points)
    pts: list[tuple[float, float]] = []
    for brg in bearings:
        lat2 = math.asin(
            max(-1.0, min(1.0, sin_lat1 * cos_beta + cos_lat1 * sin_beta * math.cos(brg)))
        )
        lon2 = lon1 + math.atan2(
            math.sin(brg) * sin_beta * cos_lat1,
            cos_beta - sin_lat1 * math.sin(lat2),
        )
        lon2_deg = ((math.degrees(lon2) + 180.0) % 360.0) - 180.0
        pts.append((math.degrees(lat2), lon2_deg))

    # Split at antimeridian jumps > 180 deg so Leaflet/Folium never draws horizontal stripes
    segments: list[list[tuple[float, float]]] = [[]]
    for idx, pt in enumerate(pts):
        if idx > 0 and abs(pt[1] - pts[idx - 1][1]) > 180.0:
            segments.append([pt])
        else:
            segments[-1].append(pt)
    return [seg for seg in segments if len(seg) >= 2]
