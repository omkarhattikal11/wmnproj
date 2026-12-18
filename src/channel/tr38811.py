"""Paper [5] 3GPP TR 38.811 NTN large-scale channel & path-loss model.

Implements the exact elevation-dependent tables from 3GPP TR 38.811 V15.4.0:
- Table 6.6.1-1: Line-of-Sight (LoS) probability vs. elevation angle
- Tables 6.6.2-1 to 6.6.2-3: Shadow fading std (sigma_SF) & Clutter Loss (CL)
- Eq. (6.6-2): Free-Space Path Loss (FSPL)
- Clause 6.6.6 / Table 6.6.6.2.1-1: Ionospheric & tropospheric scintillation
"""

from __future__ import annotations

import math
import numpy as np

from src.models import EnvironmentType, FrequencyBand

REFERENCE_ANGLES_DEG = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90], dtype=float)

# Table 6.6.1-1: LoS probability [0..1] for elevation angles 10..90 deg
LOS_PROB_TABLE: dict[EnvironmentType, np.ndarray] = {
    EnvironmentType.DENSE_URBAN: np.array([0.282, 0.331, 0.398, 0.468, 0.537, 0.612, 0.726, 0.805, 0.919]),
    EnvironmentType.URBAN: np.array([0.246, 0.386, 0.493, 0.613, 0.726, 0.805, 0.919, 0.968, 0.992]),
    EnvironmentType.SUBURBAN: np.array([0.782, 0.869, 0.919, 0.929, 0.935, 0.940, 0.949, 0.952, 0.998]),
    EnvironmentType.RURAL: np.array([0.782, 0.869, 0.919, 0.929, 0.935, 0.940, 0.949, 0.952, 0.998]),
}

# Tables 6.6.2-1, 6.6.2-2, 6.6.2-3: Shadow fading std (dB) and NLOS clutter loss (dB)
_SUBURBAN_RURAL_TABLE = {
    FrequencyBand.S_BAND: {
        "los_sigma_sf": np.array([1.79, 1.14, 1.14, 0.92, 1.42, 1.56, 0.85, 0.72, 0.72]),
        "nlos_sigma_sf": np.array([8.93, 9.08, 8.78, 10.25, 10.56, 10.74, 10.17, 11.52, 11.52]),
        "nlos_cl": np.array([19.52, 18.17, 18.42, 18.28, 18.63, 17.68, 16.50, 16.30, 16.30]),
    },
    FrequencyBand.KA_BAND: {
        "los_sigma_sf": np.array([1.9, 1.6, 1.9, 2.3, 2.7, 3.1, 3.0, 3.6, 0.4]),
        "nlos_sigma_sf": np.array([10.7, 10.0, 11.2, 11.6, 11.8, 10.8, 10.8, 10.8, 10.8]),
        "nlos_cl": np.array([29.5, 24.6, 21.9, 20.0, 18.7, 17.8, 17.2, 16.9, 16.8]),
    },
}

SF_CL_TABLES: dict[EnvironmentType, dict[FrequencyBand, dict[str, np.ndarray]]] = {
    EnvironmentType.DENSE_URBAN: {
        FrequencyBand.S_BAND: {
            "los_sigma_sf": np.array([3.5, 3.4, 2.9, 3.0, 3.1, 2.7, 2.5, 2.3, 1.2]),
            "nlos_sigma_sf": np.array([15.5, 13.9, 12.4, 11.7, 10.6, 10.5, 10.1, 9.2, 9.2]),
            "nlos_cl": np.array([34.3, 30.9, 29.0, 27.7, 26.8, 26.2, 25.8, 25.5, 25.5]),
        },
        FrequencyBand.KA_BAND: {
            "los_sigma_sf": np.array([2.9, 2.4, 2.7, 2.4, 2.4, 2.7, 2.6, 2.8, 0.6]),
            "nlos_sigma_sf": np.array([17.1, 17.1, 15.6, 14.6, 14.2, 12.6, 12.1, 12.3, 12.3]),
            "nlos_cl": np.array([44.3, 39.9, 37.5, 35.8, 34.6, 33.8, 33.3, 33.0, 32.9]),
        },
    },
    EnvironmentType.URBAN: {
        FrequencyBand.S_BAND: {
            "los_sigma_sf": np.full(9, 4.0),
            "nlos_sigma_sf": np.full(9, 6.0),
            "nlos_cl": np.array([34.3, 30.9, 29.0, 27.7, 26.8, 26.2, 25.8, 25.5, 25.5]),
        },
        FrequencyBand.KA_BAND: {
            "los_sigma_sf": np.full(9, 4.0),
            "nlos_sigma_sf": np.full(9, 6.0),
            "nlos_cl": np.array([44.3, 39.9, 37.5, 35.8, 34.6, 33.8, 33.3, 33.0, 32.9]),
        },
    },
    EnvironmentType.SUBURBAN: _SUBURBAN_RURAL_TABLE,
    EnvironmentType.RURAL: _SUBURBAN_RURAL_TABLE,
}

# Table 6.6.6.2.1-1: Tropospheric scintillation attenuation [dB] at 99% probability (>= 6 GHz)
TROPO_SCINTILLATION_DB = np.array([1.08, 0.48, 0.30, 0.22, 0.17, 0.13, 0.12, 0.12, 0.12])


def infer_band(freq_ghz: float) -> FrequencyBand:
    """Map carrier frequency [GHz] to S-band or Ka-band parameter tables."""
    return FrequencyBand.S_BAND if freq_ghz < 6.0 else FrequencyBand.KA_BAND


def _table_indices(elevation_deg: np.ndarray | float) -> np.ndarray:
    """Nearest reference elevation index in [0..8] for 10..90 deg (midpoints round up)."""
    el = np.clip(np.asarray(elevation_deg, dtype=float), 10.0, 90.0)
    # Using floor(el / 10 + 0.5) rounds 15->20, 25->30, matching 3GPP TR 38.811 convention
    idx = np.floor(el / 10.0 + 0.5).astype(int) - 1
    return np.clip(idx, 0, 8)


def free_space_path_loss_db(distance_km: np.ndarray | float, freq_ghz: float) -> np.ndarray:
    """Compute Free Space Path Loss [dB] per TR 38.811 Eq. (6.6-2)."""
    d_m = np.maximum(np.asarray(distance_km, dtype=float), 1e-6) * 1000.0
    return 32.45 + 20.0 * math.log10(max(freq_ghz, 1e-3)) + 20.0 * np.log10(d_m)


def los_probability(
    elevation_deg: np.ndarray | float,
    environment: EnvironmentType,
    interpolate: bool = False,
) -> np.ndarray:
    """Return LoS probability [0..1] from TR 38.811 Table 6.6.1-1."""
    table = LOS_PROB_TABLE[environment]
    el = np.asarray(elevation_deg, dtype=float)
    if interpolate:
        return np.interp(np.clip(el, 10.0, 90.0), REFERENCE_ANGLES_DEG, table)
    return table[_table_indices(el)]


def clutter_and_shadow_params(
    elevation_deg: np.ndarray | float,
    environment: EnvironmentType,
    freq_ghz: float,
    interpolate: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (los_sigma_sf_db, nlos_sigma_sf_db, nlos_clutter_loss_db) from Tables 6.6.2-1..3."""
    band = infer_band(freq_ghz)
    t = SF_CL_TABLES[environment][band]
    el = np.asarray(elevation_deg, dtype=float)
    if interpolate:
        el_c = np.clip(el, 10.0, 90.0)
        return (
            np.interp(el_c, REFERENCE_ANGLES_DEG, t["los_sigma_sf"]),
            np.interp(el_c, REFERENCE_ANGLES_DEG, t["nlos_sigma_sf"]),
            np.interp(el_c, REFERENCE_ANGLES_DEG, t["nlos_cl"]),
        )
    idx = _table_indices(el)
    return t["los_sigma_sf"][idx], t["nlos_sigma_sf"][idx], t["nlos_cl"][idx]


def scintillation_loss_db(
    elevation_deg: np.ndarray | float,
    freq_ghz: float,
    terminal_lat_deg: np.ndarray | float = 47.0,
) -> np.ndarray:
    """Return TR 38.811 Clause 6.6.6 scintillation loss [dB].

    Above 6 GHz: tropospheric scintillation from Table 6.6.6.2.1-1.
    Below 6 GHz: ionospheric scintillation within +-20 deg magnetic latitude, else 0 dB.
    """
    el = np.asarray(elevation_deg, dtype=float)
    if freq_ghz >= 6.0:
        return TROPO_SCINTILLATION_DB[_table_indices(el)]
    lat = np.asarray(terminal_lat_deg, dtype=float)
    p_fluc = 1.1 * ((freq_ghz / 4.0) ** (-1.5))
    a_is = p_fluc / math.sqrt(2.0)
    return np.where(np.abs(lat) <= 20.0, a_is, 0.0)
