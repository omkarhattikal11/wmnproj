"""ITU-Rpy atmospheric propagation losses (gas, cloud, rain, scintillation)."""

from __future__ import annotations

import numpy as np
import itur


def compute_atmospheric_losses_point(
    lat_deg: float,
    lon_deg: float,
    freq_ghz: float,
    elevation_deg: float,
    unavailability_pct: float = 1.0,
    antenna_diameter_m: float = 0.6,
) -> dict[str, float]:
    """Compute ITU-R P.676/P.840/P.618 slant-path atmospheric attenuations [dB] for one link."""
    f_c = float(np.clip(freq_ghz, 1.0, 55.0))
    el_c = float(np.clip(elevation_deg, 5.0, 89.99))
    p_c = float(np.clip(unavailability_pct, 0.01, 50.0))

    with np.errstate(over="ignore"):
        ag, ac, ar, a_scint, a_total = itur.atmospheric_attenuation_slant_path(
            lat=lat_deg,
            lon=lon_deg,
            f=f_c,
            el=el_c,
            p=p_c,
            D=max(0.05, antenna_diameter_m),
            return_contributions=True,
        )
    return {
        "gas_db": float(ag.value),
        "cloud_db": float(ac.value),
        "rain_db": float(ar.value),
        "itur_scint_db": float(a_scint.value),
        "itur_total_db": float(a_total.value),
    }


def compute_atmospheric_losses_grid(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    freq_ghz: float,
    elevation_deg: np.ndarray,
    unavailability_pct: float = 1.0,
    antenna_diameter_m: float = 0.6,
) -> dict[str, np.ndarray]:
    """Vectorized ITU-R slant-path attenuation across a coordinate/elevation grid."""
    f_c = float(np.clip(freq_ghz, 1.0, 55.0))
    el_c = np.clip(np.asarray(elevation_deg, dtype=float), 5.0, 89.99)
    p_c = float(np.clip(unavailability_pct, 0.01, 50.0))

    with np.errstate(over="ignore"):
        ag, ac, ar, a_scint, a_total = itur.atmospheric_attenuation_slant_path(
            lat=np.asarray(lat_deg, dtype=float),
            lon=np.asarray(lon_deg, dtype=float),
            f=f_c,
            el=el_c,
            p=p_c,
            D=max(0.05, antenna_diameter_m),
            return_contributions=True,
        )
    return {
        "gas_db": np.asarray(ag.value, dtype=float),
        "cloud_db": np.asarray(ac.value, dtype=float),
        "rain_db": np.asarray(ar.value, dtype=float),
        "itur_scint_db": np.asarray(a_scint.value, dtype=float),
        "itur_total_db": np.asarray(a_total.value, dtype=float),
    }
