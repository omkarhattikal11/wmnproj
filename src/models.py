"""Shared domain models and presets for the NTN RF Planner."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Literal


class OrbitType(str, Enum):
    LEO = "LEO"
    MEO = "MEO"
    GEO = "GEO"


class FrequencyBand(str, Enum):
    S_BAND = "S-band"
    KA_BAND = "Ka-band"


class EnvironmentType(str, Enum):
    DENSE_URBAN = "Dense Urban"
    URBAN = "Urban"
    SUBURBAN = "Suburban"
    RURAL = "Rural"


class TerminalType(str, Enum):
    HANDHELD = "Handheld"
    VSAT = "VSAT"


class PayloadType(str, Enum):
    TRANSPARENT = "Transparent (Bent-Pipe)"
    REGENERATIVE = "Regenerative (On-Board gNB)"


@dataclass(frozen=True)
class TerminalProfile:
    """Ground terminal RF characteristics (3GPP TR 38.811 / TR 38.821)."""

    terminal_type: TerminalType
    antenna_gain_dbi: float
    noise_figure_db: float
    antenna_temp_k: float
    g_over_t_db_k: float
    implementation_loss_db: float = 1.5
    polarization_loss_db: float = 0.5


TERMINAL_PRESETS: dict[TerminalType, TerminalProfile] = {
    # Handheld (3GPP TR 38.821 Class 3 / S-band UE baseline): omnidirectional 0 dBi, ~7 dB NF, G/T ~ -31.6 dB/K
    TerminalType.HANDHELD: TerminalProfile(
        terminal_type=TerminalType.HANDHELD,
        antenna_gain_dbi=0.0,
        noise_figure_db=7.0,
        antenna_temp_k=290.0,
        g_over_t_db_k=-31.6,
        implementation_loss_db=1.5,
        polarization_loss_db=0.5,
    ),
    # VSAT (3GPP TR 38.811 / TR 38.821 directional aperture): ~39.7 dBi @ Ka, G/T ~ 15.9 dB/K
    TerminalType.VSAT: TerminalProfile(
        terminal_type=TerminalType.VSAT,
        antenna_gain_dbi=39.7,
        noise_figure_db=2.0,
        antenna_temp_k=150.0,
        g_over_t_db_k=15.9,
        implementation_loss_db=1.0,
        polarization_loss_db=0.2,
    ),
}


@dataclass(frozen=True)
class ConstellationPreset:
    """Default constellation configuration for LEO, MEO, and GEO regimes."""

    name: str
    orbit_type: OrbitType
    altitude_km: float
    inclination_deg: float
    num_planes: int
    sats_per_plane: int
    eirp_dbw: float
    beamwidth_deg: float
    min_elevation_deg: float
    default_band: FrequencyBand
    default_freq_ghz: float
    default_bandwidth_mhz: float
    celestrak_group: str

    @property
    def total_satellites(self) -> int:
        return self.num_planes * self.sats_per_plane


CONSTELLATION_PRESETS: dict[str, ConstellationPreset] = {
    "LEO - Starlink Shell (550 km)": ConstellationPreset(
        name="LEO - Starlink Shell (550 km)",
        orbit_type=OrbitType.LEO,
        altitude_km=550.0,
        inclination_deg=53.2,
        num_planes=24,
        sats_per_plane=22,
        eirp_dbw=34.0,
        beamwidth_deg=45.0,
        min_elevation_deg=25.0,
        default_band=FrequencyBand.KA_BAND,
        default_freq_ghz=20.0,
        default_bandwidth_mhz=30.0,
        celestrak_group="starlink",
    ),
    "LEO - OneWeb-like (1200 km)": ConstellationPreset(
        name="LEO - OneWeb-like (1200 km)",
        orbit_type=OrbitType.LEO,
        altitude_km=1200.0,
        inclination_deg=87.9,
        num_planes=18,
        sats_per_plane=36,
        eirp_dbw=34.0,
        beamwidth_deg=35.0,
        min_elevation_deg=15.0,
        default_band=FrequencyBand.S_BAND,
        default_freq_ghz=2.0,
        default_bandwidth_mhz=20.0,
        celestrak_group="oneweb",
    ),
    "MEO - O3b-like (8062 km)": ConstellationPreset(
        name="MEO - O3b-like (8062 km)",
        orbit_type=OrbitType.MEO,
        altitude_km=8062.0,
        inclination_deg=0.0,
        num_planes=1,
        sats_per_plane=20,
        eirp_dbw=48.0,
        beamwidth_deg=20.0,
        min_elevation_deg=10.0,
        default_band=FrequencyBand.KA_BAND,
        default_freq_ghz=20.0,
        default_bandwidth_mhz=50.0,
        celestrak_group="other-comm",
    ),
    "GEO - 3GPP Baseline (35786 km)": ConstellationPreset(
        name="GEO - 3GPP Baseline (35786 km)",
        orbit_type=OrbitType.GEO,
        altitude_km=35786.0,
        inclination_deg=0.1,
        num_planes=1,
        sats_per_plane=3,
        eirp_dbw=58.0,
        beamwidth_deg=4.4,
        min_elevation_deg=10.0,
        default_band=FrequencyBand.S_BAND,
        default_freq_ghz=2.0,
        default_bandwidth_mhz=30.0,
        celestrak_group="geo",
    ),
}


@dataclass(frozen=True)
class ROIPreset:
    """Region of Interest bounding box and target ground terminal coordinates."""

    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    target_lat: float
    target_lon: float


ROI_PRESETS: dict[str, ROIPreset] = {
    "India (Bengaluru Target)": ROIPreset(
        name="India (Bengaluru Target)",
        lat_min=6.0,
        lat_max=36.0,
        lon_min=68.0,
        lon_max=97.0,
        target_lat=12.9716,
        target_lon=77.5946,
    ),
    "Europe (Munich Target)": ROIPreset(
        name="Europe (Munich Target)",
        lat_min=36.0,
        lat_max=60.0,
        lon_min=-10.0,
        lon_max=28.0,
        target_lat=48.1351,
        target_lon=11.5820,
    ),
    "North America (Austin Target)": ROIPreset(
        name="North America (Austin Target)",
        lat_min=24.0,
        lat_max=50.0,
        lon_min=-125.0,
        lon_max=-68.0,
        target_lat=30.2672,
        target_lon=-97.7431,
    ),
}


@dataclass
class SatelliteState:
    """Instantaneous satellite state in geodetic and ECEF coordinates."""

    sat_id: str
    name: str
    lat_deg: float
    lon_deg: float
    alt_km: float
    ecef_km: tuple[float, float, float]
    vel_ecef_km_s: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class SatelliteVisibility:
    """Geometry and RF metrics for a satellite relative to a ground terminal."""

    sat_id: str
    name: str
    sub_lat_deg: float
    sub_lon_deg: float
    alt_km: float
    elevation_deg: float
    azimuth_deg: float
    slant_range_km: float
    off_nadir_deg: float
    one_way_delay_ms: float
    doppler_shift_khz: float
    is_visible: bool


@dataclass
class ScenarioConfig:
    """Complete planner scenario configuration."""

    orbit_type: OrbitType = OrbitType.LEO
    altitude_km: float = 550.0
    inclination_deg: float = 53.2
    num_planes: int = 24
    sats_per_plane: int = 22
    source_mode: Literal["Walker Parametric", "Bundled TLE", "Live CelesTrak"] = "Walker Parametric"
    celestrak_group: str = "starlink"
    timestamp_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # RF & Payload
    band: FrequencyBand = FrequencyBand.KA_BAND
    freq_ghz: float = 20.0
    bandwidth_mhz: float = 30.0
    eirp_dbw: float = 34.0
    beamwidth_deg: float = 45.0
    reuse_factor: int = 4

    # Terminal & Channel (Paper [5])
    terminal_type: TerminalType = TerminalType.VSAT
    terminal_g_over_t_db_k: float = 15.9
    environment: EnvironmentType = EnvironmentType.SUBURBAN
    min_elevation_deg: float = 25.0
    required_snr_db: float = 3.0
    rain_unavailability_pct: float = 1.0
    channel_condition: Literal["Expected (LoS/NLoS Blend)", "Force LoS", "Force NLoS"] = (
        "Expected (LoS/NLoS Blend)"
    )

    # Payload, Multi-Connectivity & IMT-2020 (Papers [1], [4], [13], [15])
    payload_type: PayloadType = PayloadType.TRANSPARENT
    gateway_elevation_deg: float = 35.0
    num_rx_antennas: int = 2
    enable_terrestrial_layer: bool = False
    user_traffic_density_per_km2: float = 0.05

    # Paper [9] Stochastic Geometry
    path_loss_exponent: float = 2.0
    nakagami_m: float = 1.0
    tx_power_w: float = 10.0

    # Ground Target & ROI
    target_lat: float = 12.9716
    target_lon: float = 77.5946
    lat_min: float = 6.0
    lat_max: float = 36.0
    lon_min: float = 68.0
    lon_max: float = 97.0
