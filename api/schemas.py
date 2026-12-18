"""Request models for the NTN RF Planner API (validated by pydantic)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from src.models import (
    CONSTELLATION_PRESETS,
    EnvironmentType,
    FrequencyBand,
    OrbitType,
    ScenarioConfig,
    TerminalType,
)

# Fixed reference epoch so results are reproducible; the UI shifts it with time_offset_min.
REFERENCE_EPOCH = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)

SourceMode = Literal["Walker Parametric", "Bundled TLE", "Live CelesTrak"]
ChannelCondition = Literal["Expected (LoS/NLoS Blend)", "Force LoS", "Force NLoS"]


class ScenarioIn(BaseModel):
    """Everything the planner needs to describe one scenario."""

    preset: str = Field("LEO - Starlink Shell (550 km)", description="Constellation preset name")
    source_mode: SourceMode = "Walker Parametric"
    altitude_km: float = Field(550.0, ge=200.0, le=40000.0)
    inclination_deg: float = Field(53.2, ge=0.0, le=180.0)
    num_planes: int = Field(24, ge=1, le=72)
    sats_per_plane: int = Field(22, ge=1, le=72)
    min_elevation_deg: float = Field(25.0, ge=0.0, le=60.0)
    time_offset_min: int = Field(0, ge=-720, le=720)

    band: FrequencyBand = FrequencyBand.KA_BAND
    freq_ghz: float = Field(20.0, ge=1.0, le=50.0)
    bandwidth_mhz: float = Field(30.0, ge=0.1, le=500.0)
    eirp_dbw: float = Field(34.0, ge=-10.0, le=90.0)
    beamwidth_deg: float = Field(45.0, ge=0.5, le=120.0)
    reuse_factor: int = Field(4, ge=1, le=64)
    steered_beam: bool = True

    terminal_type: TerminalType = TerminalType.VSAT
    terminal_g_over_t_db_k: float = Field(15.9, ge=-50.0, le=40.0)
    environment: EnvironmentType = EnvironmentType.SUBURBAN
    required_snr_db: float = Field(3.0, ge=-15.0, le=30.0)
    rain_unavailability_pct: float = Field(1.0, ge=0.01, le=20.0)
    channel_condition: ChannelCondition = "Expected (LoS/NLoS Blend)"

    target_lat: float = Field(12.9716, ge=-85.0, le=85.0)
    target_lon: float = Field(77.5946, ge=-180.0, le=180.0)
    lat_min: float = Field(6.0, ge=-85.0, le=85.0)
    lat_max: float = Field(36.0, ge=-85.0, le=85.0)
    lon_min: float = Field(68.0, ge=-180.0, le=180.0)
    lon_max: float = Field(97.0, ge=-180.0, le=180.0)

    @model_validator(mode="after")
    def _order_roi(self) -> "ScenarioIn":
        lo, hi = sorted((self.lat_min, self.lat_max))
        self.lat_min, self.lat_max = lo, max(hi, lo + 1.0)
        lo, hi = sorted((self.lon_min, self.lon_max))
        self.lon_min, self.lon_max = lo, max(hi, lo + 1.0)
        return self

    @property
    def timestamp_utc(self) -> datetime:
        return REFERENCE_EPOCH + timedelta(minutes=self.time_offset_min)

    def to_config(self) -> ScenarioConfig:
        preset = CONSTELLATION_PRESETS.get(self.preset)
        orbit_type = preset.orbit_type if preset else OrbitType.LEO
        group = preset.celestrak_group if preset else "starlink"
        return ScenarioConfig(
            orbit_type=orbit_type,
            altitude_km=self.altitude_km,
            inclination_deg=self.inclination_deg,
            num_planes=self.num_planes,
            sats_per_plane=self.sats_per_plane,
            source_mode=self.source_mode,
            celestrak_group=group,
            timestamp_utc=self.timestamp_utc,
            band=self.band,
            freq_ghz=self.freq_ghz,
            bandwidth_mhz=self.bandwidth_mhz,
            eirp_dbw=self.eirp_dbw,
            beamwidth_deg=self.beamwidth_deg,
            reuse_factor=self.reuse_factor,
            terminal_type=self.terminal_type,
            terminal_g_over_t_db_k=self.terminal_g_over_t_db_k,
            environment=self.environment,
            min_elevation_deg=self.min_elevation_deg,
            required_snr_db=self.required_snr_db,
            rain_unavailability_pct=self.rain_unavailability_pct,
            channel_condition=self.channel_condition,
            target_lat=self.target_lat,
            target_lon=self.target_lon,
            lat_min=self.lat_min,
            lat_max=self.lat_max,
            lon_min=self.lon_min,
            lon_max=self.lon_max,
        )


class SnapshotIn(BaseModel):
    scenario: ScenarioIn = ScenarioIn()
    grid_n: int = Field(16, ge=6, le=30)


class TimelineIn(BaseModel):
    scenario: ScenarioIn = ScenarioIn()
    duration_min: int = Field(120, ge=10, le=720)
    step_s: int = Field(60, ge=10, le=600)


class BPPIn(BaseModel):
    """Paper [9] analysis request.

    mode="benchmark" uses the paper-style normalised parameters (P = 10 W, noise -98 dBm).
    mode="scenario" converts the planner's RF settings into BPP parameters.
    """

    scenario: ScenarioIn = ScenarioIn()
    mode: Literal["benchmark", "scenario"] = "benchmark"
    num_satellites: int = Field(720, ge=2, le=10000)
    altitude_km: float = Field(1200.0, ge=200.0, le=36000.0)
    num_channels: int = Field(20, ge=1, le=200)
    walker_planes: int = Field(24, ge=1, le=72)
    alpha: float = Field(2.0, ge=2.0, le=4.0)
    fading: Literal["Rayleigh", "Non-fading"] = "Rayleigh"
    mc_trials: int = Field(6000, ge=500, le=30000)
    fit_neff: bool = True
