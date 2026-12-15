"""NTN RF Planner - Satellite Coverage Studio (100% Full Review 1 Implementation).

Covers Literature Survey Papers [1]-[15] & Tools Table:
- Orbit & Geometry: Skyfield/SGP4 TLEs + Walker-Delta + Dynamic Pass Timelines [1, 8, 14]
- Paper [5] Channel & Link Budget: 3GPP TR 38.811 + ITU-Rpy (gas, cloud, rain, scint)
- Papers [3, 4] Multi-Beam Co-Channel SINR & Hybrid NTN+TN Multi-Connectivity
- Papers [9, 10, 11, 12] Stochastic Geometry: BPP, Orbit-Aware Cox (LEO/MEO), & Shadowing
- Papers [13, 15] IMT-2020 Satellite RIT Scorecard & (Altitude, Beamwidth) Optimizer
- MATLAB Satellite Communications Toolbox & Ansys STK Validation Exports
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import branca.colormap as cm
import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from src.channel.link_budget import compute_link_budget_vectorized
from src.coverage.grid import evaluate_roi_grid, evaluate_target_terminal
from src.coverage.multibeam import evaluate_multibeam_and_connectivity
from src.evaluation.imt2020_and_optimizer import (
    evaluate_imt2020_kpis,
    optimize_altitude_and_beamwidth,
)
from src.models import (
    CONSTELLATION_PRESETS,
    EnvironmentType,
    FrequencyBand,
    PayloadType,
    ROI_PRESETS,
    ScenarioConfig,
    TERMINAL_PRESETS,
    TerminalType,
)
from src.orbit.geometry import compute_footprint_segments, slant_range_from_elevation
from src.orbit.propagator import (
    fetch_celestrak_tle_triples,
    generate_walker_states,
    load_bundled_tle_triples,
    propagate_tle_triples,
)
from src.orbit.timeseries import simulate_pass_timeseries
from src.stochastic_geo.bpp_model import (
    BPPParams,
    analytical_average_rate_bps_hz,
    analytical_coverage_probability,
    estimate_effective_satellites,
    params_from_scenario,
    simulate_bpp_monte_carlo,
    simulate_walker_latitude_sinr,
)
from src.stochastic_geo.cox_and_shadowing import (
    CoxParams,
    cox_analytical_coverage_probability,
    cox_no_satellite_probability,
    shadowing_adjusted_bpp_coverage,
    simulate_cox_monte_carlo,
)
from src.validation.exports import (
    generate_matlab_validation_script,
    generate_stk_and_json_report,
)

st.set_page_config(
    page_title="NTN RF Planner - Satellite Coverage Studio",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    if "initialized" in st.session_state:
        return
    default_const = CONSTELLATION_PRESETS["LEO - Starlink Shell (550 km)"]
    default_roi = ROI_PRESETS["India (Bengaluru Target)"]
    default_term = TERMINAL_PRESETS[TerminalType.VSAT]

    st.session_state.initialized = True
    st.session_state.const_preset = default_const.name
    st.session_state.altitude_km = default_const.altitude_km
    st.session_state.inclination_deg = default_const.inclination_deg
    st.session_state.num_planes = default_const.num_planes
    st.session_state.sats_per_plane = default_const.sats_per_plane
    st.session_state.eirp_dbw = default_const.eirp_dbw
    st.session_state.beamwidth_deg = default_const.beamwidth_deg
    st.session_state.min_el_deg = default_const.min_elevation_deg
    st.session_state.band = default_const.default_band.value
    st.session_state.freq_ghz = default_const.default_freq_ghz
    st.session_state.bandwidth_mhz = default_const.default_bandwidth_mhz
    st.session_state.celestrak_group = default_const.celestrak_group

    st.session_state.terminal_type = TerminalType.VSAT.value
    st.session_state.g_over_t_db_k = default_term.g_over_t_db_k

    st.session_state.roi_preset = default_roi.name
    st.session_state.lat_min = default_roi.lat_min
    st.session_state.lat_max = default_roi.lat_max
    st.session_state.lon_min = default_roi.lon_min
    st.session_state.lon_max = default_roi.lon_max
    st.session_state.target_lat = default_roi.target_lat
    st.session_state.target_lon = default_roi.target_lon


def _on_constellation_preset_change() -> None:
    preset = CONSTELLATION_PRESETS[st.session_state.const_preset]
    st.session_state.altitude_km = preset.altitude_km
    st.session_state.inclination_deg = preset.inclination_deg
    st.session_state.num_planes = preset.num_planes
    st.session_state.sats_per_plane = preset.sats_per_plane
    st.session_state.eirp_dbw = preset.eirp_dbw
    st.session_state.beamwidth_deg = preset.beamwidth_deg
    st.session_state.min_el_deg = preset.min_elevation_deg
    st.session_state.band = preset.default_band.value
    st.session_state.freq_ghz = preset.default_freq_ghz
    st.session_state.bandwidth_mhz = preset.default_bandwidth_mhz
    st.session_state.celestrak_group = preset.celestrak_group


def _on_band_change() -> None:
    if st.session_state.band == FrequencyBand.S_BAND.value:
        st.session_state.freq_ghz = 2.0
    else:
        st.session_state.freq_ghz = 20.0


def _on_terminal_change() -> None:
    t_enum = TerminalType(st.session_state.terminal_type)
    st.session_state.g_over_t_db_k = TERMINAL_PRESETS[t_enum].g_over_t_db_k


def _on_roi_change() -> None:
    name = st.session_state.roi_preset
    if name in ROI_PRESETS:
        roi = ROI_PRESETS[name]
        st.session_state.lat_min = roi.lat_min
        st.session_state.lat_max = roi.lat_max
        st.session_state.lon_min = roi.lon_min
        st.session_state.lon_max = roi.lon_max
        st.session_state.target_lat = roi.target_lat
        st.session_state.target_lon = roi.target_lon


@st.cache_data(ttl=300, show_spinner=False)
def _cached_celestrak_fetch(group: str, max_sats: int = 120) -> list[tuple[str, str, str]]:
    return fetch_celestrak_tle_triples(group, max_sats=max_sats, timeout_s=8.0)


def _render_folium_map(
    scenario: ScenarioConfig,
    sat_states: list,
    roi_grid,
    mc_res,
    metric_key: str,
    show_footprints: bool,
) -> folium.Map:
    center_lat = 0.5 * (scenario.lat_min + scenario.lat_max)
    center_lon = 0.5 * (scenario.lon_min + scenario.lon_max)
    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=4, tiles="OpenStreetMap")

    if metric_key == "SINR (dB)":
        vals = mc_res.roi_sinr_db
        vmin, vmax = -10.0, 30.0
        colors = ["#d73027", "#fc8d59", "#fee08b", "#d9ef8b", "#66bd63", "#1a9850"]
        unit = "dB"
    elif metric_key == "SNR (dB)":
        vals = roi_grid.snr_db
        vmin, vmax = -10.0, 30.0
        colors = ["#d73027", "#fc8d59", "#fee08b", "#d9ef8b", "#66bd63", "#1a9850"]
        unit = "dB"
    elif metric_key == "Link Margin (dB)":
        vals = roi_grid.link_margin_db
        vmin, vmax = -15.0, 25.0
        colors = ["#a50026", "#f46d43", "#ffffbf", "#a6d96a", "#1a9850"]
        unit = "dB"
    elif metric_key == "Coverage Prob (SF+LoS)":
        vals = roi_grid.coverage_prob_sf * 100.0
        vmin, vmax = 0.0, 100.0
        colors = ["#7f0000", "#ef6548", "#fdd49e", "#74add1", "#2b83ba"]
        unit = "%"
    elif metric_key == "Visible Satellites":
        vals = roi_grid.visible_count
        vmin, vmax = 0.0, max(5.0, float(np.nanmax(vals)))
        colors = ["#2b2d42", "#457b9d", "#48cae4", "#90be6d", "#f9c74f"]
        unit = "sats"
    else:
        vals = roi_grid.throughput_mbps
        vmin, vmax = 0.0, max(20.0, float(np.nanmax(vals)))
        colors = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"]
        unit = "Mbps"

    cmap = cm.LinearColormap(colors=colors, vmin=vmin, vmax=vmax, caption=f"{metric_key} ({unit})")
    cmap.add_to(fmap)

    dlat = (roi_grid.lats_1d[1] - roi_grid.lats_1d[0]) / 2.0 if len(roi_grid.lats_1d) > 1 else 0.5
    dlon = (roi_grid.lons_1d[1] - roi_grid.lons_1d[0]) / 2.0 if len(roi_grid.lons_1d) > 1 else 0.5

    n_lat, n_lon = vals.shape
    heatmap_fg = folium.FeatureGroup(name=f"ROI {metric_key}")
    for i in range(n_lat):
        for j in range(n_lon):
            v = float(vals[i, j])
            lat_c = float(roi_grid.lats_2d[i, j])
            lon_c = float(roi_grid.lons_2d[i, j])
            vis_n = int(roi_grid.visible_count[i, j])
            if np.isnan(v):
                fill_color = "#1f2430"
                fill_opacity = 0.25
                val_txt = "No visible sat"
            else:
                v_clamped = max(vmin, min(vmax, v))
                fill_color = cmap(v_clamped)
                fill_opacity = 0.52
                val_txt = f"{v:.2f} {unit}"

            el_v = roi_grid.best_elevation_deg[i, j]
            el_txt = f"{el_v:.1f}°" if not np.isnan(el_v) else "N/A"
            tn_flag = " | TN 5G" if mc_res.terrestrial_covered_mask_2d[i, j] else ""
            tooltip = (
                f"Lat/Lon: {lat_c:.2f}°, {lon_c:.2f}°<br>"
                f"{metric_key}: <b>{val_txt}</b><br>"
                f"Best El: {el_txt} | Visible sats: {vis_n}{tn_flag}"
            )
            folium.Rectangle(
                bounds=[[lat_c - dlat, lon_c - dlon], [lat_c + dlat, lon_c + dlon]],
                color=None,
                weight=0,
                fill=True,
                fill_color=fill_color,
                fill_opacity=fill_opacity,
                tooltip=tooltip,
            ).add_to(heatmap_fg)
    heatmap_fg.add_to(fmap)

    if mc_res.terrestrial_stations:
        tn_fg = folium.FeatureGroup(name="Terrestrial 5G gNBs (Paper [4])")
        for idx, (glat, glon) in enumerate(mc_res.terrestrial_stations, start=1):
            folium.CircleMarker(
                location=[glat, glon],
                radius=6,
                color="#14532d",
                weight=1.5,
                fill=True,
                fill_color="#22c55e",
                fill_opacity=0.9,
                tooltip=f"5G gNB-{idx:02d} ({glat:.2f}°, {glon:.2f}°)",
            ).add_to(tn_fg)
        tn_fg.add_to(fmap)

    sat_dists = [
        ((s.lat_deg - center_lat) ** 2 + (((s.lon_deg - center_lon + 180) % 360) - 180) ** 2, s)
        for s in sat_states
    ]
    sat_dists.sort(key=lambda item: item[0])
    display_limit = 32 if scenario.altitude_km < 3000 else len(sat_dists)
    nearby_sats = [s for _, s in sat_dists[:display_limit]]

    sat_fg = folium.FeatureGroup(name="Satellites & Footprints")
    for sat in nearby_sats:
        if show_footprints:
            segs = compute_footprint_segments(
                sub_lat_deg=sat.lat_deg,
                sub_lon_deg=sat.lon_deg,
                alt_km=sat.alt_km,
                min_elevation_deg=scenario.min_elevation_deg,
                num_points=61,
            )
            for seg in segs:
                folium.PolyLine(
                    locations=seg,
                    color="#0284c7",
                    weight=1.4,
                    opacity=0.65,
                    dash_array="4,4",
                ).add_to(sat_fg)

        folium.CircleMarker(
            location=[sat.lat_deg, sat.lon_deg],
            radius=4.5,
            color="#e0f2fe",
            weight=1.2,
            fill=True,
            fill_color="#0ea5e9",
            fill_opacity=0.95,
            tooltip=f"{sat.name} | Alt: {sat.alt_km:.0f} km | ({sat.lat_deg:.1f}°, {sat.lon_deg:.1f}°)",
        ).add_to(sat_fg)
    sat_fg.add_to(fmap)

    folium.Marker(
        location=[scenario.target_lat, scenario.target_lon],
        tooltip=f"Target Terminal ({scenario.terminal_type.value}) @ {scenario.target_lat:.2f}°, {scenario.target_lon:.2f}°",
        icon=folium.Icon(color="red", icon="satellite-dish", prefix="fa"),
    ).add_to(fmap)

    folium.Rectangle(
        bounds=[[scenario.lat_min, scenario.lon_min], [scenario.lat_max, scenario.lon_max]],
        color="#0f172a",
        weight=1.5,
        fill=False,
        dash_array="6,4",
    ).add_to(fmap)

    folium.LayerControl(collapsed=True).add_to(fmap)
    return fmap


def _render_3d_globe(scenario: ScenarioConfig, sat_states: list, show_footprints: bool) -> go.Figure:
    """Render interactive 3D orthographic Earth globe with satellites and coverage cones."""
    fig = go.Figure()

    # ROI polygon
    roi_lats = [scenario.lat_min, scenario.lat_min, scenario.lat_max, scenario.lat_max, scenario.lat_min]
    roi_lons = [scenario.lon_min, scenario.lon_max, scenario.lon_max, scenario.lon_min, scenario.lon_min]
    fig.add_trace(
        go.Scattergeo(
            lat=roi_lats,
            lon=roi_lons,
            mode="lines",
            line=dict(color="#facc15", width=2),
            name="ROI Box",
        )
    )

    # Satellites (cap display for clean rendering)
    sat_sample = sat_states[:120]
    fig.add_trace(
        go.Scattergeo(
            lat=[s.lat_deg for s in sat_sample],
            lon=[s.lon_deg for s in sat_sample],
            text=[f"{s.name} ({s.alt_km:.0f} km)" for s in sat_sample],
            mode="markers",
            marker=dict(size=6, color="#38bdf8", line=dict(width=1, color="#ffffff")),
            name="Satellites",
        )
    )

    if show_footprints:
        # Draw footprints for up to 14 satellites closest to target
        closest = sorted(
            sat_states,
            key=lambda s: (s.lat_deg - scenario.target_lat) ** 2 + (((s.lon_deg - scenario.target_lon + 180) % 360) - 180) ** 2,
        )[:14]
        fp_lats: list[float | None] = []
        fp_lons: list[float | None] = []
        for sat in closest:
            segs = compute_footprint_segments(sat.lat_deg, sat.lon_deg, sat.alt_km, scenario.min_elevation_deg, num_points=49)
            for seg in segs:
                fp_lats.extend([p[0] for p in seg] + [None])
                fp_lons.extend([p[1] for p in seg] + [None])
        if fp_lats:
            fig.add_trace(
                go.Scattergeo(
                    lat=fp_lats,
                    lon=fp_lons,
                    mode="lines",
                    line=dict(color="rgba(56, 189, 248, 0.55)", width=1.3),
                    name=f"Footprints (ε ≥ {scenario.min_elevation_deg:.0f}°)",
                )
            )

    fig.add_trace(
        go.Scattergeo(
            lat=[scenario.target_lat],
            lon=[scenario.target_lon],
            text=[f"Target ({scenario.target_lat:.2f}°, {scenario.target_lon:.2f}°)"],
            mode="markers",
            marker=dict(size=10, color="#ef4444", symbol="diamond"),
            name="Target Terminal",
        )
    )

    fig.update_geos(
        projection_type="orthographic",
        projection_rotation=dict(lat=scenario.target_lat, lon=scenario.target_lon, roll=0),
        showland=True,
        landcolor="rgb(38, 48, 63)",
        showocean=True,
        oceancolor="rgb(15, 23, 42)",
        showcountries=True,
        countrycolor="rgb(71, 85, 105)",
        showcoastlines=True,
        coastlinecolor="rgb(100, 116, 139)",
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        height=540,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="center", x=0.5),
    )
    return fig


def main() -> None:
    _init_session_state()

    st.title("🛰️ NTN RF Planner – Satellite Coverage Studio")
    st.caption(
        "Full Review 1 Implementation · 3GPP TR 38.811 (**[5]**), BPP/Cox/Shadowing (**[9, 10, 12]**), "
        "Payload/Time-Series/Multi-Connectivity (**[1, 3, 4, 8, 14]**), IMT-2020 & Optimizer (**[13, 15]**)"
    )

    # ------------------------- SIDEBAR CONTROLS -------------------------
    with st.sidebar:
        st.header("Scenario Configuration")

        st.selectbox(
            "Constellation Preset",
            options=list(CONSTELLATION_PRESETS.keys()),
            key="const_preset",
            on_change=_on_constellation_preset_change,
        )
        preset_obj = CONSTELLATION_PRESETS[st.session_state.const_preset]

        source_mode = st.radio(
            "Orbit Data Source",
            options=["Walker Parametric", "Bundled TLE", "Live CelesTrak"],
            index=0,
            help="Walker uses circular shell orbits; Bundled TLE & Live CelesTrak use Skyfield/SGP4.",
        )

        col_o1, col_o2 = st.columns(2)
        with col_o1:
            altitude_km = st.number_input("Altitude (km)", min_value=200.0, max_value=40000.0, step=50.0, key="altitude_km")
            num_planes = st.number_input("Planes (P)", min_value=1, max_value=72, step=1, key="num_planes")
        with col_o2:
            inclination_deg = st.number_input("Inclination (°)", min_value=0.0, max_value=98.0, step=0.5, key="inclination_deg")
            sats_per_plane = st.number_input("Sats / Plane", min_value=1, max_value=72, step=1, key="sats_per_plane")

        min_el_deg = st.slider("Min Elevation Mask ε_min (°)", min_value=0.0, max_value=60.0, step=1.0, key="min_el_deg")
        time_offset_min = st.slider("Simulation Time Offset (min)", min_value=-60, max_value=60, value=0, step=1)

        st.divider()
        st.subheader("Payload, RF & Frequency [1, 3, 5]")
        payload_str = st.selectbox("Payload Architecture (Paper [1])", options=[p.value for p in PayloadType], index=0)
        gateway_el_deg = 35.0
        if payload_str == PayloadType.TRANSPARENT.value:
            gateway_el_deg = st.slider("Gateway Feeder El (°)", min_value=10.0, max_value=90.0, value=35.0, step=5.0)

        band_str = st.radio("Operating Band", options=[b.value for b in FrequencyBand], horizontal=True, key="band", on_change=_on_band_change)
        col_rf1, col_rf2 = st.columns(2)
        with col_rf1:
            freq_ghz = st.number_input("Carrier Freq (GHz)", min_value=1.0, max_value=50.0, step=0.5, key="freq_ghz")
            eirp_dbw = st.number_input("Satellite EIRP (dBW)", min_value=0.0, max_value=80.0, step=1.0, key="eirp_dbw")
        with col_rf2:
            bandwidth_mhz = st.number_input("Channel BW (MHz)", min_value=1.0, max_value=500.0, step=5.0, key="bandwidth_mhz")
            beamwidth_deg = st.number_input("Beamwidth (°)", min_value=0.5, max_value=120.0, step=1.0, key="beamwidth_deg")

        reuse_factor = st.slider("Frequency Reuse Channels (K)", min_value=1, max_value=32, value=4, step=1)
        beam_mode = st.radio("Beam Pointing", options=["Steered Spot Beam", "Fixed Nadir Beam"], horizontal=True)
        steered_beam = beam_mode == "Steered Spot Beam"

        st.divider()
        st.subheader("Terminal & 3GPP Channel [5, 13]")
        term_str = st.selectbox("Terminal Type", options=[t.value for t in TerminalType], key="terminal_type", on_change=_on_terminal_change)
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            g_over_t = st.number_input("Terminal G/T (dB/K)", min_value=-45.0, max_value=35.0, step=0.5, key="g_over_t_db_k")
            req_snr_db = st.number_input("Required SNR (dB)", min_value=-10.0, max_value=30.0, value=3.0, step=0.5)
        with col_t2:
            env_str = st.selectbox("Environment", options=[e.value for e in EnvironmentType], index=2)
            rain_p = st.number_input("ITU-R Unavail (%)", min_value=0.01, max_value=20.0, value=1.0, step=0.25)

        num_rx_ant = st.radio("UE Receive Antennas (Paper [13])", options=[1, 2], index=1, horizontal=True)
        chan_cond = st.selectbox(
            "Link State Condition",
            options=["Expected (LoS/NLoS Blend)", "Force LoS", "Force NLoS"],
            index=0,
        )

        st.divider()
        st.subheader("Region & Multi-Connectivity [4]")
        enable_tn_layer = st.checkbox("Overlay Terrestrial 5G gNBs (Hybrid NTN+TN)", value=True)
        st.selectbox("ROI Preset", options=list(ROI_PRESETS.keys()) + ["Custom"], key="roi_preset", on_change=_on_roi_change)
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            target_lat = st.number_input("Target Lat (°)", min_value=-85.0, max_value=85.0, step=0.5, key="target_lat")
            lat_min = st.number_input("ROI Lat Min (°)", min_value=-85.0, max_value=85.0, step=1.0, key="lat_min")
            lon_min = st.number_input("ROI Lon Min (°)", min_value=-180.0, max_value=180.0, step=1.0, key="lon_min")
        with col_r2:
            target_lon = st.number_input("Target Lon (°)", min_value=-180.0, max_value=180.0, step=0.5, key="target_lon")
            lat_max = st.number_input("ROI Lat Max (°)", min_value=-85.0, max_value=85.0, step=1.0, key="lat_max")
            lon_max = st.number_input("ROI Lon Max (°)", min_value=-180.0, max_value=180.0, step=1.0, key="lon_max")

    lat_lo, lat_hi = min(lat_min, lat_max), max(lat_min, lat_max)
    lon_lo, lon_hi = min(lon_min, lon_max), max(lon_min, lon_max)
    if lat_hi - lat_lo < 1.0:
        lat_hi = lat_lo + 2.0
    if lon_hi - lon_lo < 1.0:
        lon_hi = lon_lo + 2.0

    sim_time = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=int(time_offset_min))

    scenario = ScenarioConfig(
        orbit_type=preset_obj.orbit_type,
        altitude_km=float(altitude_km),
        inclination_deg=float(inclination_deg),
        num_planes=int(num_planes),
        sats_per_plane=int(sats_per_plane),
        source_mode=source_mode,
        celestrak_group=st.session_state.celestrak_group,
        timestamp_utc=sim_time,
        band=FrequencyBand(band_str),
        freq_ghz=float(freq_ghz),
        bandwidth_mhz=float(bandwidth_mhz),
        eirp_dbw=float(eirp_dbw),
        beamwidth_deg=float(beamwidth_deg),
        reuse_factor=int(reuse_factor),
        terminal_type=TerminalType(term_str),
        terminal_g_over_t_db_k=float(g_over_t),
        environment=EnvironmentType(env_str),
        min_elevation_deg=float(min_el_deg),
        required_snr_db=float(req_snr_db),
        rain_unavailability_pct=float(rain_p),
        channel_condition=chan_cond,
        payload_type=PayloadType(payload_str),
        gateway_elevation_deg=float(gateway_el_deg),
        num_rx_antennas=int(num_rx_ant),
        enable_terrestrial_layer=bool(enable_tn_layer),
        target_lat=float(target_lat),
        target_lon=float(target_lon),
        lat_min=float(lat_lo),
        lat_max=float(lat_hi),
        lon_min=float(lon_lo),
        lon_max=float(lon_hi),
    )

    # ------------------------- ORBIT PROPAGATION -------------------------
    live_triples_used = None
    if source_mode == "Walker Parametric":
        sat_states = generate_walker_states(
            altitude_km=scenario.altitude_km,
            inclination_deg=scenario.inclination_deg,
            num_planes=scenario.num_planes,
            sats_per_plane=scenario.sats_per_plane,
            timestamp_utc=scenario.timestamp_utc,
            name_prefix=scenario.orbit_type.value,
        )
        orbit_status_msg = f"Walker-Delta ({len(sat_states)} sats @ {scenario.altitude_km:.0f} km)"
    elif source_mode == "Bundled TLE":
        triples = load_bundled_tle_triples(scenario.celestrak_group)
        sat_states = propagate_tle_triples(triples, scenario.timestamp_utc)
        orbit_status_msg = f"Bundled SGP4/Skyfield TLEs ({len(sat_states)} sats, group `{scenario.celestrak_group}`)"
    else:
        try:
            triples = _cached_celestrak_fetch(scenario.celestrak_group, max_sats=120)
            live_triples_used = triples
            sat_states = propagate_tle_triples(triples, scenario.timestamp_utc)
            orbit_status_msg = f"Live CelesTrak SGP4/Skyfield ({len(sat_states)} sats, group `{scenario.celestrak_group}`)"
        except Exception as exc:
            triples = load_bundled_tle_triples(scenario.celestrak_group)
            sat_states = propagate_tle_triples(triples, scenario.timestamp_utc)
            st.warning(f"Live CelesTrak unavailable ({exc}); fell back to Bundled TLEs ({len(sat_states)} sats).")
            orbit_status_msg = f"Bundled Fallback TLEs ({len(sat_states)} sats)"

    # ------------------------- SNAPSHOT & GRID EVALUATIONS -------------------------
    # Include UE Rx antenna array gain in effective G/T for target link budget
    rx_gain_db = 10.0 * math.log10(max(1, scenario.num_rx_antennas))
    scenario_eff = ScenarioConfig(**{**scenario.__dict__, "terminal_g_over_t_db_k": scenario.terminal_g_over_t_db_k + rx_gain_db})

    target_eval = evaluate_target_terminal(scenario_eff, sat_states, steered_beam=steered_beam)

    with st.sidebar:
        st.divider()
        st.subheader("Map Overlay Settings")
        grid_n = st.slider("ROI Heatmap Resolution", min_value=10, max_value=24, value=16, step=2)
        map_metric = st.selectbox(
            "Heatmap Metric",
            options=["SINR (dB)", "SNR (dB)", "Link Margin (dB)", "Coverage Prob (SF+LoS)", "Visible Satellites", "Throughput (Mbps)"],
            index=0,
        )
        show_footprints = st.checkbox("Draw Satellite Footprints (ε ≥ ε_min)", value=True)

    roi_grid = evaluate_roi_grid(scenario_eff, sat_states, grid_n=grid_n, steered_beam=steered_beam)
    mc_res = evaluate_multibeam_and_connectivity(
        scenario=scenario,
        sat_states=sat_states,
        lats_2d=roi_grid.lats_2d,
        lons_2d=roi_grid.lons_2d,
        steered_beam=steered_beam,
    )
    imt_report = evaluate_imt2020_kpis(scenario, roi_grid, mc_res)

    rf_bpp_params = params_from_scenario(scenario_eff)
    rf_bpp_pc = float(analytical_coverage_probability(scenario.required_snr_db, rf_bpp_params))

    # ------------------------- TOP KPI STRIP -------------------------
    st.info(
        f"**Constellation:** {orbit_status_msg} · **Payload:** {scenario.payload_type.value} · "
        f"**UE:** {scenario.num_rx_antennas}-Rx {scenario.terminal_type.value} · "
        f"**Time:** `{scenario.timestamp_utc.strftime('%Y-%m-%d %H:%M UTC')}`"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    srv = target_eval.serving_satellite
    lb = target_eval.link_budget

    with k1:
        if srv and srv.is_visible:
            st.metric("Serving Satellite", f"{srv.elevation_deg:.1f}° El", delta=f"{srv.name} ({len(target_eval.visible_satellites)} vis)")
        elif srv:
            st.metric("Best Below Mask", f"{srv.elevation_deg:.1f}° El", delta=f"< {scenario.min_elevation_deg:.0f}° mask", delta_color="inverse")
        else:
            st.metric("Serving Satellite", "None")

    with k2:
        if srv and srv.elevation_deg > 0:
            rtt_ms = (
                2.0 * srv.one_way_delay_ms + 3.0
                if scenario.payload_type == PayloadType.REGENERATIVE
                else 2.0 * (srv.one_way_delay_ms + (float(slant_range_from_elevation(scenario.gateway_elevation_deg, srv.alt_km)) / 299792.458) * 1000.0) + 4.0
            )
            st.metric("Slant Range & RTT", f"{srv.slant_range_km:.0f} km", delta=f"{srv.one_way_delay_ms:.1f} ms 1-way | {rtt_ms:.1f} ms RTT")
        else:
            st.metric("Slant Range & RTT", "N/A")

    with k3:
        if lb and srv and srv.is_visible:
            sinr_txt = f"{mc_res.serving_sinr_db:.1f} dB SINR" if not np.isnan(mc_res.serving_sinr_db) else "N/A"
            st.metric(
                "Downlink SNR & SINR",
                f"{lb.snr_db:.1f} dB",
                delta=f"{sinr_txt} ({mc_res.cochannel_interferers} co-ch)",
            )
        elif lb:
            st.metric("Downlink SNR (Masked)", f"{lb.snr_db:.1f} dB", delta="Below ε_min", delta_color="off")
        else:
            st.metric("Downlink SNR & SINR", "N/A")

    with k4:
        tp_val = f"{lb.estimated_throughput_mbps:.1f} Mbps" if (lb and srv and srv.is_visible) else "0.0 Mbps"
        cov_delta = (
            f"{mc_res.hybrid_ntn_tn_coverage_pct:.1f}% Hybrid NTN+TN"
            if scenario.enable_terrestrial_layer
            else f"{mc_res.ntn_only_coverage_pct:.1f}% NTN ROI covered"
        )
        st.metric("Throughput & Coverage", tp_val, delta=cov_delta)

    with k5:
        st.metric(
            "IMT-2020 & Paper [9] P_c",
            f"{imt_report.overall_status_active}",
            delta=f"BPP P_c={rf_bpp_pc * 100:.1f}% | 2-Rx {imt_report.pass_count_2rx}/{imt_report.total_checks}",
        )

    # ------------------------- 5 FULL STUDIO TABS -------------------------
    tab_map, tab_link, tab_bpp, tab_ts, tab_opt = st.tabs([
        "🗺️ 1. 2D/3D Map & Multi-Connectivity",
        "📡 2. Link Budget & Paper [5]",
        "📐 3. Stochastic Geo [9, 10, 12]",
        "⏱️ 4. Time-Series & Payload [1, 8, 14]",
        "🎯 5. IMT-2020, Optimizer & MATLAB/STK [13, 15]",
    ])

    # ========================= TAB 1: 2D / 3D COVERAGE MAP =========================
    with tab_map:
        view_mode = st.radio(
            "Map Visualization Mode",
            options=["2D Regional Heatmap (Folium)", "3D Earth Globe (Plotly)", "Side-by-Side 2D + 3D"],
            horizontal=True,
        )
        if view_mode == "2D Regional Heatmap (Folium)":
            m_col1, m_col2 = st.columns([3, 1])
            with m_col1:
                fmap = _render_folium_map(scenario, sat_states, roi_grid, mc_res, map_metric, show_footprints)
                st_folium(fmap, width=None, height=540, returned_objects=[])
            with m_col2:
                st.subheader("Coverage & Multi-Conn [4]")
                st.write(f"- **NTN-Only ROI Cov:** `{mc_res.ntn_only_coverage_pct:.1f}%`")
                if scenario.enable_terrestrial_layer:
                    st.write(f"- **Hybrid NTN+TN Cov:** `{mc_res.hybrid_ntn_tn_coverage_pct:.1f}%`")
                st.write(f"- **Dual-Sat ROI (≥2 vis):** `{mc_res.dual_sat_roi_pct:.1f}%`")
                mean_snr_str = f"{roi_grid.mean_snr_db:.2f} dB" if not np.isnan(roi_grid.mean_snr_db) else "N/A"
                st.write(f"- **Mean ROI SNR:** `{mean_snr_str}`")
                st.write(f"- **Avg Visible Sats:** `{roi_grid.mean_visible_sats:.2f}`")
                st.markdown("---")
                st.subheader("Target Multi-Link")
                st.write(f"- **Visible Sats:** `{mc_res.visible_sat_count}`")
                st.write(f"- **Dual-Sat Available:** `{'Yes' if mc_res.dual_sat_available else 'No'}`")
                if mc_res.differential_delay_ms is not None:
                    st.write(f"- **Diff. Delay Δτ:** `{mc_res.differential_delay_ms:.2f} ms`")
                    st.write(f"- **UE RLC Buffer:** `{mc_res.recommended_rlc_buffer_ms:.1f} ms`")
                if srv:
                    st.write(f"- **Doppler Shift:** `{srv.doppler_shift_khz:+.1f} kHz`")
        elif view_mode == "3D Earth Globe (Plotly)":
            st.plotly_chart(_render_3d_globe(scenario, sat_states, show_footprints), width="stretch")
        else:
            c2d, c3d = st.columns(2)
            with c2d:
                fmap = _render_folium_map(scenario, sat_states, roi_grid, mc_res, map_metric, show_footprints)
                st_folium(fmap, width=None, height=520, returned_objects=[])
            with c3d:
                st.plotly_chart(_render_3d_globe(scenario, sat_states, show_footprints), width="stretch")

        st.subheader(f"Satellites Over Target ({scenario.target_lat:.2f}°, {scenario.target_lon:.2f}°)")
        vis_rows = target_eval.visible_satellites if target_eval.visible_satellites else target_eval.all_satellites[:10]
        if vis_rows:
            df_vis = pd.DataFrame(
                [
                    {
                        "Satellite": s.name,
                        "Visible": "✅" if s.is_visible else "❌ (< ε_min)",
                        "Elevation (°)": round(s.elevation_deg, 2),
                        "Azimuth (°)": round(s.azimuth_deg, 1),
                        "Slant Range (km)": round(s.slant_range_km, 1),
                        "Off-Nadir (°)": round(s.off_nadir_deg, 2),
                        "One-Way Delay (ms)": round(s.one_way_delay_ms, 2),
                        "Doppler (kHz)": round(s.doppler_shift_khz, 2),
                        "Sub-Sat Lat (°)": round(s.sub_lat_deg, 2),
                        "Sub-Sat Lon (°)": round(s.sub_lon_deg, 2),
                    }
                    for s in vis_rows[:25]
                ]
            )
            st.dataframe(df_vis, width="stretch", hide_index=True)

    # ========================= TAB 2: LINK BUDGET & PAPER [5] =========================
    with tab_link:
        if lb is None:
            st.warning("No satellite is above the horizon (0°) at the target terminal. Adjust orbit or simulation time.")
        else:
            col_lb1, col_lb2 = st.columns([1.05, 1.35])
            with col_lb1:
                st.subheader("3GPP TR 38.811 + ITU-Rpy Link Budget")
                lb_rows = [
                    ("Satellite EIRP", f"{lb.eirp_dbw:.2f} dBW", "Planner input"),
                    ("Beam Off-Nadir Roll-off", f"-{lb.beam_rolloff_loss_db:.2f} dB", f"ψ={lb.off_nadir_deg:.1f}°, {beam_mode}"),
                    ("Effective EIRP", f"{lb.effective_eirp_dbw:.2f} dBW", "EIRP - Roll-off"),
                    ("Free-Space Path Loss (FSPL)", f"-{lb.fspl_db:.2f} dB", f"d={lb.slant_range_km:.1f} km, f={scenario.freq_ghz:.1f} GHz"),
                    ("LoS Probability (Table 6.6.1-1)", f"{lb.los_probability * 100:.1f} %", f"{scenario.environment.value} @ {lb.elevation_deg:.1f}° El"),
                    ("Clutter Loss Applied", f"-{lb.clutter_loss_applied_db:.2f} dB", f"NLoS table CL={lb.clutter_loss_nlos_db:.2f} dB"),
                    ("Shadow Fading σ_SF (Table 6.6.2)", f"{lb.sigma_sf_applied_db:.2f} dB", f"LoS={lb.sigma_sf_los_db:.1f} / NLoS={lb.sigma_sf_nlos_db:.1f} dB"),
                    ("ITU-R Gaseous Loss (P.676)", f"-{lb.gas_loss_db:.2f} dB", "ITU-Rpy slant path"),
                    ("ITU-R Cloud + Rain (P.840 / P.618)", f"-{lb.cloud_loss_db + lb.rain_loss_db:.2f} dB", f"Cloud={lb.cloud_loss_db:.2f}, Rain={lb.rain_loss_db:.2f} dB"),
                    ("3GPP Scintillation (Clause 6.6.6)", f"-{lb.scintillation_loss_db:.2f} dB", "Tropospheric/Ionospheric"),
                    ("Total Channel Attenuation", f"{lb.total_path_loss_db:.2f} dB", f"LoS={lb.total_path_loss_los_db:.1f} / NLoS={lb.total_path_loss_nlos_db:.1f} dB"),
                    ("Effective Terminal G/T (incl. Rx array)", f"{lb.terminal_g_over_t_db_k:+.2f} dB/K", f"{scenario.num_rx_antennas}-Rx {scenario.terminal_type.value}"),
                    ("Impl. + Polarization Loss", f"-{lb.impl_pol_loss_db:.2f} dB", "Terminal & feed losses"),
                    ("Received C/N₀", f"{lb.c_over_n0_db_hz:.2f} dB-Hz", "EIRP - PL + G/T - Loss - k_B"),
                    ("Downlink SNR / Co-Channel SINR", f"{lb.snr_db:.2f} / {mc_res.serving_sinr_db:.2f} dB", f"{mc_res.cochannel_interferers} co-ch interferers"),
                    ("Link Margin (SNR - Req)", f"{lb.link_margin_db:+.2f} dB", f"SF+LoS Reliability = {lb.coverage_prob_sf*100:.1f}%"),
                    ("Est. Throughput (3GPP Capped)", f"{lb.estimated_throughput_mbps:.2f} Mbps", f"SE={lb.spectral_efficiency_bps_hz:.2f} bps/Hz"),
                ]
                st.dataframe(pd.DataFrame(lb_rows, columns=["Parameter", "Value", "Notes"]), width="stretch", hide_index=True, height=520)

            with col_lb2:
                st.subheader("Link Budget Waterfall")
                wf_fig = go.Figure(
                    go.Waterfall(
                        orientation="v",
                        measure=["absolute", "relative", "relative", "relative", "relative", "relative", "relative", "total"],
                        x=["Eff. EIRP", "FSPL", "Clutter (CL)", "Atm + Scint", "G/T - k_B", "Impl/Pol", "Noise BW", "SNR (dB)"],
                        y=[
                            lb.effective_eirp_dbw,
                            -lb.fspl_db,
                            -lb.clutter_loss_applied_db,
                            -lb.atmospheric_total_db,
                            lb.terminal_g_over_t_db_k - (-228.599),
                            -lb.impl_pol_loss_db,
                            -10.0 * math.log10(lb.bandwidth_mhz * 1e6),
                            0.0,
                        ],
                        textposition="outside",
                    )
                )
                wf_fig.add_hline(y=lb.required_snr_db, line_dash="dash", line_color="#ef4444", annotation_text=f"Req SNR ({lb.required_snr_db:.1f} dB)")
                wf_fig.update_layout(height=490, margin=dict(l=20, r=20, t=30, b=20), yaxis_title="Power / SNR (dB)")
                st.plotly_chart(wf_fig, width="stretch")

            st.markdown("---")
            st.subheader("Paper [5] Elevation-Dependent Propagation & Terminal Comparison (10° → 90°)")
            els = np.linspace(10.0, 90.0, 41)
            ranges = slant_range_from_elevation(els, scenario.altitude_km)
            off_nad = np.degrees(np.arcsin(np.clip(6371.0 / (6371.0 + scenario.altitude_km) * np.cos(np.radians(els)), -1.0, 1.0)))
            lats_arr = np.full_like(els, scenario.target_lat)
            lons_arr = np.full_like(els, scenario.target_lon)

            c_p5a, c_p5b = st.columns(2)
            with c_p5a:
                fig_pl = go.Figure()
                for env_opt in [EnvironmentType.DENSE_URBAN, EnvironmentType.URBAN, EnvironmentType.SUBURBAN]:
                    res_env = compute_link_budget_vectorized(
                        els, ranges, off_nad, lats_arr, lons_arr,
                        scenario.freq_ghz, scenario.bandwidth_mhz, scenario.eirp_dbw, scenario.beamwidth_deg,
                        TERMINAL_PRESETS[scenario.terminal_type], scenario_eff.terminal_g_over_t_db_k,
                        env_opt, scenario.required_snr_db, scenario.rain_unavailability_pct,
                        "Expected (LoS/NLoS Blend)", steered_beam,
                    )
                    fig_pl.add_trace(go.Scatter(x=els, y=res_env["total_path_loss_db"], mode="lines", name=f"{env_opt.value} (Blend)"))
                fig_pl.update_layout(
                    title=f"Total Path Loss vs. Elevation ({scenario.freq_ghz:.1f} GHz, h={scenario.altitude_km:.0f} km)",
                    xaxis_title="Elevation Angle (°)", yaxis_title="Path Loss (dB)", height=370, margin=dict(l=20, r=20, t=45, b=20),
                )
                st.plotly_chart(fig_pl, width="stretch")

            with c_p5b:
                fig_mg = go.Figure()
                for t_type in [TerminalType.HANDHELD, TerminalType.VSAT]:
                    t_prof = TERMINAL_PRESETS[t_type]
                    res_t = compute_link_budget_vectorized(
                        els, ranges, off_nad, lats_arr, lons_arr,
                        scenario.freq_ghz, scenario.bandwidth_mhz, scenario.eirp_dbw, scenario.beamwidth_deg,
                        t_prof, t_prof.g_over_t_db_k + rx_gain_db,
                        scenario.environment, scenario.required_snr_db, scenario.rain_unavailability_pct,
                        scenario.channel_condition, steered_beam,
                    )
                    fig_mg.add_trace(go.Scatter(x=els, y=res_t["link_margin_db"], mode="lines", name=f"{t_type.value} ({scenario.num_rx_antennas}-Rx)"))
                fig_mg.add_hline(y=0.0, line_dash="dash", line_color="#ef4444", annotation_text="0 dB Closure")
                fig_mg.update_layout(
                    title=f"Link Margin vs. Elevation ({scenario.environment.value})",
                    xaxis_title="Elevation Angle (°)", yaxis_title="Link Margin (dB)", height=370, margin=dict(l=20, r=20, t=45, b=20),
                )
                st.plotly_chart(fig_mg, width="stretch")

    # ========================= TAB 3: STOCHASTIC GEOMETRY [9, 10, 12] =========================
    with tab_bpp:
        st.subheader("Stochastic Geometry: BPP [9], Orbit-Aware Cox [10] & Shadowing [12]")
        b_col1, b_col2, b_col3, b_col4 = st.columns(4)
        with b_col1:
            bpp_mode = st.selectbox("Parameter Regime", options=["Paper [9] IEEE TCOM Benchmark", "Active Scenario RF Bridge"], index=0)
        with b_col2:
            bpp_alpha = st.selectbox("Path-Loss Exponent (α)", options=[2.0, 2.5, 3.0, 4.0], index=0)
        with b_col3:
            bpp_fading = st.selectbox("BPP Fading Model", options=["Rayleigh", "Non-fading"], index=0)
        with b_col4:
            mc_trials = st.slider("Monte Carlo Trials", min_value=2000, max_value=12000, value=5000, step=1000)

        col_opt1, col_opt2, col_opt3 = st.columns(3)
        with col_opt1:
            if bpp_mode == "Paper [9] IEEE TCOM Benchmark":
                bpp_n = st.number_input("Total Sats (N)", min_value=20, max_value=5000, value=720, step=20)
                num_orbits_cox = st.number_input("Cox Orbit Planes (P_orb)", min_value=1, max_value=72, value=24, step=1)
            else:
                bpp_n = max(1, scenario.num_planes * scenario.sats_per_plane)
                num_orbits_cox = max(1, scenario.num_planes)
                st.write(f"**Scenario Sats / Orbits:** `{bpp_n}` sats across `{num_orbits_cox}` planes")
        with col_opt2:
            if bpp_mode == "Paper [9] IEEE TCOM Benchmark":
                bpp_h = st.number_input("Altitude (km)", min_value=200.0, max_value=36000.0, value=1200.0, step=100.0)
            else:
                bpp_h = scenario.altitude_km
                st.write(f"**Scenario Altitude:** `{bpp_h:.0f} km`")
        with col_opt3:
            if bpp_mode == "Paper [9] IEEE TCOM Benchmark":
                bpp_k = st.slider("Orthogonal Channels (K)", min_value=1, max_value=60, value=20, step=1)
            else:
                bpp_k = scenario.reuse_factor
                st.write(f"**Scenario Channels (K):** `{bpp_k}`")

        c_chk1, c_chk2, c_chk3 = st.columns(3)
        with c_chk1:
            fit_neff = st.checkbox("Paper [9] Fit Effective Sats N_eff(φ_i, φ_u)", value=True)
        with c_chk2:
            show_cox = st.checkbox("Paper [10] Overlay Orbit-Aware Cox (LEO/MEO)", value=True)
        with c_chk3:
            show_shad = st.checkbox("Paper [12] Overlay TR 38.811 Shadowing Curve", value=True)

        if bpp_mode == "Paper [9] IEEE TCOM Benchmark":
            active_bpp = BPPParams(
                altitude_km=float(bpp_h), num_satellites=float(bpp_n), num_channels=int(bpp_k),
                ps_w=10.0, pi_w=10.0, noise_w=10 ** ((-98.0 - 30.0) / 10.0),
                alpha=float(bpp_alpha), min_elevation_deg=0.0, fading=bpp_fading,
            )
            walker_p, walker_s = int(num_orbits_cox), max(1, int(round(bpp_n / max(1, int(num_orbits_cox)))))
        else:
            active_bpp = params_from_scenario(scenario_eff)
            active_bpp.alpha = float(bpp_alpha)
            active_bpp.fading = bpp_fading
            walker_p, walker_s = scenario.num_planes, scenario.sats_per_plane

        ths_fine = np.linspace(-20.0, 30.0, 51)
        ths_mc = np.linspace(-20.0, 30.0, 11)

        pc_ana = analytical_coverage_probability(ths_fine, active_bpp)
        c_bar_ana = analytical_average_rate_bps_hz(active_bpp)
        pc_mc, c_bar_mc = simulate_bpp_monte_carlo(ths_mc, active_bpp, num_trials=mc_trials, seed=42)

        cox_p = CoxParams(
            altitude_km=active_bpp.altitude_km,
            num_orbits=max(1, int(num_orbits_cox)),
            sats_per_orbit=float(active_bpp.num_satellites) / max(1, int(num_orbits_cox)),
            num_channels=active_bpp.num_channels,
            ps_w=active_bpp.ps_w,
            pi_w=active_bpp.pi_w,
            noise_w=active_bpp.noise_w,
            alpha=active_bpp.alpha,
            min_elevation_deg=active_bpp.min_elevation_deg,
        )
        p_void_cox = cox_no_satellite_probability(cox_p) if show_cox else 0.0

        m_bpp1, m_bpp2, m_bpp3, m_bpp4 = st.columns(4)
        m_bpp1.metric("Paper [9] Avg Rate C̄", f"{c_bar_ana:.4f} bit/s/Hz", delta=f"MC {c_bar_mc:.4f}")
        if show_cox:
            m_bpp2.metric("Paper [10] Cox Void Prob", f"{p_void_cox * 100:.2f}%", delta=f"{cox_p.num_orbits} orbits x {cox_p.sats_per_orbit:.1f} sats")

        fig_pc = go.Figure()
        fig_pc.add_trace(go.Scatter(x=ths_fine, y=pc_ana, mode="lines", name="Paper [9] BPP Analytical", line=dict(width=3)))
        fig_pc.add_trace(go.Scatter(x=ths_mc, y=pc_mc, mode="markers", name=f"BPP Monte Carlo ({mc_trials})", marker=dict(size=8, symbol="circle-open")))

        if show_cox and active_bpp.altitude_km < 30000:
            pc_cox = cox_analytical_coverage_probability(ths_fine, cox_p)
            pc_cox_mc, _ = simulate_cox_monte_carlo(ths_mc, cox_p, num_trials=1200, seed=314)
            fig_pc.add_trace(go.Scatter(x=ths_fine, y=pc_cox, mode="lines", name="Paper [10] Cox Orbit-Aware", line=dict(width=2.5, color="#f59e0b")))
            fig_pc.add_trace(go.Scatter(x=ths_mc, y=pc_cox_mc, mode="markers", name="Cox Monte Carlo", marker=dict(size=8, symbol="x", color="#f59e0b")))

        if show_shad:
            pc_shad = shadowing_adjusted_bpp_coverage(ths_fine, active_bpp, scenario.environment, scenario.freq_ghz)
            fig_pc.add_trace(go.Scatter(
                x=ths_fine, y=pc_shad, mode="lines",
                name=f"Paper [12] Shadowed ({scenario.environment.value})",
                line=dict(width=2.5, dash="dot", color="#ec4899"),
            ))
            m_bpp4.metric("Paper [12] Shadowed P_c (0 dB)", f"{float(shadowing_adjusted_bpp_coverage(0.0, active_bpp, scenario.environment, scenario.freq_ghz)) * 100:.1f}%")

        if fit_neff and active_bpp.num_satellites >= 6:
            pc_walker, _ = simulate_walker_latitude_sinr(
                ths_mc, active_bpp.altitude_km, scenario.inclination_deg, walker_p, walker_s,
                scenario.target_lat, active_bpp, num_snapshots=140, seed=7,
            )
            n_eff_val, _, _ = estimate_effective_satellites(
                active_bpp.altitude_km, scenario.inclination_deg, walker_p, walker_s, scenario.target_lat, active_bpp,
            )
            neff_params = BPPParams(**{**active_bpp.__dict__, "num_satellites": n_eff_val})
            pc_neff = analytical_coverage_probability(ths_fine, neff_params)
            m_bpp3.metric("Effective Sats N_eff", f"{n_eff_val:.1f}", delta=f"Actual N={int(walker_p * walker_s)} @ φ={scenario.target_lat:.1f}°")
            fig_pc.add_trace(go.Scatter(x=ths_mc, y=pc_walker, mode="markers", name=f"Walker Sim (i={scenario.inclination_deg:.1f}°)", marker=dict(size=8, symbol="diamond")))
            fig_pc.add_trace(go.Scatter(x=ths_fine, y=pc_neff, mode="lines", name=f"BPP Fitted (N_eff={n_eff_val:.1f})", line=dict(dash="dash", width=2)))

        fig_pc.update_layout(
            title=f"Coverage Probability P_c(T): BPP [9] vs. Cox [10] vs. Shadowing [12] (α={bpp_alpha})",
            xaxis_title="SINR Threshold T (dB)", yaxis_title="Coverage Probability P_c(T)",
            yaxis_range=[0.0, 1.03], height=430, margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_pc, width="stretch")

        sw1, sw2 = st.columns(2)
        with sw1:
            k_max = min(80, max(10, int(active_bpp.num_satellites // 4)))
            k_vals = np.unique(np.linspace(1, k_max, 18, dtype=int))
            rates_k = [analytical_average_rate_bps_hz(BPPParams(**{**active_bpp.__dict__, "num_channels": int(kv)})) for kv in k_vals]
            opt_idx = int(np.argmax(rates_k))
            fig_rk = go.Figure(go.Scatter(x=k_vals, y=rates_k, mode="lines+markers", name="C̄(K)"))
            fig_rk.add_vline(x=int(k_vals[opt_idx]), line_dash="dot", line_color="#10b981", annotation_text=f"Optimal K* ≈ {k_vals[opt_idx]}")
            fig_rk.update_layout(
                title="Paper [9] Fig. 4: Average Rate C̄ vs. Frequency Channels (K)",
                xaxis_title="Number of Channels (K)", yaxis_title="Average Rate (bit/s/Hz)",
                height=350, margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_rk, width="stretch")

        with sw2:
            h_vals = np.linspace(300.0, 2000.0, 18)
            fig_ha = go.Figure()
            for n_curve in sorted({int(active_bpp.num_satellites), 300, 720, 1500}):
                pc_h = [float(analytical_coverage_probability(0.0, BPPParams(**{**active_bpp.__dict__, "altitude_km": float(hv), "num_satellites": float(n_curve)}))) for hv in h_vals]
                fig_ha.add_trace(go.Scatter(x=h_vals, y=pc_h, mode="lines+markers", name=f"N = {n_curve}"))
            fig_ha.update_layout(
                title="Paper [9] Fig. 12: Coverage P_c(0 dB) vs. Altitude h",
                xaxis_title="Altitude h (km)", yaxis_title="P_c(T = 0 dB)", yaxis_range=[0.0, 1.03],
                height=350, margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_ha, width="stretch")

    # ========================= TAB 4: DYNAMIC PASSES & PAYLOAD [1, 8, 14] =========================
    with tab_ts:
        st.subheader("Dynamic Orbit Passes, Handovers, Delay/RTT & Doppler (Papers [1], [8], [14])")
        ts_c1, ts_c2 = st.columns(2)
        with ts_c1:
            ts_dur_min = st.slider("Simulation Horizon (minutes)", min_value=30, max_value=360, value=120, step=30)
        with ts_c2:
            ts_step_s = st.selectbox("Sampling Interval (seconds)", options=[30, 60, 120], index=1)

        ts_res = simulate_pass_timeseries(
            scenario=scenario,
            duration_min=int(ts_dur_min),
            step_s=int(ts_step_s),
            steered_beam=steered_beam,
            tle_triples_override=live_triples_used,
        )

        tk1, tk2, tk3, tk4, tk5 = st.columns(5)
        tk1.metric("Time Availability", f"{ts_res.availability_pct:.1f}%")
        tk2.metric("Dual-Sat Time (≥2 vis)", f"{ts_res.dual_connectivity_pct:.1f}%")
        tk3.metric("Handovers / Passes", f"{ts_res.handover_count}", delta=f"{len(ts_res.passes)} satellite passes")
        max_rtt = float(np.nanmax(ts_res.payload_rtt_ms)) if np.any(np.isfinite(ts_res.payload_rtt_ms)) else 0.0
        tk4.metric("Max Payload RTT", f"{max_rtt:.1f} ms", delta=f"{scenario.payload_type.value}")
        tk5.metric("3GPP HARQ Processes", f"{ts_res.harq_processes_needed}", delta="Rel-17 NR-NTN timing")

        c_t1, c_t2 = st.columns(2)
        with c_t1:
            fig_el = go.Figure()
            fig_el.add_trace(go.Scatter(x=ts_res.elapsed_min, y=ts_res.elevation_deg, mode="lines+markers", name="Serving El (°)"))
            fig_el.add_trace(go.Scatter(x=ts_res.elapsed_min, y=ts_res.visible_count * 10.0, mode="lines", name="Visible Sats (x10)", line=dict(dash="dot")))
            fig_el.add_hline(y=scenario.min_elevation_deg, line_dash="dash", line_color="#ef4444", annotation_text="ε_min")
            fig_el.update_layout(title="Serving Elevation & Visibility Over Time", xaxis_title="Elapsed Time (min)", yaxis_title="Elevation (°) / Count×10", height=350)
            st.plotly_chart(fig_el, width="stretch")

        with c_t2:
            fig_dop = go.Figure()
            fig_dop.add_trace(go.Scatter(x=ts_res.elapsed_min, y=ts_res.doppler_shift_khz, mode="lines", name="Doppler Shift (kHz)"))
            fig_dop.add_trace(go.Scatter(x=ts_res.elapsed_min, y=ts_res.payload_rtt_ms, mode="lines", name="Payload RTT (ms)", line=dict(dash="dash")))
            fig_dop.update_layout(title="Doppler Shift (kHz) & Payload RTT (ms)", xaxis_title="Elapsed Time (min)", yaxis_title="kHz / ms", height=350)
            st.plotly_chart(fig_dop, width="stretch")

        fig_sinr_ts = go.Figure()
        fig_sinr_ts.add_trace(go.Scatter(x=ts_res.elapsed_min, y=ts_res.snr_db, mode="lines", name="Downlink SNR (dB)"))
        fig_sinr_ts.add_trace(go.Scatter(x=ts_res.elapsed_min, y=ts_res.sinr_db, mode="lines", name="Co-Channel SINR (dB)"))
        fig_sinr_ts.add_hline(y=scenario.required_snr_db, line_dash="dash", line_color="#ef4444", annotation_text="Required SNR")
        fig_sinr_ts.update_layout(title="Time-Series Downlink SNR & Co-Channel SINR", xaxis_title="Elapsed Time (min)", yaxis_title="dB", height=320)
        st.plotly_chart(fig_sinr_ts, width="stretch")

        st.subheader("Visibility Pass Windows Table")
        if ts_res.passes:
            df_passes = pd.DataFrame(
                [
                    {
                        "Satellite": p.sat_name,
                        "Start (UTC)": p.start_utc.strftime("%H:%M:%S"),
                        "End (UTC)": p.end_utc.strftime("%H:%M:%S"),
                        "Duration (min)": round(p.duration_min, 1),
                        "Max Elevation (°)": round(p.max_elevation_deg, 2),
                        "Min Slant Range (km)": round(p.min_slant_range_km, 1),
                        "Peak |Doppler| (kHz)": round(p.peak_abs_doppler_khz, 2),
                    }
                    for p in ts_res.passes[:40]
                ]
            )
            st.dataframe(df_passes, width="stretch", hide_index=True)
        else:
            st.info("No satellite passes exceeded ε_min within this time window.")

    # ========================= TAB 5: IMT-2020, OPTIMIZER & EXPORTS [13, 15] =========================
    with tab_opt:
        st.subheader("Paper [13]: ITU IMT-2020 Satellite RIT Compliance Scorecard (1-Rx vs. 2-Rx)")
        df_imt = pd.DataFrame(
            [
                {
                    "IMT-2020 KPI": it.metric,
                    "ITU Target": it.target_text,
                    "1-Rx UE Measured": it.measured_1rx,
                    "1-Rx Status": f"✅ {it.status_1rx}" if it.status_1rx == "PASS" else f"❌ {it.status_1rx}",
                    "2-Rx UE Measured": it.measured_2rx,
                    "2-Rx Status": f"✅ {it.status_2rx}" if it.status_2rx == "PASS" else f"❌ {it.status_2rx}",
                    "Notes": it.notes,
                }
                for it in imt_report.items
            ]
        )
        st.dataframe(df_imt, width="stretch", hide_index=True)

        st.markdown("---")
        st.subheader("Paper [15]: Optimal Constellation Altitude (h) & Beamwidth (ψ)")
        oc1, oc2, oc3 = st.columns(3)
        with oc1:
            traffic_dens = st.number_input(
                "User Traffic Density λ_u (users/km²)",
                min_value=0.001, max_value=5.0, value=0.05, step=0.01, format="%.3f",
            )
        with oc2:
            opt_alt_range = st.slider("Altitude Search Bounds (km)", 300, 2000, (350, 1500), step=50)
        with oc3:
            opt_bw_range = st.slider("Beamwidth Search Bounds (°)", 5, 100, (10, 90), step=5)

        opt_scenario = ScenarioConfig(**{**scenario.__dict__, "user_traffic_density_per_km2": float(traffic_dens)})
        opt_res = optimize_altitude_and_beamwidth(
            opt_scenario,
            alt_min_km=float(opt_alt_range[0]),
            alt_max_km=float(opt_alt_range[1]),
            bw_min_deg=float(opt_bw_range[0]),
            bw_max_deg=float(opt_bw_range[1]),
        )

        om1, om2, om3 = st.columns(3)
        om1.metric("Optimal Altitude h*", f"{opt_res.optimal_altitude_km:.0f} km", delta=f"Current: {scenario.altitude_km:.0f} km")
        om2.metric("Optimal Beamwidth ψ*", f"{opt_res.optimal_beamwidth_deg:.0f}°", delta=f"Current: {scenario.beamwidth_deg:.0f}°")
        om3.metric(
            "Max Coverage Objective",
            f"{opt_res.optimal_coverage_prob * 100:.1f}%",
            delta=f"Current: {opt_res.current_coverage_prob * 100:.1f}%",
        )

        fig_opt = go.Figure(
            go.Contour(
                x=opt_res.beamwidths_deg,
                y=opt_res.altitudes_km,
                z=opt_res.coverage_surface * 100.0,
                colorscale="Viridis",
                colorbar=dict(title="P_cov (%)"),
            )
        )
        fig_opt.add_trace(
            go.Scatter(
                x=[opt_res.optimal_beamwidth_deg], y=[opt_res.optimal_altitude_km],
                mode="markers+text", text=["Optimal (h*, ψ*)"], textposition="top center",
                marker=dict(size=12, color="#facc15", symbol="star"), name="Optimal",
            )
        )
        fig_opt.add_trace(
            go.Scatter(
                x=[scenario.beamwidth_deg], y=[scenario.altitude_km],
                mode="markers+text", text=["Current"], textposition="bottom center",
                marker=dict(size=10, color="#ef4444", symbol="circle"), name="Current",
            )
        )
        fig_opt.update_layout(
            title="Paper [15] Joint Optimization Surface: Coverage Probability (%) vs. Altitude & Beamwidth",
            xaxis_title="Satellite Beamwidth ψ (°)", yaxis_title="Constellation Altitude h (km)",
            height=410, margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_opt, width="stretch")

        st.markdown("---")
        st.subheader("MATLAB & Ansys STK Benchmark Validation Export")
        matlab_code = generate_matlab_validation_script(scenario_eff, target_eval)
        stk_json = generate_stk_and_json_report(scenario_eff, target_eval, roi_grid, imt_report)

        ex1, ex2, ex3 = st.columns(3)
        with ex1:
            st.download_button(
                "⬇️ Download MATLAB Script (.m)",
                data=matlab_code,
                file_name="validate_ntn_scenario.m",
                mime="text/plain",
            )
        with ex2:
            st.download_button(
                "⬇️ Download STK + JSON Report (.json)",
                data=stk_json,
                file_name="ntn_stk_benchmark.json",
                mime="application/json",
            )
        with ex3:
            if lb is not None:
                csv_data = pd.DataFrame(
                    [
                        ("EIRP_dBW", lb.eirp_dbw),
                        ("FSPL_dB", lb.fspl_db),
                        ("Clutter_dB", lb.clutter_loss_applied_db),
                        ("Atmospheric_dB", lb.atmospheric_total_db),
                        ("TotalPathLoss_dB", lb.total_path_loss_db),
                        ("SNR_dB", lb.snr_db),
                        ("SINR_dB", mc_res.serving_sinr_db),
                        ("LinkMargin_dB", lb.link_margin_db),
                        ("Throughput_Mbps", lb.estimated_throughput_mbps),
                    ],
                    columns=["Metric", "Value"],
                ).to_csv(index=False)
                st.download_button(
                    "⬇️ Download Link Budget (.csv)",
                    data=csv_data,
                    file_name="ntn_link_budget.csv",
                    mime="text/csv",
                )

        with st.expander("Preview Generated MATLAB Satellite Communications Toolbox Script"):
            st.code(matlab_code, language="matlab")


if __name__ == "__main__":
    main()
