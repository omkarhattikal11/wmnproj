"""NTN RF Planner - Satellite Coverage Studio (Streamlit Web Application).

Anchored on:
- Paper [5]: X. Lin et al., "5G from Space: An Overview of 3GPP Non-Terrestrial Networks" (3GPP TR 38.811)
- Paper [9]: N. Okati et al., "Downlink Coverage and Rate Analysis of LEO Satellite Constellations Using Stochastic Geometry"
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
from src.channel.tr38811 import clutter_and_shadow_params, los_probability
from src.coverage.grid import evaluate_roi_grid, evaluate_target_terminal
from src.models import (
    CONSTELLATION_PRESETS,
    EnvironmentType,
    FrequencyBand,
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
from src.stochastic_geo.bpp_model import (
    BPPParams,
    analytical_average_rate_bps_hz,
    analytical_coverage_probability,
    estimate_effective_satellites,
    params_from_scenario,
    simulate_bpp_monte_carlo,
    simulate_walker_latitude_sinr,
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
    metric_key: str,
    steered_beam: bool,
    show_footprints: bool,
) -> folium.Map:
    center_lat = 0.5 * (scenario.lat_min + scenario.lat_max)
    center_lon = 0.5 * (scenario.lon_min + scenario.lon_max)
    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=4, tiles="OpenStreetMap")

    # Select metric array and colormap range
    if metric_key == "SNR (dB)":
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
            tooltip = (
                f"Lat/Lon: {lat_c:.2f}°, {lon_c:.2f}°<br>"
                f"{metric_key}: <b>{val_txt}</b><br>"
                f"Best El: {el_txt} | Visible sats: {vis_n}"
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

    # Filter satellites closest to ROI center so map stays readable and fast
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
                    color="#38bdf8",
                    weight=1.3,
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

    # Target Ground Terminal marker
    folium.Marker(
        location=[scenario.target_lat, scenario.target_lon],
        tooltip=f"Target Terminal ({scenario.terminal_type.value}) @ {scenario.target_lat:.2f}°, {scenario.target_lon:.2f}°",
        icon=folium.Icon(color="red", icon="satellite-dish", prefix="fa"),
    ).add_to(fmap)

    # ROI bounding box
    folium.Rectangle(
        bounds=[[scenario.lat_min, scenario.lon_min], [scenario.lat_max, scenario.lon_max]],
        color="#f8fafc",
        weight=1.5,
        fill=False,
        dash_array="6,4",
    ).add_to(fmap)

    folium.LayerControl(collapsed=True).add_to(fmap)
    return fmap


def main() -> None:
    _init_session_state()

    st.title("🛰️ NTN RF Planner – Satellite Coverage Studio")
    st.caption(
        "50–60% Milestone Build · **Paper [5]** 3GPP TR 38.811 Link-Budget & Channel Engine + "
        "**Paper [9]** Okati et al. Stochastic Geometry (BPP) Validator"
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
            help="Walker uses exact circular shell orbits; Bundled TLE & Live CelesTrak use Skyfield/SGP4.",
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
        st.subheader("RF Payload & Frequency")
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
        st.subheader("Terminal & 3GPP Channel [5]")
        term_str = st.selectbox("Terminal Type", options=[t.value for t in TerminalType], key="terminal_type", on_change=_on_terminal_change)
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            g_over_t = st.number_input("Terminal G/T (dB/K)", min_value=-45.0, max_value=35.0, step=0.5, key="g_over_t_db_k")
            req_snr_db = st.number_input("Required SNR (dB)", min_value=-10.0, max_value=30.0, value=3.0, step=0.5)
        with col_t2:
            env_str = st.selectbox("Environment", options=[e.value for e in EnvironmentType], index=2)
            rain_p = st.number_input("ITU-R Unavail (%)", min_value=0.01, max_value=20.0, value=1.0, step=0.25)

        chan_cond = st.selectbox(
            "Link State Condition",
            options=["Expected (LoS/NLoS Blend)", "Force LoS", "Force NLoS"],
            index=0,
        )

        st.divider()
        st.subheader("Region of Interest (ROI)")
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

    # Enforce valid ROI bounds even if user edits min > max temporarily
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
        target_lat=float(target_lat),
        target_lon=float(target_lon),
        lat_min=float(lat_lo),
        lat_max=float(lat_hi),
        lon_min=float(lon_lo),
        lon_max=float(lon_hi),
    )

    # ------------------------- ORBIT PROPAGATION -------------------------
    orbit_status_msg = ""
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
            sat_states = propagate_tle_triples(triples, scenario.timestamp_utc)
            orbit_status_msg = f"Live CelesTrak SGP4/Skyfield ({len(sat_states)} sats, group `{scenario.celestrak_group}`)"
        except Exception as exc:
            triples = load_bundled_tle_triples(scenario.celestrak_group)
            sat_states = propagate_tle_triples(triples, scenario.timestamp_utc)
            st.warning(f"Live CelesTrak unavailable ({exc}); fell back to Bundled TLEs ({len(sat_states)} sats).")
            orbit_status_msg = f"Bundled Fallback TLEs ({len(sat_states)} sats)"

    # ------------------------- TARGET & ROI EVALUATION -------------------------
    target_eval = evaluate_target_terminal(scenario, sat_states, steered_beam=steered_beam)

    with st.sidebar:
        st.divider()
        st.subheader("Map Overlay Settings")
        grid_n = st.slider("ROI Heatmap Resolution", min_value=10, max_value=24, value=16, step=2)
        map_metric = st.selectbox(
            "Heatmap Metric",
            options=["SNR (dB)", "Link Margin (dB)", "Coverage Prob (SF+LoS)", "Visible Satellites", "Throughput (Mbps)"],
            index=0,
        )
        show_footprints = st.checkbox("Draw Satellite Footprints (ε ≥ ε_min)", value=True)

    roi_grid = evaluate_roi_grid(scenario, sat_states, grid_n=grid_n, steered_beam=steered_beam)

    # Quick analytical Paper [9] check using active scenario RF parameters
    rf_bpp_params = params_from_scenario(scenario)
    rf_bpp_pc = float(analytical_coverage_probability(scenario.required_snr_db, rf_bpp_params))

    # ------------------------- TOP KPI STRIP -------------------------
    st.info(f"**Active Constellation:** {orbit_status_msg} · **Timestamp:** `{scenario.timestamp_utc.strftime('%Y-%m-%d %H:%M UTC')}`")

    k1, k2, k3, k4, k5 = st.columns(5)
    srv = target_eval.serving_satellite
    lb = target_eval.link_budget

    with k1:
        if srv and srv.is_visible:
            st.metric("Serving Satellite", f"{srv.elevation_deg:.1f}° El", delta=f"{srv.name} ({len(target_eval.visible_satellites)} vis)")
        elif srv:
            st.metric("Best Below Mask", f"{srv.elevation_deg:.1f}° El", delta=f"< {scenario.min_elevation_deg:.0f}° min mask", delta_color="inverse")
        else:
            st.metric("Serving Satellite", "None")

    with k2:
        if srv and srv.elevation_deg > 0:
            st.metric("Slant Range & Delay", f"{srv.slant_range_km:.0f} km", delta=f"{srv.one_way_delay_ms:.1f} ms one-way")
        else:
            st.metric("Slant Range & Delay", "N/A")

    with k3:
        if lb and srv and srv.is_visible:
            st.metric(
                "Downlink SNR & Margin",
                f"{lb.snr_db:.1f} dB",
                delta=f"{lb.link_margin_db:+.1f} dB margin",
                delta_color="normal" if lb.link_margin_db >= 0 else "inverse",
            )
        elif lb:
            st.metric("Downlink SNR (Masked)", f"{lb.snr_db:.1f} dB", delta="Below ε_min", delta_color="off")
        else:
            st.metric("Downlink SNR & Margin", "N/A")

    with k4:
        tp_val = f"{lb.estimated_throughput_mbps:.1f} Mbps" if (lb and srv and srv.is_visible) else "0.0 Mbps"
        st.metric("Throughput & ROI Cov.", tp_val, delta=f"{roi_grid.area_coverage_pct:.1f}% ROI area covered")

    with k5:
        p_sf_txt = f"{lb.coverage_prob_sf * 100:.1f}% (3GPP SF)" if lb else "N/A"
        st.metric("Paper [9] BPP P_c", f"{rf_bpp_pc * 100:.1f}%", delta=p_sf_txt)

    # ------------------------- MAIN STUDIO TABS -------------------------
    tab_map, tab_link, tab_bpp = st.tabs([
        "🗺️ Tab 1: Coverage Map & Visibility",
        "📡 Tab 2: Link Budget & Paper [5] Channel",
        "📐 Tab 3: Stochastic Geometry & Paper [9] Validation",
    ])

    # ========================= TAB 1: COVERAGE MAP =========================
    with tab_map:
        m_col1, m_col2 = st.columns([3, 1])
        with m_col1:
            fmap = _render_folium_map(
                scenario=scenario,
                sat_states=sat_states,
                roi_grid=roi_grid,
                metric_key=map_metric,
                steered_beam=steered_beam,
                show_footprints=show_footprints,
            )
            st_folium(fmap, width=None, height=540, returned_objects=[])
        with m_col2:
            st.subheader("ROI Summary")
            st.write(f"- **ROI Area Covered:** `{roi_grid.area_coverage_pct:.1f}%`")
            mean_snr_str = f"{roi_grid.mean_snr_db:.2f} dB" if not np.isnan(roi_grid.mean_snr_db) else "N/A"
            st.write(f"- **Mean ROI SNR:** `{mean_snr_str}`")
            st.write(f"- **Avg Visible Sats:** `{roi_grid.mean_visible_sats:.2f}`")
            st.write(f"- **Mean Throughput:** `{roi_grid.mean_throughput_mbps:.1f} Mbps`")
            st.markdown("---")
            st.subheader("Target Visibility")
            st.write(f"- **Visible (ε ≥ {scenario.min_elevation_deg:.0f}°):** `{len(target_eval.visible_satellites)}`")
            if srv:
                st.write(f"- **Top Satellite:** `{srv.name}`")
                st.write(f"- **Azimuth / Off-nadir:** `{srv.azimuth_deg:.1f}° / {srv.off_nadir_deg:.1f}°`")
                st.write(f"- **Doppler Shift:** `{srv.doppler_shift_khz:+.1f} kHz`")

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
                    ("ITU-R Cloud + Rain (P.840 / P.618)", f"-{lb.cloud_loss_db + lb.rain_loss_db:.2f} dB", f"Cloud={lb.cloud_loss_db:.2f}, Rain={lb.rain_loss_db:.2f} dB (p={scenario.rain_unavailability_pct}%)"),
                    ("3GPP Scintillation (Clause 6.6.6)", f"-{lb.scintillation_loss_db:.2f} dB", "Tropospheric/Ionospheric"),
                    ("Total Channel Attenuation", f"{lb.total_path_loss_db:.2f} dB", f"LoS={lb.total_path_loss_los_db:.1f} / NLoS={lb.total_path_loss_nlos_db:.1f} dB"),
                    ("Terminal G/T", f"{lb.terminal_g_over_t_db_k:+.2f} dB/K", f"{scenario.terminal_type.value}"),
                    ("Impl. + Polarization Loss", f"-{lb.impl_pol_loss_db:.2f} dB", "Terminal & feed losses"),
                    ("Received C/N₀", f"{lb.c_over_n0_db_hz:.2f} dB-Hz", "EIRP - PL + G/T - Loss - k_B"),
                    ("Channel Noise BW (10 log₁₀ B)", f"-{10*math.log10(lb.bandwidth_mhz*1e6):.2f} dB-Hz", f"B = {lb.bandwidth_mhz:.1f} MHz"),
                    ("Downlink SNR", f"{lb.snr_db:.2f} dB", f"LoS={lb.snr_los_db:.1f} / NLoS={lb.snr_nlos_db:.1f} dB"),
                    ("Required SNR Threshold", f"{lb.required_snr_db:.2f} dB", "Target link threshold"),
                    ("Link Margin", f"{lb.link_margin_db:+.2f} dB", f"SF+LoS Reliability = {lb.coverage_prob_sf*100:.1f}%"),
                    ("Est. Throughput (3GPP Capped)", f"{lb.estimated_throughput_mbps:.2f} Mbps", f"SE={lb.spectral_efficiency_bps_hz:.2f} bps/Hz (Shannon {lb.shannon_capacity_mbps:.1f} Mbps)"),
                ]
                st.dataframe(
                    pd.DataFrame(lb_rows, columns=["Parameter", "Value", "Notes"]),
                    width="stretch",
                    hide_index=True,
                    height=520,
                )

            with col_lb2:
                st.subheader("Link Budget Waterfall")
                wf_fig = go.Figure(
                    go.Waterfall(
                        orientation="v",
                        measure=["absolute", "relative", "relative", "relative", "relative", "relative", "relative", "total"],
                        x=[
                            "Eff. EIRP",
                            "FSPL",
                            "Clutter (CL)",
                            "Atm + Scint",
                            "G/T - k_B",
                            "Impl/Pol",
                            "Noise BW",
                            "SNR (dB)",
                        ],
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
                        connector={"line": {"color": "rgb(100, 116, 139)"}},
                    )
                )
                wf_fig.add_hline(y=lb.required_snr_db, line_dash="dash", line_color="#ef4444", annotation_text=f"Req SNR ({lb.required_snr_db:.1f} dB)")
                wf_fig.update_layout(height=490, margin=dict(l=20, r=20, t=30, b=20), yaxis_title="Power / SNR (dB)")
                st.plotly_chart(wf_fig, width="stretch")

            # Paper [5] Elevation Curves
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
                        elevation_deg=els,
                        slant_range_km=ranges,
                        off_nadir_deg=off_nad,
                        lat_deg=lats_arr,
                        lon_deg=lons_arr,
                        freq_ghz=scenario.freq_ghz,
                        bandwidth_mhz=scenario.bandwidth_mhz,
                        eirp_dbw=scenario.eirp_dbw,
                        beamwidth_deg=scenario.beamwidth_deg,
                        terminal_profile=TERMINAL_PRESETS[scenario.terminal_type],
                        terminal_g_over_t_override=scenario.terminal_g_over_t_db_k,
                        environment=env_opt,
                        required_snr_db=scenario.required_snr_db,
                        rain_unavailability_pct=scenario.rain_unavailability_pct,
                        channel_condition="Expected (LoS/NLoS Blend)",
                        steered_beam=steered_beam,
                    )
                    fig_pl.add_trace(
                        go.Scatter(x=els, y=res_env["total_path_loss_db"], mode="lines", name=f"{env_opt.value} (Blend)")
                    )
                res_los_ref = compute_link_budget_vectorized(
                    elevation_deg=els,
                    slant_range_km=ranges,
                    off_nadir_deg=off_nad,
                    lat_deg=lats_arr,
                    lon_deg=lons_arr,
                    freq_ghz=scenario.freq_ghz,
                    bandwidth_mhz=scenario.bandwidth_mhz,
                    eirp_dbw=scenario.eirp_dbw,
                    beamwidth_deg=scenario.beamwidth_deg,
                    terminal_profile=TERMINAL_PRESETS[scenario.terminal_type],
                    terminal_g_over_t_override=scenario.terminal_g_over_t_db_k,
                    environment=scenario.environment,
                    required_snr_db=scenario.required_snr_db,
                    rain_unavailability_pct=scenario.rain_unavailability_pct,
                    channel_condition="Force LoS",
                    steered_beam=steered_beam,
                )
                fig_pl.add_trace(
                    go.Scatter(x=els, y=res_los_ref["fspl_db"], mode="lines", name="Pure FSPL", line=dict(dash="dot"))
                )
                fig_pl.update_layout(
                    title=f"Total Path Loss vs. Elevation ({scenario.freq_ghz:.1f} GHz, h={scenario.altitude_km:.0f} km)",
                    xaxis_title="Elevation Angle (°)",
                    yaxis_title="Path Loss (dB)",
                    height=380,
                    margin=dict(l=20, r=20, t=45, b=20),
                )
                st.plotly_chart(fig_pl, width="stretch")

            with c_p5b:
                fig_mg = go.Figure()
                for t_type in [TerminalType.HANDHELD, TerminalType.VSAT]:
                    t_prof = TERMINAL_PRESETS[t_type]
                    res_t = compute_link_budget_vectorized(
                        elevation_deg=els,
                        slant_range_km=ranges,
                        off_nadir_deg=off_nad,
                        lat_deg=lats_arr,
                        lon_deg=lons_arr,
                        freq_ghz=scenario.freq_ghz,
                        bandwidth_mhz=scenario.bandwidth_mhz,
                        eirp_dbw=scenario.eirp_dbw,
                        beamwidth_deg=scenario.beamwidth_deg,
                        terminal_profile=t_prof,
                        terminal_g_over_t_override=None,
                        environment=scenario.environment,
                        required_snr_db=scenario.required_snr_db,
                        rain_unavailability_pct=scenario.rain_unavailability_pct,
                        channel_condition=scenario.channel_condition,
                        steered_beam=steered_beam,
                    )
                    fig_mg.add_trace(
                        go.Scatter(
                            x=els,
                            y=res_t["link_margin_db"],
                            mode="lines",
                            name=f"{t_type.value} (G/T={t_prof.g_over_t_db_k:+.1f} dB/K)",
                        )
                    )
                fig_mg.add_hline(y=0.0, line_dash="dash", line_color="#ef4444", annotation_text="0 dB Closure")
                fig_mg.update_layout(
                    title=f"Link Margin vs. Elevation ({scenario.environment.value}, {scenario.channel_condition})",
                    xaxis_title="Elevation Angle (°)",
                    yaxis_title="Link Margin (dB)",
                    height=380,
                    margin=dict(l=20, r=20, t=45, b=20),
                )
                st.plotly_chart(fig_mg, width="stretch")

    # ========================= TAB 3: PAPER [9] BPP VALIDATION =========================
    with tab_bpp:
        st.subheader("Paper [9]: Analytical BPP Stochastic Geometry vs. Simulation")
        b_col1, b_col2, b_col3, b_col4 = st.columns(4)
        with b_col1:
            bpp_mode = st.selectbox(
                "Parameter Regime",
                options=["Paper [9] IEEE TCOM Benchmark", "Active Scenario RF Bridge"],
                index=0,
            )
        with b_col2:
            bpp_alpha = st.selectbox("Path-Loss Exponent (α)", options=[2.0, 2.5, 3.0, 4.0], index=0)
        with b_col3:
            bpp_fading = st.selectbox("Fading Model", options=["Rayleigh", "Non-fading"], index=0)
        with b_col4:
            mc_trials = st.slider("Monte Carlo Trials", min_value=2000, max_value=15000, value=6000, step=1000)

        col_opt1, col_opt2, col_opt3 = st.columns(3)
        with col_opt1:
            if bpp_mode == "Paper [9] IEEE TCOM Benchmark":
                bpp_n = st.number_input("Benchmark Total Sats (N)", min_value=20, max_value=5000, value=720, step=20)
            else:
                bpp_n = max(1, scenario.num_planes * scenario.sats_per_plane)
                st.write(f"**Scenario Sats (N):** `{bpp_n}`")
        with col_opt2:
            if bpp_mode == "Paper [9] IEEE TCOM Benchmark":
                bpp_h = st.number_input("Benchmark Altitude (km)", min_value=200.0, max_value=36000.0, value=1200.0, step=100.0)
            else:
                bpp_h = scenario.altitude_km
                st.write(f"**Scenario Altitude:** `{bpp_h:.0f} km`")
        with col_opt3:
            if bpp_mode == "Paper [9] IEEE TCOM Benchmark":
                bpp_k = st.slider("Orthogonal Channels (K)", min_value=1, max_value=60, value=20, step=1)
            else:
                bpp_k = scenario.reuse_factor
                st.write(f"**Scenario Channels (K):** `{bpp_k}`")

        fit_neff = st.checkbox(
            f"Compute & Plot Effective Satellite Count N_eff(φ_i={scenario.inclination_deg:.1f}°, φ_u={scenario.target_lat:.1f}°) vs. Walker Constellation",
            value=True,
        )

        if bpp_mode == "Paper [9] IEEE TCOM Benchmark":
            active_bpp = BPPParams(
                altitude_km=float(bpp_h),
                num_satellites=float(bpp_n),
                num_channels=int(bpp_k),
                ps_w=10.0,
                pi_w=10.0,
                noise_w=10 ** ((-98.0 - 30.0) / 10.0),
                alpha=float(bpp_alpha),
                min_elevation_deg=0.0,
                fading=bpp_fading,
            )
            walker_p, walker_s = 24, max(1, int(round(bpp_n / 24)))
        else:
            active_bpp = params_from_scenario(scenario)
            active_bpp.alpha = float(bpp_alpha)
            active_bpp.fading = bpp_fading
            walker_p, walker_s = scenario.num_planes, scenario.sats_per_plane

        ths_fine = np.linspace(-20.0, 30.0, 51)
        ths_mc = np.linspace(-20.0, 30.0, 11)

        pc_ana = analytical_coverage_probability(ths_fine, active_bpp)
        c_bar_ana = analytical_average_rate_bps_hz(active_bpp)
        pc_mc, c_bar_mc = simulate_bpp_monte_carlo(ths_mc, active_bpp, num_trials=mc_trials, seed=42)

        m_bpp1, m_bpp2, m_bpp3 = st.columns(3)
        m_bpp1.metric("Analytical Average Rate C̄", f"{c_bar_ana:.4f} bit/s/Hz", delta=f"{c_bar_ana * scenario.bandwidth_mhz:.2f} Mbps @ {scenario.bandwidth_mhz:.0f} MHz")
        m_bpp2.metric("Monte Carlo Rate C̄", f"{c_bar_mc:.4f} bit/s/Hz", delta=f"Diff {abs(c_bar_ana - c_bar_mc):.4f}")

        fig_pc = go.Figure()
        fig_pc.add_trace(
            go.Scatter(x=ths_fine, y=pc_ana, mode="lines", name="Paper [9] Analytical (BPP)", line=dict(width=3))
        )
        fig_pc.add_trace(
            go.Scatter(
                x=ths_mc,
                y=pc_mc,
                mode="markers",
                name=f"Monte Carlo BPP ({mc_trials} trials)",
                marker=dict(size=9, symbol="circle-open", line=dict(width=2)),
            )
        )

        if fit_neff and active_bpp.num_satellites >= 6:
            pc_walker, _ = simulate_walker_latitude_sinr(
                thresholds_db=ths_mc,
                altitude_km=active_bpp.altitude_km,
                inclination_deg=scenario.inclination_deg,
                num_planes=walker_p,
                sats_per_plane=walker_s,
                user_lat_deg=scenario.target_lat,
                params=active_bpp,
                num_snapshots=160,
                seed=7,
            )
            n_eff_val, _, _ = estimate_effective_satellites(
                altitude_km=active_bpp.altitude_km,
                inclination_deg=scenario.inclination_deg,
                num_planes=walker_p,
                sats_per_plane=walker_s,
                user_lat_deg=scenario.target_lat,
                base_params=active_bpp,
            )
            neff_params = BPPParams(
                altitude_km=active_bpp.altitude_km,
                num_satellites=n_eff_val,
                num_channels=active_bpp.num_channels,
                ps_w=active_bpp.ps_w,
                pi_w=active_bpp.pi_w,
                noise_w=active_bpp.noise_w,
                alpha=active_bpp.alpha,
                min_elevation_deg=active_bpp.min_elevation_deg,
                fading=active_bpp.fading,
            )
            pc_neff = analytical_coverage_probability(ths_fine, neff_params)
            m_bpp3.metric("Effective Sats N_eff", f"{n_eff_val:.1f}", delta=f"Actual N={int(walker_p * walker_s)} @ φ_u={scenario.target_lat:.1f}°")
            fig_pc.add_trace(
                go.Scatter(
                    x=ths_mc,
                    y=pc_walker,
                    mode="markers",
                    name=f"Walker Sim (i={scenario.inclination_deg:.1f}°, lat={scenario.target_lat:.1f}°)",
                    marker=dict(size=9, symbol="diamond"),
                )
            )
            fig_pc.add_trace(
                go.Scatter(
                    x=ths_fine,
                    y=pc_neff,
                    mode="lines",
                    name=f"BPP Fitted (N_eff={n_eff_val:.1f})",
                    line=dict(dash="dash", width=2.5),
                )
            )
        else:
            m_bpp3.metric("P_c at 0 dB Threshold", f"{float(analytical_coverage_probability(0.0, active_bpp)):.3f}")

        fig_pc.update_layout(
            title=f"Downlink Coverage Probability P_c(T) vs. SINR Threshold (α={bpp_alpha}, {bpp_fading})",
            xaxis_title="SINR Threshold T (dB)",
            yaxis_title="Coverage Probability P_c(T)",
            yaxis_range=[0.0, 1.03],
            height=420,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_pc, width="stretch")

        # Sweeps: Rate vs K and P_c vs Altitude
        sw1, sw2 = st.columns(2)
        with sw1:
            k_max = min(80, max(10, int(active_bpp.num_satellites // 4)))
            k_vals = np.unique(np.linspace(1, k_max, 18, dtype=int))
            rates_k = []
            for k_val in k_vals:
                p_k = BPPParams(
                    altitude_km=active_bpp.altitude_km,
                    num_satellites=active_bpp.num_satellites,
                    num_channels=int(k_val),
                    ps_w=active_bpp.ps_w,
                    pi_w=active_bpp.pi_w,
                    noise_w=active_bpp.noise_w,
                    alpha=active_bpp.alpha,
                    min_elevation_deg=active_bpp.min_elevation_deg,
                    fading=active_bpp.fading,
                )
                rates_k.append(analytical_average_rate_bps_hz(p_k))
            opt_idx = int(np.argmax(rates_k))
            fig_rk = go.Figure(
                go.Scatter(x=k_vals, y=rates_k, mode="lines+markers", name="C̄(K)")
            )
            fig_rk.add_vline(
                x=int(k_vals[opt_idx]),
                line_dash="dot",
                line_color="#10b981",
                annotation_text=f"Optimal K* ≈ {k_vals[opt_idx]}",
            )
            fig_rk.update_layout(
                title="Paper [9] Fig. 4 Tradeoff: Average Rate C̄ vs. Frequency Channels (K)",
                xaxis_title="Number of Orthogonal Frequency Channels (K)",
                yaxis_title="Average Achievable Rate (bit/s/Hz)",
                height=360,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_rk, width="stretch")

        with sw2:
            h_vals = np.linspace(300.0, 2000.0, 18)
            fig_ha = go.Figure()
            for n_curve in sorted({int(active_bpp.num_satellites), 300, 720, 1500}):
                pc_h = []
                for h_v in h_vals:
                    p_hv = BPPParams(
                        altitude_km=float(h_v),
                        num_satellites=float(n_curve),
                        num_channels=active_bpp.num_channels,
                        ps_w=active_bpp.ps_w,
                        pi_w=active_bpp.pi_w,
                        noise_w=active_bpp.noise_w,
                        alpha=active_bpp.alpha,
                        min_elevation_deg=active_bpp.min_elevation_deg,
                        fading=active_bpp.fading,
                    )
                    pc_h.append(float(analytical_coverage_probability(0.0, p_hv)))
                fig_ha.add_trace(go.Scatter(x=h_vals, y=pc_h, mode="lines+markers", name=f"N = {n_curve}"))
            fig_ha.update_layout(
                title="Coverage Probability (T = 0 dB) vs. LEO Altitude h (Paper [9] Fig. 12)",
                xaxis_title="Constellation Altitude h (km)",
                yaxis_title="P_c(T = 0 dB)",
                yaxis_range=[0.0, 1.03],
                height=360,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_ha, width="stretch")


if __name__ == "__main__":
    main()
