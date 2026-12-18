# NTN RF Planner – Satellite Coverage Studio

Interactive 5G/6G Non-Terrestrial Network (NTN) RF coverage, link-budget, and stochastic-geometry planner.

**Scope:** this project implements two papers from the Review 1 literature survey — **Paper [5]** and **Paper [9]**.

## Implemented Papers
- **Paper [5] — 3GPP NTN Channel & Link Budget** (*X. Lin et al., IEEE Comm. Standards Mag., Dec. 2021 / 3GPP TR 38.811 V15.4.0*):
  - Elevation-dependent Free-Space Path Loss (FSPL), LoS probability (`Table 6.6.1-1`), clutter loss (`CL`), and shadow fading (`sigma_SF`) across `Dense Urban`, `Urban`, `Suburban`, and `Rural` environments and `S-band` / `Ka-band`.
  - ITU-R slant-path atmospheric attenuation (gaseous, cloud, rain) via `itur` (`ITU-Rpy`) + TR 38.811 Clause 6.6.6 scintillation.
  - End-to-end downlink link budget for `Handheld` and `VSAT` terminals (`C/N0`, `SNR`, `Link Margin`, shadow-fading reliability, and capped throughput).
- **Paper [9] — Stochastic Geometry Analytical Validator** (*N. Okati et al., IEEE TCOM, Aug. 2020*):
  - Spherical Binomial Point Process (BPP) analytical downlink coverage probability `P_c(T)` and average achievable rate `C_bar` for Rayleigh (`Theorems 1 & 3`) and Non-fading (`Theorems 2 & 4`) channels.
  - Monte Carlo BPP validation and latitude-specific effective satellite count `N_eff(phi_i, phi_u)` fitting for Walker-Delta constellations.

## Supporting Tools (Review 1 tools table)
- Orbit data: Walker-Delta constellations, Skyfield/SGP4 propagation of bundled TLEs (**synthetic** presets, names ending in `-SIM`) or live CelesTrak TLEs.
- Satellite pass timeline over the target: elevation, Paper [5] path loss and SNR, delay, Doppler, and visibility windows.
- Maps: 2D Folium heatmaps and a 3D Plotly globe.
- Validation exports: MATLAB Satellite Communications Toolbox script (`.m`), Ansys STK/JSON report, and link-budget CSV (to be run in those tools).

## Quick Start
```bash
cd "/Users/omkarhattikal/Desktop/wmn proj"
source .venv/bin/activate
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

## Running Tests
```bash
"/Users/omkarhattikal/Desktop/wmn proj/.venv/bin/pytest" -v
```
