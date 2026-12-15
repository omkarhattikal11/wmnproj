# NTN RF Planner – Satellite Coverage Studio

Interactive 5G/6G Non-Terrestrial Network (NTN) RF coverage, link-budget, dynamic pass, and stochastic-geometry studio (**100% Review 1 Implementation**).

## Implemented Literature & Engineering Stack
- **Orbit, Payload & Time-Series (Papers [1], [8], [14])**:
  - Walker-Delta parametric constellations + `Skyfield` / `SGP4` TLE propagation (bundled offline LEO/MEO/GEO TLEs + live CelesTrak).
  - **Transparent (Bent-Pipe)** vs. **Regenerative (On-Board gNB)** payload RTT and 3GPP Rel-17 HARQ process sizing.
  - Dynamic pass timelines (elevation, Doppler shift & Doppler rate, SNR/SINR, handovers, and visibility windows).
- **3GPP NTN Channel & Link Budget (Paper [5])**:
  - 3GPP TR 38.811 V15.4.0 elevation-dependent FSPL, LoS probability (`Table 6.6.1-1`), clutter loss & shadow fading (`Tables 6.6.2-1..3`), and scintillation (`Clause 6.6.6`).
  - `ITU-Rpy` (`itur`) gaseous, cloud, and rain attenuation across `Handheld` and `VSAT` terminals (`1-Rx` / `2-Rx`).
- **Multi-Beam & Multi-Connectivity (Papers [3], [4])**:
  - Co-channel SINR evaluation, dual-satellite diversity & differential delay $\Delta\tau$, and hybrid **NTN + Terrestrial 5G gNB** coverage overlay.
- **Stochastic Geometry Analytical Suite (Papers [9], [10], [11], [12])**:
  - **Paper [9]** Spherical BPP analytical coverage $P_c(T)$, average rate $\bar{C}$, Monte Carlo verification, and effective satellite count $N_{\text{eff}}(\phi_i, \phi_u)$.
  - **Paper [10]** Orbit-aware **Cox Point Process** (LEO & MEO) void probability & coverage.
  - **Paper [12]** TR 38.811 distance/elevation-dependent shadowing analytics.
- **IMT-2020 Scorecard, Constellation Optimizer & Validation Exports (Papers [13], [15])**:
  - Automated ITU IMT-2020 Satellite RIT pass/fail scorecard (`1-Rx` vs `2-Rx`).
  - Joint **(Altitude $h$, Beamwidth $\psi$)** coverage optimizer.
  - Downloadable **MATLAB Satellite Communications Toolbox** (`.m`), **Ansys STK / JSON**, and **CSV** validation exports.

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
