# NTN RF Planner – Satellite Coverage Studio

A web application for planning 5G Non-Terrestrial Network (NTN) satellite coverage. It has a **Python/FastAPI backend** that does the calculations and a **React website** that shows the results. Next to each result it shows the theory behind it: the equation, what each symbol means, the same equation with your live numbers, and a short explanation of what the result means.

**Scope:** two papers from the Review 1 literature survey.

| | Paper | What the planner does with it |
|---|---|---|
| **[5]** | X. Lin et al., "5G from Space: An Overview of 3GPP Non-Terrestrial Networks," IEEE Commun. Standards Mag., 2021 (3GPP TR 38.811 channel model) | Deterministic link budget for one satellite and one user: FSPL, LoS probability, clutter loss, shadow fading, ITU-R gas/cloud/rain, scintillation, then C/N0, SNR, margin, reliability and throughput for Handheld and VSAT terminals in four environments, S-band and Ka-band |
| **[9]** | N. Okati et al., "Downlink Coverage and Rate Analysis of LEO Satellite Constellations Using Stochastic Geometry," IEEE Trans. Commun., 2020 | Statistical model of a whole constellation as a spherical Binomial Point Process: serving-distance distribution (Lemmas 1–2), coverage probability P_c(T) and average rate (Theorems 1–4, Rayleigh and non-fading), Monte Carlo validation, N_eff fit for Walker constellations, and design sweeps over K, altitude and N |

## Architecture

```
Browser (React + TypeScript, Vite)          FastAPI backend (Python)                 Engine (src/)
 ├─ Sidebar: scenario inputs     ── JSON ─▶  POST /api/snapshot          ─▶  orbit/ (Walker, SGP4 TLEs, geometry)
 ├─ Overview                                 POST /api/channel/elevation-sweep    channel/tr38811.py  (Paper [5])
 ├─ Coverage & Geometry (Leaflet, globe)     POST /api/bpp/analysis               link_budget/
 ├─ Link Budget · Paper [5] (KaTeX theory)   POST /api/bpp/sweeps                 coverage/ (region grid)
 ├─ Stochastic Geometry · Paper [9]          POST /api/timeline                   stochastic_geo/bpp_model.py (Paper [9])
 ├─ Pass Timeline + exports                  POST /api/export/{matlab,stk,csv}    validation/ (exports, reference checks)
 └─ Validation                   ◀─ JSON ──  GET  /api/validation, /api/presets
```

- `api/`: FastAPI app (`main.py`), request validation (`schemas.py`) and the code that calls the engine (`services.py`). Interactive API docs are at `/docs`.
- `frontend/`: React site. `src/tabs/` holds one file per tab; `src/components/Theory.tsx` holds the theory panels (step, symbol table, interpretation).
- `src/`: the calculation engine, unchanged in structure from Review 1.

## Run it

One-time setup:
```bash
cd "/Users/omkarhattikal/Desktop/wmn proj"
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
```

Start the app (the backend also serves the built website):
```bash
.venv/bin/uvicorn api.main:app --port 8000
```
Open **http://localhost:8000**. The API documentation is at http://localhost:8000/docs.

To work on the frontend with hot reload, run the backend as above and, in a second terminal:
```bash
cd frontend && npm run dev
```
Then open http://localhost:5173. Its `/api` calls are forwarded to port 8000.

## Validation

`src/validation/reference_checks.py` compares the planner against independent references. The results appear in the website's ✅ Validation tab, and the same checks run in `pytest`:

- **3GPP TR 38.811** table spot values: LoS probability, clutter loss, shadow-fading σ, scintillation.
- **3GPP TR 38.821** reference values: slant range and round-trip delay at 10° for GEO / LEO-1200 / LEO-600, and Handheld / VSAT G/T.
- **Physics:** the TR 38.811 FSPL formula against the Friis equation.
- **Paper [9]:**
  - Analytical P_c(T) and rate against Monte Carlo simulation (Rayleigh and non-fading).
  - A closed-form limiting case.

Run the tests:
```bash
.venv/bin/pytest -q
```

## Supporting tools (Review 1 tools table)
- **Orbit data:** Walker-Delta constellations; Skyfield/SGP4 propagation of bundled TLEs (synthetic presets, names ending in `-SIM`) or live CelesTrak TLEs.
- **Pass timeline:** elevation, path loss, SNR, delay, Doppler and visibility windows over the target.
- **Exports:** MATLAB Satellite Communications Toolbox script (`.m`), Ansys STK/JSON report and link-budget CSV. These files must be run in those tools; the planner does not compare against them automatically.
