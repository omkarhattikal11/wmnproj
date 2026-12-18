"""NTN RF Planner - FastAPI backend.

Run:  .venv/bin/uvicorn api.main:app --port 8000
Docs: http://localhost:8000/docs   (interactive API documentation)
Site: http://localhost:8000/       (serves the built React app from frontend/dist)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from api import services
from api.schemas import BPPIn, ScenarioIn, SnapshotIn, TimelineIn

app = FastAPI(
    title="NTN RF Planner API",
    version="2.0.0",
    description=(
        "Backend for the NTN RF Planner – Satellite Coverage Studio. Implements Paper [5] "
        "(3GPP TR 38.811 channel model + link budget) and Paper [9] (Okati et al. BPP "
        "stochastic-geometry coverage and rate)."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", tags=["meta"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/presets", tags=["meta"])
def get_presets() -> dict:
    """Constellation, region and terminal presets, plus the TR 38.811 tables."""
    return services.presets()


@app.post("/api/snapshot", tags=["scenario"])
def post_snapshot(req: SnapshotIn) -> dict:
    """Satellite positions, target link budget (Paper [5]) and region grid at one instant."""
    return services.snapshot(req)


@app.post("/api/channel/elevation-sweep", tags=["paper-5"])
def post_channel_sweep(scn: ScenarioIn) -> dict:
    """Paper [5]: path loss, LoS probability and link margin versus elevation angle."""
    return services.channel_sweep(scn)


@app.post("/api/bpp/analysis", tags=["paper-9"])
def post_bpp_analysis(req: BPPIn) -> dict:
    """Paper [9]: coverage probability, average rate, serving distance and N_eff fit."""
    return services.bpp_analysis(req)


@app.post("/api/bpp/sweeps", tags=["paper-9"])
def post_bpp_sweeps(req: BPPIn) -> dict:
    """Paper [9]: rate vs channels K, coverage vs altitude and vs number of satellites."""
    return services.bpp_sweeps(req)


@app.post("/api/timeline", tags=["scenario"])
def post_timeline(req: TimelineIn) -> dict:
    """Satellite passes over the target with the Paper [5] link budget over time."""
    return services.timeline(req)


@app.post("/api/export/{kind}", tags=["validation"])
def post_export(kind: Literal["matlab", "stk", "csv"], scn: ScenarioIn) -> Response:
    """MATLAB / STK / CSV files for cross-checking in external tools."""
    content, filename, media = services.export(scn, kind)
    return Response(content, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/api/validation", tags=["validation"])
def get_validation() -> dict:
    """Reference checks against 3GPP TR 38.811 / TR 38.821 values and Paper [9] simulation."""
    return services.validation()


# ---- Serve the built React site (frontend/dist) when present
_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if _DIST.exists():
    app.mount("/assets", StaticFiles(directory=_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path.startswith("api/"):
            raise HTTPException(status_code=404)
        file = _DIST / path
        return FileResponse(file if path and file.is_file() else _DIST / "index.html")
