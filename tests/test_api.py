"""API tests: every endpoint responds, and results agree with the engine and with physics."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_and_presets() -> None:
    assert client.get("/api/health").json() == {"status": "ok"}
    p = client.get("/api/presets").json()
    assert "LEO - Starlink Shell (550 km)" in p["constellations"]
    assert p["tr38811"]["tables"]["Dense Urban"]["los_probability_pct"][6] == pytest.approx(72.6)


def test_snapshot_link_budget_is_consistent() -> None:
    r = client.post("/api/snapshot", json={}).json()
    lb = r["link_budget"]
    # C/N0 = EIRP - PL + G/T - losses - k_B ;  SNR = C/N0 - 10 log10(B)
    cn0 = lb["effective_eirp_dbw"] - lb["total_path_loss_db"] + lb["terminal_g_over_t_db_k"] - lb["impl_pol_loss_db"] - lb["k_boltzmann_dbw_k_hz"]
    assert lb["c_over_n0_db_hz"] == pytest.approx(cn0, abs=1e-6)
    assert lb["snr_db"] == pytest.approx(cn0 - lb["noise_bandwidth_db_hz"], abs=1e-6)
    assert lb["link_margin_db"] == pytest.approx(lb["snr_db"] - lb["required_snr_db"], abs=1e-9)
    # Delay = range / c
    v = r["visible"][0]
    assert v["one_way_delay_ms"] == pytest.approx(v["slant_range_km"] / 299.792458, rel=1e-9)
    assert 0.0 <= r["bpp_pc_at_required_snr"] <= 1.0
    assert len(r["roi"]["snr_db"]) == 16


def test_snapshot_rejects_invalid_input() -> None:
    assert client.post("/api/snapshot", json={"scenario": {"altitude_km": 50}}).status_code == 422


def test_channel_sweep_physics() -> None:
    r = client.post("/api/channel/elevation-sweep", json={}).json()
    du = r["environments"]["Dense Urban"]
    # Path loss falls with elevation; NLoS is always worse than LoS
    assert du["path_loss_blend_db"][0] > du["path_loss_blend_db"][-1]
    assert all(n >= l for n, l in zip(du["path_loss_nlos_db"], du["path_loss_los_db"]))
    vs, hh = r["terminals"]["VSAT"]["link_margin_db"], r["terminals"]["Handheld"]["link_margin_db"]
    assert all(a > b for a, b in zip(vs, hh))


def test_bpp_analysis_and_sweeps() -> None:
    r = client.post("/api/bpp/analysis", json={"fit_neff": False}).json()
    assert r["rate_analytical"] == pytest.approx(r["rate_monte_carlo"], rel=0.08)
    g = r["geometry"]
    assert g["r_min_km"] == pytest.approx(1200.0)
    assert g["co_channel_interferers"] == pytest.approx(35.0)
    pcs = [x for x in r["pc_analytical"] if x is not None]
    assert all(a >= b - 1e-9 for a, b in zip(pcs, pcs[1:]))  # P_c(T) decreases with T
    s = client.post("/api/bpp/sweeps", json={}).json()
    assert len(s["rate_vs_k"]) == len(s["k_values"])
    assert s["best_k"] in s["k_values"]


def test_timeline_and_exports() -> None:
    r = client.post("/api/timeline", json={"duration_min": 30, "step_s": 120}).json()
    assert len(r["elapsed_min"]) == 16
    assert r["availability_pct"] > 0
    m = client.post("/api/export/matlab", json={})
    assert m.status_code == 200 and "satelliteScenario" in m.text
    c = client.post("/api/export/csv", json={})
    assert c.text.startswith("metric,value")


def test_validation_endpoint_all_pass() -> None:
    v = client.get("/api/validation").json()
    assert v["total"] >= 20
    assert v["passed"] == v["total"], [c for c in v["checks"] if not c["passed"]]
    assert all(math.isfinite(c["computed"]) for c in v["checks"])
