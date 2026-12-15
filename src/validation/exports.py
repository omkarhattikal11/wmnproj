"""MATLAB Satellite Communications Toolbox & Ansys STK validation exporters."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from src.coverage.grid import ROIGridResult, TargetEvaluation
from src.evaluation.imt2020_and_optimizer import IMT2020Report
from src.models import ScenarioConfig


def generate_matlab_validation_script(
    scenario: ScenarioConfig,
    target_eval: TargetEvaluation,
) -> str:
    """Generate a ready-to-run MATLAB Satellite Communications Toolbox benchmark script."""
    start_str = scenario.timestamp_utc.strftime("%Y, %m, %d, %H, %M, %S")
    srv_name = target_eval.serving_satellite.name if target_eval.serving_satellite else "N/A"
    py_el = target_eval.serving_satellite.elevation_deg if target_eval.serving_satellite else 0.0
    py_snr = target_eval.link_budget.snr_db if target_eval.link_budget else 0.0

    return f"""%% NTN RF Planner - MATLAB Satellite Communications Toolbox Validation Script
% Auto-generated benchmark matching active Python studio scenario.
% Cross-checks orbit geometry (walkerDelta + aer) and RF downlink SNR.

clear; clc;

startTime = datetime({start_str});
stopTime  = startTime + hours(2);
sampleTime = 60; % seconds

sc = satelliteScenario(startTime, stopTime, sampleTime);

% Constellation: Walker-Delta ({scenario.orbit_type.value})
semiMajorAxis = (6371 + {scenario.altitude_km:.2f}) * 1e3; % meters
inclination   = {scenario.inclination_deg:.2f}; % deg
totalSats     = {scenario.num_planes * scenario.sats_per_plane};
numPlanes     = {scenario.num_planes};
phasing       = 1;

sats = walkerDelta(sc, semiMajorAxis, inclination, totalSats, numPlanes, phasing);

% Target Ground Station ({scenario.terminal_type.value})
gs = groundStation(sc, {scenario.target_lat:.4f}, {scenario.target_lon:.4f}, ...
    MinElevationAngle={scenario.min_elevation_deg:.1f});

% Geometry verification at t = startTime
[az, el, range_m] = aer(gs, sats, startTime);
[maxEl, bestIdx] = max(el);
fprintf('MATLAB Best El: %.2f deg | Slant Range: %.1f km\\n', maxEl, range_m(bestIdx)/1e3);
fprintf('Python Reference (%s): %.2f deg El | Downlink SNR: %.2f dB\\n', '{srv_name}', {py_el:.2f}, {py_snr:.2f});

% Link Budget Check (3GPP / ITU-R baseline)
fc_Hz   = {scenario.freq_ghz:.3f}e9;
bw_Hz   = {scenario.bandwidth_mhz:.2f}e6;
eirp_dBW = {scenario.eirp_dbw:.2f};
gOverT  = {scenario.terminal_g_over_t_db_k:.2f};
fspl_dB = 32.45 + 20*log10({scenario.freq_ghz:.3f}) + 20*log10(range_m(bestIdx));
kB_dBW  = -228.6;
cn0     = eirp_dBW - fspl_dB + gOverT - 2.0 - kB_dBW;
snr_dB  = cn0 - 10*log10(bw_Hz);
fprintf('MATLAB FSPL-only SNR: %.2f dB (Python includes TR 38.811 clutter + ITU-R rain/gas)\\n', snr_dB);
"""


def generate_stk_and_json_report(
    scenario: ScenarioConfig,
    target_eval: TargetEvaluation,
    roi_grid: ROIGridResult,
    imt_report: IMT2020Report,
) -> str:
    """Export structured JSON scenario & Ansys STK / benchmark summary."""
    srv = target_eval.serving_satellite
    lb = target_eval.link_budget
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scenario": {
            "orbit_type": scenario.orbit_type.value,
            "altitude_km": scenario.altitude_km,
            "inclination_deg": scenario.inclination_deg,
            "num_planes": scenario.num_planes,
            "sats_per_plane": scenario.sats_per_plane,
            "payload_type": scenario.payload_type.value,
            "freq_ghz": scenario.freq_ghz,
            "bandwidth_mhz": scenario.bandwidth_mhz,
            "eirp_dbw": scenario.eirp_dbw,
            "beamwidth_deg": scenario.beamwidth_deg,
            "reuse_factor": scenario.reuse_factor,
            "terminal_type": scenario.terminal_type.value,
            "terminal_g_over_t_db_k": scenario.terminal_g_over_t_db_k,
            "num_rx_antennas": scenario.num_rx_antennas,
            "environment": scenario.environment.value,
            "min_elevation_deg": scenario.min_elevation_deg,
            "target_lat_deg": scenario.target_lat,
            "target_lon_deg": scenario.target_lon,
        },
        "stk_walker_commands": [
            f"Walker */Satellite/NTN_Sat Type Delta NumPlanes {scenario.num_planes} NumSatsPerPlane {scenario.sats_per_plane} InterPlanePhase 1",
            f"SetPosition */Facility/Target_Terminal Geodetic {scenario.target_lat:.4f} {scenario.target_lon:.4f} 0.0",
            f"SetConstraint */Facility/Target_Terminal ElevationAngle Min {scenario.min_elevation_deg:.1f}",
        ],
        "target_results": {
            "serving_satellite": srv.name if srv else None,
            "elevation_deg": round(srv.elevation_deg, 3) if srv else None,
            "slant_range_km": round(srv.slant_range_km, 2) if srv else None,
            "one_way_delay_ms": round(srv.one_way_delay_ms, 3) if srv else None,
            "doppler_shift_khz": round(srv.doppler_shift_khz, 3) if srv else None,
            "total_path_loss_db": round(lb.total_path_loss_db, 3) if lb else None,
            "snr_db": round(lb.snr_db, 3) if lb else None,
            "link_margin_db": round(lb.link_margin_db, 3) if lb else None,
            "throughput_mbps": round(lb.estimated_throughput_mbps, 3) if lb else None,
        },
        "roi_summary": {
            "area_coverage_pct": round(roi_grid.area_coverage_pct, 2),
            "mean_visible_sats": round(roi_grid.mean_visible_sats, 2),
            "mean_throughput_mbps": round(roi_grid.mean_throughput_mbps, 2),
        },
        "imt2020_summary": {
            "overall_status": imt_report.overall_status_active,
            "pass_1rx": imt_report.pass_count_1rx,
            "pass_2rx": imt_report.pass_count_2rx,
            "total_checks": imt_report.total_checks,
        },
    }
    return json.dumps(payload, indent=2)
