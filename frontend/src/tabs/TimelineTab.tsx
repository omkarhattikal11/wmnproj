import { useState } from "react";
import { api, Scenario, useApi } from "../api";
import Plot from "../components/Plot";
import { Insight, Kpi, f } from "../components/Theory";

export default function TimelineTab({ scenario }: { scenario: Scenario }) {
  const [dur, setDur] = useState(120);
  const [step, setStep] = useState(60);
  const tl = useApi((s) => api.timeline(scenario, dur, step, s), JSON.stringify([scenario, dur, step]));
  const t = tl.data;
  const finite = (a: (number | null)[]) => a.filter((v): v is number => v !== null);
  const snr = t ? finite(t.snr_db) : [];
  const el = t ? finite(t.elevation_deg) : [];

  return (
    <div className="stack">

      <section className="card">
        <div className="toolbar">
          <label className="inline">Horizon <select value={dur} onChange={(e) => setDur(+e.target.value)}>{[30, 60, 120, 240, 360].map((v) => <option key={v} value={v}>{v} min</option>)}</select></label>
          <label className="inline">Step <select value={step} onChange={(e) => setStep(+e.target.value)}>{[30, 60, 120].map((v) => <option key={v} value={v}>{v} s</option>)}</select></label>
          {tl.loading && <span className="busy-dot">computing…</span>}
        </div>
        {tl.error && <div className="error">{tl.error}</div>}
        {t && (
          <div className="kpis">
            <Kpi label="Time with ≥1 satellite" value={`${f(t.availability_pct)}%`} />
            <Kpi label="Satellite passes" value={`${t.passes.length}`} sub={`${t.serving_changes} serving changes`} />
            <Kpi label="SNR range" value={snr.length ? `${f(Math.min(...snr))} … ${f(Math.max(...snr))} dB` : "—"} />
            <Kpi label="Elevation range" value={el.length ? `${f(Math.min(...el))}° … ${f(Math.max(...el))}°` : "—"} />
          </div>
        )}
      </section>

      {t && (
        <>
          <div className="two-col">
            <section className="card">
              <h3>Serving elevation and visible satellites</h3>
              <Plot data={[
                { type: "scatter", mode: "lines", x: t.elapsed_min, y: t.elevation_deg, name: "Serving elevation (°)", line: { color: "#2563eb" } },
                { type: "bar", x: t.elapsed_min, y: t.visible_count, name: "Visible satellites", yaxis: "y2", marker: { color: "rgba(100,116,139,0.35)" } },
              ]} layout={{
                xaxis: { title: { text: "Time (min)" } }, yaxis: { title: { text: "Elevation (°)" } },
                yaxis2: { title: { text: "Visible" }, overlaying: "y", side: "right", showgrid: false },
                shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: scenario.min_elevation_deg, y1: scenario.min_elevation_deg, line: { color: "#ef4444", dash: "dash" } }],
              }} />
            </section>
            <section className="card">
              <h3>Path loss and SNR over time</h3>
              <Plot data={[
                { type: "scatter", mode: "lines", x: t.elapsed_min, y: t.snr_db, name: "SNR (dB)", line: { color: "#16a34a" } },
                { type: "scatter", mode: "lines", x: t.elapsed_min, y: t.total_path_loss_db, name: "Path loss (dB)", yaxis: "y2", line: { color: "#dc2626", dash: "dot" } },
              ]} layout={{
                xaxis: { title: { text: "Time (min)" } }, yaxis: { title: { text: "SNR (dB)" } },
                yaxis2: { title: { text: "Path loss (dB)" }, overlaying: "y", side: "right", showgrid: false, autorange: "reversed" },
                shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: scenario.required_snr_db, y1: scenario.required_snr_db, line: { color: "#ef4444", dash: "dash" } }],
              }} />
            </section>
            <section className="card">
              <h3>Doppler shift and delay</h3>
              <Plot data={[
                { type: "scatter", mode: "lines", x: t.elapsed_min, y: t.doppler_shift_khz, name: "Doppler (kHz)", line: { color: "#7c3aed" } },
                { type: "scatter", mode: "lines", x: t.elapsed_min, y: t.one_way_delay_ms, name: "One-way delay (ms)", yaxis: "y2", line: { color: "#0891b2", dash: "dash" } },
              ]} layout={{
                xaxis: { title: { text: "Time (min)" } }, yaxis: { title: { text: "Doppler (kHz)" } },
                yaxis2: { title: { text: "Delay (ms)" }, overlaying: "y", side: "right", showgrid: false },
              }} />
            </section>
            <section className="card">
              <h3>What the curves show</h3>
              <Insight>
                the SNR curve mirrors the elevation curve: when the serving satellite is high, path loss is low (right axis is reversed) and SNR is high.
                Each jump is a change of serving satellite. Doppler swings from positive (approaching) to negative (receding) during a pass, up to
                {" "}{f(Math.max(0, ...finite(t.doppler_shift_khz).map(Math.abs)), 0)} kHz at {scenario.freq_ghz} GHz, which a 5G NTN terminal must pre-compensate.
              </Insight>
            </section>
          </div>

          <section className="card">
            <h3>Visibility windows (passes above ε<sub>min</sub> = {scenario.min_elevation_deg}°)</h3>
            {t.passes.length === 0 ? <p className="muted">No passes in this window.</p> : (
              <div className="scroll-y">
                <table className="data">
                  <thead><tr><th>Satellite</th><th>Start (UTC)</th><th>End (UTC)</th><th>Duration (min)</th><th>Max elevation °</th><th>Min range km</th><th>Peak |Doppler| kHz</th></tr></thead>
                  <tbody>{t.passes.slice(0, 60).map((p, i) => (
                    <tr key={i}><td>{p.sat_name}</td><td>{p.start_utc.slice(11, 19)}</td><td>{p.end_utc.slice(11, 19)}</td><td>{f(p.duration_min)}</td>
                      <td>{f(p.max_elevation_deg, 1)}</td><td>{f(p.min_slant_range_km, 0)}</td><td>{f(p.peak_abs_doppler_khz, 1)}</td></tr>
                  ))}</tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}

      <section className="card">
        <h3>Export for MATLAB / Ansys STK cross-checks</h3>
        <p className="muted">These files describe the current scenario so it can be rebuilt in MATLAB Satellite Communications Toolbox or STK and the results compared. They must be run in those tools; nothing is compared automatically.</p>
        <div className="btn-row">
          <button onClick={() => api.download("matlab", scenario)}>⬇ MATLAB script (.m)</button>
          <button onClick={() => api.download("stk", scenario)}>⬇ STK / JSON report</button>
          <button onClick={() => api.download("csv", scenario)}>⬇ Link budget (.csv)</button>
        </div>
      </section>
    </div>
  );
}
