import { useState } from "react";
import { api, BppRequest, Scenario, useApi } from "../api";
import Plot from "../components/Plot";
import { Insight, f } from "../components/Theory";

const DEFAULT: BppRequest = {
  mode: "benchmark", num_satellites: 720, altitude_km: 1200, num_channels: 20, walker_planes: 24,
  alpha: 2, fading: "Rayleigh", mc_trials: 6000, fit_neff: true,
};

export default function BppTab({ scenario }: { scenario: Scenario }) {
  const [req, setReq] = useState<BppRequest>(DEFAULT);
  const set = (p: Partial<BppRequest>) => setReq((r) => ({ ...r, ...p }));
  const scenKey = req.mode === "scenario" ? JSON.stringify(scenario) : JSON.stringify([scenario.inclination_deg, scenario.target_lat]);
  const key = JSON.stringify(req) + scenKey;
  const ana = useApi((s) => api.bpp(scenario, req, s), key);
  const sw = useApi((s) => api.bppSweeps(scenario, req, s), JSON.stringify({ ...req, fit_neff: false, mc_trials: 0 }) + (req.mode === "scenario" ? JSON.stringify(scenario) : ""));
  const a = ana.data;
  const g = a?.geometry;
  const pr = a?.params;

  return (
    <div className="stack">

      <section className="card">
        <div className="toolbar wrap">
          <div className="seg">
            <button className={req.mode === "benchmark" ? "active" : ""} onClick={() => set({ mode: "benchmark" })}>Benchmark</button>
            <button className={req.mode === "scenario" ? "active" : ""} onClick={() => set({ mode: "scenario" })}>Use my sidebar scenario</button>
          </div>
          {req.mode === "benchmark" ? (
            <>
              <label className="inline">N <input type="number" value={req.num_satellites} min={20} max={5000} step={20} onChange={(e) => +e.target.value && set({ num_satellites: +e.target.value })} /></label>
              <label className="inline">h (km) <input type="number" value={req.altitude_km} min={300} max={36000} step={100} onChange={(e) => +e.target.value && set({ altitude_km: +e.target.value })} /></label>
              <label className="inline">K <input type="number" value={req.num_channels} min={1} max={200} onChange={(e) => +e.target.value && set({ num_channels: +e.target.value })} /></label>
              <label className="inline">Walker planes <input type="number" value={req.walker_planes} min={1} max={72} onChange={(e) => +e.target.value && set({ walker_planes: +e.target.value })} /></label>
            </>
          ) : (
            <span className="muted">N = {scenario.num_planes * scenario.sats_per_plane}, h = {scenario.altitude_km} km, K = {scenario.reuse_factor}, ε<sub>min</sub> = {scenario.min_elevation_deg}° from the sidebar</span>
          )}
          <label className="inline">α <select value={req.alpha} onChange={(e) => set({ alpha: +e.target.value })}>{[2, 2.5, 3, 4].map((v) => <option key={v} value={v}>{v}</option>)}</select></label>
          <label className="inline">Fading <select value={req.fading} onChange={(e) => set({ fading: e.target.value as BppRequest["fading"] })}><option>Rayleigh</option><option>Non-fading</option></select></label>
          <label className="inline">MC trials <select value={req.mc_trials} onChange={(e) => set({ mc_trials: +e.target.value })}>{[2000, 6000, 12000].map((v) => <option key={v} value={v}>{v}</option>)}</select></label>
          <label className="inline"><input type="checkbox" checked={req.fit_neff} onChange={(e) => set({ fit_neff: e.target.checked })} /> Fit N<sub>eff</sub></label>
          {ana.loading && <span className="busy-dot">computing…</span>}
        </div>
        {req.mode === "benchmark"
          ? <p className="muted">Benchmark uses normalised paper-style powers: P<sub>s</sub> = P<sub>i</sub> = 10 W at 1 km, noise −98 dBm, ε<sub>min</sub> = 0°.</p>
          : <p className="muted">Scenario mode converts your EIRP, frequency, G/T and bandwidth into P<sub>s</sub>, σ²: P<sub>s</sub> = EIRP − FSPL(1 km) + G/T + 10log₁₀290 − 2 dB, and noise = k<sub>B</sub>·290 K·B/K. Interferers are seen through side lobes 10 dB lower.</p>}
        {ana.error && <div className="error">{ana.error}</div>}
      </section>

      {a && g && pr && (
        <>

          <div className="two-col">
            <section className="card">
              <h3>Coverage probability P<sub>c</sub>(T)</h3>
              <Plot data={[
                { type: "scatter", mode: "lines", x: a.thresholds_db, y: a.pc_analytical, name: "Analytical", line: { width: 3, color: "#2563eb" } },
                { type: "scatter", mode: "markers", x: a.thresholds_mc_db, y: a.pc_monte_carlo, name: `Monte Carlo BPP (${req.mc_trials})`, marker: { size: 9, symbol: "circle-open", color: "#0f172a", line: { width: 2 } } },
                ...(a.neff ? [
                  { type: "scatter" as const, mode: "markers" as const, x: a.thresholds_mc_db, y: a.neff.pc_walker, name: `Walker constellation (i=${a.neff.inclination_deg}°)`, marker: { size: 8, symbol: "diamond", color: "#ea580c" } },
                  { type: "scatter" as const, mode: "lines" as const, x: a.thresholds_db, y: a.neff.pc_fitted, name: `BPP with N_eff=${f(a.neff.n_eff, 0)}`, line: { dash: "dash", color: "#ea580c" } },
                ] : []),
              ]} layout={{ xaxis: { title: { text: "SINR threshold T (dB)" } }, yaxis: { title: { text: "P_c(T)" }, range: [0, 1.03] } }} height={380} />
              <Insight>
                read the curve as "the fraction of users whose SINR exceeds T". At T = 0 dB, {f(a.pc_at_0db * 100, 1)}% of users have more signal than interference + noise.
                {a.neff && <> A real Walker constellation is not uniform: satellites crowd near latitude ±{f(a.neff.inclination_deg, 0)}°. At the user latitude {f(a.neff.user_lat_deg, 1)}° it behaves like a random constellation with N<sub>eff</sub> = {f(a.neff.n_eff, 0)} instead of {a.neff.n_actual} satellites.</>}
              </Insight>
            </section>
            <section className="card">
              <h3>Serving distance r<sub>0</sub>: Lemma 2 vs simulation</h3>
              <Plot data={[
                { type: "histogram", x: a.distance.mc_samples_km, histnorm: "probability density", name: "Simulated nearest distance", marker: { color: "rgba(100,116,139,0.45)" }, nbinsx: 40 },
                { type: "scatter", mode: "lines", x: a.distance.r_km, y: a.distance.pdf, name: "f_R0(r) analytical", line: { width: 3, color: "#2563eb" } },
              ]} layout={{ xaxis: { title: { text: "Distance to nearest satellite r₀ (km)" }, range: [g.r_min_km * 0.97, Math.min(g.r_max_km, [...a.distance.mc_samples_km].sort((x, y) => x - y)[Math.floor(a.distance.mc_samples_km.length * 0.995)] * 1.15)] }, yaxis: { title: { text: "Probability density" } }, bargap: 0.02 }} height={380} />
              <Insight>with more satellites the nearest one is closer (the peak moves toward r<sub>min</sub> = h). A closer serving satellite means a stronger signal, but more satellites also means more interferers.</Insight>
            </section>
          </div>
        </>
      )}

      {sw.data ? (
        <div className="three-col">
          <section className="card">
            <h3>Rate vs number of channels K</h3>
            <Plot data={[{ type: "scatter", mode: "lines+markers", x: sw.data.k_values, y: sw.data.rate_vs_k, name: "C̄(K)" }]}
              layout={{ xaxis: { title: { text: "K" } }, yaxis: { title: { text: "C̄ (bit/s/Hz)" } },
                shapes: [{ type: "line", x0: sw.data.best_k, x1: sw.data.best_k, yref: "paper", y0: 0, y1: 1, line: { dash: "dot", color: "#16a34a" } }], showlegend: false }} height={300} />
            <Insight>few channels: strong interference; many channels: each user gets a thin slice of spectrum. The best trade-off here is K ≈ {sw.data.best_k}.</Insight>
          </section>
          <section className="card">
            <h3>P<sub>c</sub>(0 dB) vs altitude</h3>
            <Plot data={sw.data.altitude_curves.map((c) => ({ type: "scatter" as const, mode: "lines" as const, x: sw.data!.altitudes_km, y: c.pc, name: `N = ${c.n}` }))}
              layout={{ xaxis: { title: { text: "Altitude h (km)" } }, yaxis: { title: { text: "P_c(0 dB)" }, range: [0, 1.03] }, legend: { orientation: "h", y: 1.15 }, margin: { l: 56, r: 20, t: 50, b: 48 } }} height={300} />
            <Insight>
              higher satellites see more of the Earth, so more interferers become visible; lower satellites are closer but cover less.
              {sw.data.altitude_curves.map((c) => ` N=${c.n}: best ≈ ${f(c.best_altitude_km, 0)} km.`).join("")}
              {sw.data.altitude_curves.every((c) => c.best_altitude_km <= sw.data!.altitudes_km[0] + 1) && " Here the optimum is at the lowest altitude shown, so this setting is interference-limited."}
            </Insight>
          </section>
          <section className="card">
            <h3>P<sub>c</sub>(0 dB) vs number of satellites N</h3>
            <Plot data={[{ type: "scatter", mode: "lines+markers", x: sw.data.n_values, y: sw.data.pc_vs_n, name: "P_c" }]}
              layout={{ xaxis: { title: { text: "Number of satellites N" }, type: "log" }, yaxis: { title: { text: "P_c(0 dB)" }, range: [0, 1.03] }, showlegend: false,
                shapes: [{ type: "line", x0: sw.data.best_n, x1: sw.data.best_n, yref: "paper", y0: 0, y1: 1, line: { dash: "dot", color: "#16a34a" } }] }} height={300} />
            <Insight>adding satellites first helps (fewer coverage holes), then hurts (more co-channel interference) at fixed K = {sw.data.num_channels}. Peak ≈ {f(sw.data.best_pc_vs_n * 100, 1)}% at N ≈ {sw.data.best_n}.</Insight>
          </section>
        </div>
      ) : <div className="loading">Loading sweeps…</div>}
    </div>
  );
}
