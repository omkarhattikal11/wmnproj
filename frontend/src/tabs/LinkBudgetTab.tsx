import type { ChannelSweep, Presets, Scenario, Snapshot } from "../api";
import Plot from "../components/Plot";
import { Insight, f } from "../components/Theory";

const ENV_COLORS: Record<string, string> = { "Dense Urban": "#b91c1c", Urban: "#ea580c", Suburban: "#2563eb", Rural: "#059669" };

export default function LinkBudgetTab({ scenario, snap, sweep, presets }: { scenario: Scenario; snap: Snapshot | null; sweep: ChannelSweep | null; presets: Presets | null }) {
  const lb = snap?.link_budget;
  if (!snap) return <div className="loading">Loading link budget…</div>;
  if (!lb) return <div className="warn">No satellite is above the horizon at the target. Change the time offset or constellation.</div>;

  const env = scenario.environment;
  const table = presets?.tr38811.tables[env];
  const bandTable = table?.bands[lb.table_band];
  const row = lb.table_row_index;
  const refEls = presets?.tr38811.reference_elevations_deg ?? [];


  return (
    <div className="stack">


      {table && bandTable && (
        <section className="card">
          <h3>The 3GPP TR 38.811 table rows used ({env}, {lb.table_band})</h3>
          <div className="scroll-x">
            <table className="data small">
              <thead><tr><th>Elevation</th>{refEls.map((e, i) => <th key={e} className={i === row ? "hl" : ""}>{e}°</th>)}</tr></thead>
              <tbody>
                <tr><td>LoS probability % (Table 6.6.1-1)</td>{table.los_probability_pct.map((v, i) => <td key={i} className={i === row ? "hl" : ""}>{f(v, 1)}</td>)}</tr>
                <tr><td>σ<sub>SF</sub> LoS (dB)</td>{bandTable.los_sigma_sf.map((v, i) => <td key={i} className={i === row ? "hl" : ""}>{f(v, 2)}</td>)}</tr>
                <tr><td>σ<sub>SF</sub> NLoS (dB)</td>{bandTable.nlos_sigma_sf.map((v, i) => <td key={i} className={i === row ? "hl" : ""}>{f(v, 2)}</td>)}</tr>
                <tr><td>Clutter loss CL NLoS (dB)</td>{bandTable.nlos_cl.map((v, i) => <td key={i} className={i === row ? "hl" : ""}>{f(v, 2)}</td>)}</tr>
              </tbody>
            </table>
          </div>
          <p className="muted">Highlighted column = the row used for the serving satellite at {f(lb.elevation_deg, 1)}°.</p>
        </section>
      )}

      <section className="card">
        <h3>Link budget waterfall</h3>
        <Plot height={380} data={[{
          type: "waterfall", orientation: "v",
          measure: ["absolute", "relative", "relative", "relative", "relative", "relative", "relative", "relative", "total"],
          x: ["EIRP", "Beam roll-off", "FSPL", "Clutter", "Atmosphere", "G/T − k_B", "Impl./pol.", "Noise BW", "SNR"],
          y: [lb.eirp_dbw, -lb.beam_rolloff_loss_db, -lb.fspl_db, -lb.clutter_loss_applied_db, -lb.atmospheric_total_db,
            lb.terminal_g_over_t_db_k - lb.k_boltzmann_dbw_k_hz, -lb.impl_pol_loss_db, -lb.noise_bandwidth_db_hz, 0],
          text: [lb.eirp_dbw, -lb.beam_rolloff_loss_db, -lb.fspl_db, -lb.clutter_loss_applied_db, -lb.atmospheric_total_db,
            lb.terminal_g_over_t_db_k - lb.k_boltzmann_dbw_k_hz, -lb.impl_pol_loss_db, -lb.noise_bandwidth_db_hz, lb.snr_db].map((v) => f(v, 1)),
          textposition: "outside",
          increasing: { marker: { color: "#16a34a" } }, decreasing: { marker: { color: "#dc2626" } }, totals: { marker: { color: "#2563eb" } },
        }]} layout={{
          yaxis: { title: { text: "dB" } }, showlegend: false,
          shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: lb.required_snr_db, y1: lb.required_snr_db, line: { color: "#ef4444", dash: "dash" } }],
        }} />
        <p className="muted">Read left to right: start from the satellite's EIRP, subtract each loss (red), add the receiver's G/T and the Boltzmann term (green), subtract the noise bandwidth, and land on the SNR (blue). The dashed line is the required SNR.</p>
      </section>

      {sweep ? (
        <div className="two-col">
          <section className="card">
            <h3>Path loss vs elevation</h3>
            <Plot data={[
              ...Object.entries(sweep.environments).map(([name, e]) => ({
                type: "scatter" as const, mode: "lines" as const, x: sweep.elevation_deg, y: e.path_loss_blend_db, name, line: { color: ENV_COLORS[name] },
              })),
              { type: "scatter", mode: "lines", x: sweep.elevation_deg, y: sweep.fspl_db, name: "Free space only", line: { dash: "dot", color: "#475569" } },
            ]} layout={{ xaxis: { title: { text: "Elevation ε (°)" } }, yaxis: { title: { text: "Path loss (dB)" } } }} />
            <Insight>
              path loss falls as the satellite rises: from {f(sweep.environments[env].path_loss_blend_db[0])} dB at 10° to {f(sweep.environments[env].path_loss_blend_db.at(-1))} dB at 90° ({env}).
              Part of this is distance (free-space curve), the rest is the clutter loss that disappears as the LoS probability rises.
            </Insight>
          </section>
          <section className="card">
            <h3>LoS probability vs elevation (Table 6.6.1-1)</h3>
            <Plot data={Object.entries(sweep.environments).map(([name, e]) => ({
              type: "scatter" as const, mode: "lines" as const, x: sweep.elevation_deg, y: e.los_probability.map((v) => v * 100), name, line: { color: ENV_COLORS[name], shape: "hv" as const },
            }))} layout={{ xaxis: { title: { text: "Elevation ε (°)" } }, yaxis: { title: { text: "LoS probability (%)" }, range: [0, 102] } }} />
            <Insight>cities block low satellites: a dense-urban user sees a clear path only {f(sweep.environments["Dense Urban"].los_probability[0] * 100, 0)}% of the time at 10° elevation, a suburban user {f(sweep.environments["Suburban"].los_probability[0] * 100, 0)}%. The steps are the 10° table rows.</Insight>
          </section>
          <section className="card">
            <h3>LoS vs NLoS path loss ({env})</h3>
            <Plot data={[
              { type: "scatter", mode: "lines", x: sweep.elevation_deg, y: sweep.environments[env].path_loss_los_db, name: "LoS (no clutter)", line: { color: "#16a34a" } },
              { type: "scatter", mode: "lines", x: sweep.elevation_deg, y: sweep.environments[env].path_loss_nlos_db, name: "NLoS (with clutter)", line: { color: "#dc2626" } },
              { type: "scatter", mode: "lines", x: sweep.elevation_deg, y: sweep.environments[env].path_loss_blend_db, name: "Expected (blend)", line: { color: "#2563eb", dash: "dash" } },
            ]} layout={{ xaxis: { title: { text: "Elevation ε (°)" } }, yaxis: { title: { text: "Path loss (dB)" } } }} />
            <Insight>the gap between the red and green curves is the clutter loss CL: {f(sweep.environments[env].clutter_loss_nlos_db[0])} dB at 10° falling to {f(sweep.environments[env].clutter_loss_nlos_db.at(-1))} dB at 90°.</Insight>
          </section>
          <section className="card">
            <h3>Link margin vs elevation: handheld vs VSAT</h3>
            <Plot data={[
              ...Object.entries(sweep.terminals).map(([name, t]) => ({
                type: "scatter" as const, mode: "lines" as const, x: sweep.elevation_deg, y: t.link_margin_db, name: `${name} (G/T ${f(t.g_over_t_db_k, 1)} dB/K)`,
              })),
            ]} layout={{
              xaxis: { title: { text: "Elevation ε (°)" } }, yaxis: { title: { text: "Link margin (dB)" } },
              shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: "#ef4444", dash: "dash" } }],
            }} />
            <Insight>above the red 0 dB line the link closes. The two curves differ by the G/T difference ({f(sweep.terminals.VSAT.g_over_t_db_k - sweep.terminals.Handheld.g_over_t_db_k, 1)} dB) plus small implementation-loss differences, which is why 3GPP studies handheld and VSAT terminals separately.</Insight>
          </section>
        </div>
      ) : <div className="loading">Loading elevation sweep…</div>}
    </div>
  );
}
