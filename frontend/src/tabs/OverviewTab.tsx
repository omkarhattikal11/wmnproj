import type { Scenario, Snapshot } from "../api";
import { Insight, f } from "../components/Theory";

export default function OverviewTab({ scenario, snap }: { scenario: Scenario; snap: Snapshot | null; goto?: (t: string) => void }) {
  const lb = snap?.link_budget;
  if (!snap) return <div className="loading">Loading scenario…</div>;
  if (!lb) return <div className="warn">No satellite is above the horizon at the target. Change the time offset or constellation.</div>;
  return (
    <div className="stack">
      <section className="card">
        <h2>Current scenario</h2>
        <p>
          A {scenario.terminal_type} terminal at ({f(scenario.target_lat, 2)}°, {f(scenario.target_lon, 2)}°) in a {scenario.environment.toLowerCase()} area
          is served by <b>{lb.serving_name}</b> at <b>{f(lb.elevation_deg)}°</b> elevation, {f(lb.slant_range_km, 0)} km away.
          At {scenario.freq_ghz} GHz the free-space loss alone is <b>{f(lb.fspl_db)} dB</b>; clutter and atmosphere add {f(lb.clutter_loss_applied_db + lb.atmospheric_total_db)} dB.
          The received SNR is <b>{f(lb.snr_db)} dB</b> against a required {scenario.required_snr_db} dB, a margin of <b>{f(lb.link_margin_db)} dB</b>,
          giving about <b>{f(lb.estimated_throughput_mbps)} Mbps</b> in {scenario.bandwidth_mhz} MHz.
        </p>
        <Insight tone={lb.link_margin_db >= 0 ? "good" : "bad"}>
          {lb.link_margin_db >= 0
            ? `the link closes with ${f(lb.link_margin_db)} dB to spare. Shadow fading still makes it fail ${f((1 - lb.coverage_prob_sf) * 100)}% of the time.`
            : `the link does not close: it is ${f(-lb.link_margin_db)} dB short. Increase EIRP or G/T, reduce bandwidth, or require a higher elevation.`}
        </Insight>
      </section>
    </div>
  );
}
