import { useEffect, useMemo, useState } from "react";
import { api, DEFAULT_SCENARIO, Presets, Scenario, useApi } from "./api";
import Sidebar from "./components/Sidebar";
import { Kpi, f } from "./components/Theory";
import OverviewTab from "./tabs/OverviewTab";
import MapTab from "./tabs/MapTab";
import LinkBudgetTab from "./tabs/LinkBudgetTab";
import BppTab from "./tabs/BppTab";
import TimelineTab from "./tabs/TimelineTab";

const TABS = [
  ["overview", "🧭 Overview"],
  ["map", "🗺️ Coverage & Geometry"],
  ["link", "📡 Link Budget"],
  ["bpp", "📐 Stochastic Geometry"],
  ["timeline", "⏱️ Pass Timeline"],
] as const;
type TabId = (typeof TABS)[number][0];

export default function App() {
  const [scenario, setScenario] = useState<Scenario>(DEFAULT_SCENARIO);
  const [roiName, setRoiName] = useState("India (Bengaluru Target)");
  const [presets, setPresets] = useState<Presets | null>(null);
  const [tab, setTab] = useState<TabId>("overview");
  const [gridN, setGridN] = useState(16);

  useEffect(() => { api.presets().then(setPresets).catch(() => setPresets(null)); }, []);

  const set = (patch: Partial<Scenario>) => setScenario((s) => ({ ...s, ...patch }));
  const key = useMemo(() => JSON.stringify(scenario), [scenario]);
  const snap = useApi((sig) => api.snapshot(scenario, gridN, sig), key + gridN);
  const sweep = useApi((sig) => api.sweep(scenario, sig), key, tab === "link");

  const lb = snap.data?.link_budget;
  const srv = snap.data?.visible[0];
  const closes = lb ? lb.link_margin_db >= 0 && lb.serving_visible : false;

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <h1>🛰️ NTN RF Planner – Satellite Coverage Studio</h1>
          <p>3GPP TR 38.811 channel & link budget · Stochastic-geometry coverage & rate</p>
        </div>
        <div className={`status ${snap.loading ? "busy" : ""}`}>
          {snap.loading ? "Computing…" : snap.error ? "Backend error" : "Up to date"}
        </div>
      </header>

      <div className="layout">
        <Sidebar s={scenario} set={set} presets={presets} roiName={roiName} setRoiName={setRoiName} />

        <main className="content">
          {snap.error && <div className="error">Backend error: {snap.error}. Is the API running on port 8000?</div>}
          {snap.data?.warning && <div className="warn">{snap.data.warning}</div>}

          <div className="kpis">
            <Kpi
              label="Serving satellite"
              value={srv ? `${f(srv.elevation_deg)}° elevation` : snap.data?.best_below_mask ? "None above ε_min" : "—"}
              sub={srv ? `${srv.name} · ${snap.data?.visible.length} visible` : snap.data?.best_below_mask ? `best ${f(snap.data.best_below_mask.elevation_deg)}° < ${scenario.min_elevation_deg}°` : undefined}
              tone={srv ? undefined : "bad"}
            />
            <Kpi label="Slant range · delay" value={srv ? `${f(srv.slant_range_km, 0)} km` : "—"} sub={srv ? `${f(srv.one_way_delay_ms, 2)} ms one-way` : undefined} />
            <Kpi
              label="Downlink SNR · margin"
              value={lb && srv ? `${f(lb.snr_db)} dB` : "—"}
              sub={lb && srv ? `${lb.link_margin_db >= 0 ? "+" : ""}${f(lb.link_margin_db)} dB margin` : undefined}
              tone={lb && srv ? (closes ? "good" : "bad") : undefined}
            />
            <Kpi label="Throughput · region covered" value={lb && srv ? `${f(lb.estimated_throughput_mbps)} Mbps` : "0 Mbps"} sub={snap.data ? `${f(snap.data.roi.area_coverage_pct)}% of region closes the link` : undefined} />
            <Kpi label="Coverage probability P_c" value={snap.data ? `${f(snap.data.bpp_pc_at_required_snr * 100)}%` : "—"} sub={`P(SINR > ${scenario.required_snr_db} dB), random constellation`} />
          </div>

          <nav className="tabs">
            {TABS.map(([id, label]) => (
              <button key={id} className={tab === id ? "active" : ""} onClick={() => setTab(id)}>{label}</button>
            ))}
          </nav>

          <div className="tab-body">
            {tab === "overview" && <OverviewTab scenario={scenario} snap={snap.data} goto={(t) => setTab(t as TabId)} />}
            {tab === "map" && <MapTab scenario={scenario} snap={snap.data} gridN={gridN} setGridN={setGridN} />}
            {tab === "link" && <LinkBudgetTab scenario={scenario} snap={snap.data} sweep={sweep.data} presets={presets} />}
            {tab === "bpp" && <BppTab scenario={scenario} />}
            {tab === "timeline" && <TimelineTab scenario={scenario} />}
          </div>
        </main>
      </div>
    </div>
  );
}
