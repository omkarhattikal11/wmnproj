import { useMemo, useState } from "react";
import { CircleMarker, MapContainer, Polyline, Rectangle, TileLayer, Tooltip } from "react-leaflet";
import type { Num, Scenario, Snapshot } from "../api";
import Plot from "../components/Plot";
import { f } from "../components/Theory";

const METRICS = {
  "SNR (dB)": { key: "snr_db", min: -10, max: 30, unit: "dB" },
  "Link margin (dB)": { key: "link_margin_db", min: -15, max: 25, unit: "dB" },
  "Coverage prob. with shadowing (%)": { key: "coverage_prob_sf", min: 0, max: 100, unit: "%", scale: 100 },
  "Visible satellites": { key: "visible_count", min: 0, max: 6, unit: "sats" },
  "Throughput (Mbps)": { key: "throughput_mbps", min: 0, max: 200, unit: "Mbps" },
} as const;
type MetricName = keyof typeof METRICS;

// Red -> yellow -> green colour ramp
function color(v: number, lo: number, hi: number): string {
  const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
  const stops = [[215, 48, 39], [252, 141, 89], [254, 224, 139], [145, 207, 96], [26, 152, 80]];
  const x = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const w = x - i;
  const c = stops[i].map((a, k) => Math.round(a + (stops[i + 1][k] - a) * w));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

export default function MapTab({ scenario, snap, gridN, setGridN }: { scenario: Scenario; snap: Snapshot | null; gridN: number; setGridN: (n: number) => void }) {
  const [metric, setMetric] = useState<MetricName>("SNR (dB)");
  const [view, setView] = useState<"2D" | "3D">("2D");
  const [footprints, setFootprints] = useState(true);
  const m = METRICS[metric];

  const cells = useMemo(() => {
    if (!snap) return [];
    const { lats, lons } = snap.roi;
    const grid = snap.roi[m.key] as Num[][];
    const dl = lats.length > 1 ? (lats[1] - lats[0]) / 2 : 0.5;
    const dn = lons.length > 1 ? (lons[1] - lons[0]) / 2 : 0.5;
    const out: { b: [[number, number], [number, number]]; v: Num; lat: number; lon: number; el: Num; vis: Num }[] = [];
    lats.forEach((lat, i) => lons.forEach((lon, j) => {
      const raw = grid[i][j];
      out.push({
        b: [[lat - dl, lon - dn], [lat + dl, lon + dn]],
        v: raw === null ? null : raw * ("scale" in m ? m.scale : 1),
        lat, lon, el: snap.roi.best_elevation_deg[i][j], vis: snap.roi.visible_count[i][j],
      });
    }));
    return out;
  }, [snap, m]);

  if (!snap) return <div className="loading">Loading coverage…</div>;
  const center: [number, number] = [(scenario.lat_min + scenario.lat_max) / 2, (scenario.lon_min + scenario.lon_max) / 2];
  const eps = scenario.min_elevation_deg;

  return (
    <div className="stack">

      <section className="card">
        <div className="toolbar">
          <div className="seg">
            {(["2D", "3D"] as const).map((v) => <button key={v} className={view === v ? "active" : ""} onClick={() => setView(v)}>{v === "2D" ? "2D coverage map" : "3D globe"}</button>)}
          </div>
          {view === "2D" && (
            <>
              <select value={metric} onChange={(e) => setMetric(e.target.value as MetricName)}>
                {Object.keys(METRICS).map((k) => <option key={k}>{k}</option>)}
              </select>
              <label className="inline">Grid {gridN}×{gridN}
                <input type="range" min={8} max={24} step={2} value={gridN} onChange={(e) => setGridN(+e.target.value)} />
              </label>
            </>
          )}
          <label className="inline"><input type="checkbox" checked={footprints} onChange={(e) => setFootprints(e.target.checked)} /> Footprints</label>
        </div>

        {view === "2D" ? (
          <div className="map-wrap">
            <MapContainer key={`${center[0]}-${center[1]}`} center={center} zoom={4} style={{ height: 520 }} scrollWheelZoom>
              <TileLayer attribution="&copy; OpenStreetMap contributors" url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
              {cells.map((c, i) => (
                <Rectangle key={i} bounds={c.b} pathOptions={{ stroke: false, fillColor: c.v === null ? "#334155" : color(c.v, m.min, m.max), fillOpacity: c.v === null ? 0.25 : 0.55 }}>
                  <Tooltip>{`(${f(c.lat, 2)}°, ${f(c.lon, 2)}°) · ${metric}: ${c.v === null ? "no satellite" : f(c.v, 1)} · best el ${f(c.el)}° · ${c.vis ?? 0} visible`}</Tooltip>
                </Rectangle>
              ))}
              <Rectangle bounds={[[scenario.lat_min, scenario.lon_min], [scenario.lat_max, scenario.lon_max]]} pathOptions={{ color: "#0f172a", weight: 1.5, dashArray: "6 4", fill: false }} />
              {footprints && snap.map_satellites.flatMap((s, i) => s.footprint.map((seg, j) => (
                <Polyline key={`${i}-${j}`} positions={seg} pathOptions={{ color: "#0284c7", weight: 1.2, opacity: 0.6, dashArray: "4 4" }} />
              )))}
              {snap.map_satellites.map((s) => (
                <CircleMarker key={s.name} center={[s.lat, s.lon]} radius={4} pathOptions={{ color: "#fff", weight: 1, fillColor: "#0ea5e9", fillOpacity: 1 }}>
                  <Tooltip>{`${s.name} · ${f(s.alt_km, 0)} km`}</Tooltip>
                </CircleMarker>
              ))}
              <CircleMarker center={[scenario.target_lat, scenario.target_lon]} radius={8} pathOptions={{ color: "#7f1d1d", weight: 2, fillColor: "#ef4444", fillOpacity: 1 }}>
                <Tooltip permanent direction="top">Target terminal</Tooltip>
              </CircleMarker>
            </MapContainer>
            <div className="legend">
              <span>{m.min} {m.unit}</span>
              <div className="ramp" />
              <span>{m.max} {m.unit}</span>
              <span className="muted"> · dark cells: no satellite above ε<sub>min</sub></span>
            </div>
          </div>
        ) : (
          <Plot height={540} data={[
            { type: "scattergeo", lat: snap.all_satellites.map((s) => s.lat), lon: snap.all_satellites.map((s) => s.lon), mode: "markers", marker: { size: 4, color: "#38bdf8" }, name: "Satellites", text: snap.all_satellites.map((s) => s.name) },
            ...(footprints ? [{
              type: "scattergeo" as const, mode: "lines" as const, name: `Footprints (ε ≥ ${eps}°)`, line: { color: "rgba(2,132,199,0.6)", width: 1 },
              lat: snap.map_satellites.slice(0, 16).flatMap((s) => s.footprint.flatMap((seg) => [...seg.map((p) => p[0]), NaN])),
              lon: snap.map_satellites.slice(0, 16).flatMap((s) => s.footprint.flatMap((seg) => [...seg.map((p) => p[1]), NaN])),
            }] : []),
            { type: "scattergeo", lat: [scenario.target_lat], lon: [scenario.target_lon], mode: "markers", marker: { size: 11, color: "#ef4444", symbol: "diamond" }, name: "Target" },
          ]} layout={{
            margin: { l: 0, r: 0, t: 10, b: 0 },
            geo: {
              projection: { type: "orthographic", rotation: { lat: scenario.target_lat, lon: scenario.target_lon } },
              showland: true, landcolor: "#dbe4ee", showocean: true, oceancolor: "#eef5fb", showcountries: true, countrycolor: "#94a3b8", bgcolor: "rgba(0,0,0,0)",
            },
            legend: { orientation: "h", y: 0.02 },
          }} />
        )}
        <p className="muted">{snap.status} · {new Date(snap.timestamp_utc).toUTCString()}</p>
      </section>

      <section className="card">
        <h3>Satellites seen from the target ({f(scenario.target_lat, 2)}°, {f(scenario.target_lon, 2)}°)</h3>
        {snap.visible.length === 0 ? (
          <p className="muted">No satellite is above ε<sub>min</sub> = {eps}° right now{snap.best_below_mask ? `; the highest is at ${f(snap.best_below_mask.elevation_deg)}°` : ""}.</p>
        ) : (
          <table className="data">
            <thead><tr><th>Satellite</th><th>Elevation °</th><th>Azimuth °</th><th>Slant range km</th><th>Off-nadir °</th><th>Delay ms</th><th>Doppler kHz</th></tr></thead>
            <tbody>
              {snap.visible.map((v, i) => (
                <tr key={v.sat_id} className={i === 0 ? "hl" : ""}>
                  <td>{v.name}{i === 0 && " (serving)"}</td><td>{f(v.elevation_deg, 2)}</td><td>{f(v.azimuth_deg)}</td><td>{f(v.slant_range_km, 1)}</td>
                  <td>{f(v.off_nadir_deg, 2)}</td><td>{f(v.one_way_delay_ms, 2)}</td><td>{f(v.doppler_shift_khz, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <p className="muted">The serving satellite is the one with the highest elevation: it is the closest, so it has the lowest path loss and the highest LoS probability.</p>
      </section>
    </div>
  );
}
