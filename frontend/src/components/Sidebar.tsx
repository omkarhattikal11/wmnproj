import { ReactNode } from "react";
import type { Presets, Scenario } from "../api";

type Props = {
  s: Scenario;
  set: (patch: Partial<Scenario>) => void;
  presets: Presets | null;
  roiName: string;
  setRoiName: (n: string) => void;
};

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="field" title={hint}>
      <span className="field-label">{label}{hint && <span className="hint">ⓘ</span>}</span>
      {children}
    </label>
  );
}

function Num({ value, onChange, min, max, step }: { value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number }) {
  return (
    <input
      type="number"
      value={Number.isFinite(value) ? value : ""}
      min={min}
      max={max}
      step={step}
      onChange={(e) => {
        const v = parseFloat(e.target.value);
        if (Number.isFinite(v)) onChange(v);
      }}
    />
  );
}

function Select<T extends string>({ value, options, onChange }: { value: T; options: readonly T[]; onChange: (v: T) => void }) {
  return (
    <select value={value} onChange={(e) => onChange(e.target.value as T)}>
      {options.map((o) => <option key={o} value={o}>{o}</option>)}
    </select>
  );
}

export default function Sidebar({ s, set, presets, roiName, setRoiName }: Props) {
  const constNames = presets ? Object.keys(presets.constellations) : [s.preset];
  const roiNames = presets ? [...Object.keys(presets.rois), "Custom"] : [roiName];

  const applyConstellation = (name: string) => {
    const p = presets?.constellations[name];
    if (!p) return set({ preset: name });
    set({
      preset: name, altitude_km: p.altitude_km, inclination_deg: p.inclination_deg, num_planes: p.num_planes,
      sats_per_plane: p.sats_per_plane, eirp_dbw: p.eirp_dbw, beamwidth_deg: p.beamwidth_deg,
      min_elevation_deg: p.min_elevation_deg, band: p.default_band, freq_ghz: p.default_freq_ghz,
      bandwidth_mhz: p.default_bandwidth_mhz,
    });
  };
  const applyRoi = (name: string) => {
    setRoiName(name);
    const r = presets?.rois[name];
    if (r) set({ lat_min: r.lat_min, lat_max: r.lat_max, lon_min: r.lon_min, lon_max: r.lon_max, target_lat: r.target_lat, target_lon: r.target_lon });
  };
  const applyTerminal = (t: Scenario["terminal_type"]) => {
    const p = presets?.terminals[t];
    set({ terminal_type: t, terminal_g_over_t_db_k: p ? p.g_over_t_db_k : s.terminal_g_over_t_db_k });
  };

  return (
    <aside className="sidebar">
      <h3>1 · Constellation & orbit</h3>
      <Field label="Constellation preset" hint="Fills in altitude, planes, EIRP, band and minimum elevation for a typical system.">
        <Select value={s.preset} options={constNames} onChange={applyConstellation} />
      </Field>
      <Field label="Orbit data source" hint="Walker: ideal circular orbits from your numbers. Bundled TLE: synthetic offline presets (-SIM). Live CelesTrak: real satellites (needs internet).">
        <Select value={s.source_mode} options={["Walker Parametric", "Bundled TLE", "Live CelesTrak"] as const} onChange={(v) => set({ source_mode: v })} />
      </Field>
      <div className="grid2">
        <Field label="Altitude h (km)"><Num value={s.altitude_km} min={200} max={40000} step={50} onChange={(v) => set({ altitude_km: v })} /></Field>
        <Field label="Inclination (°)"><Num value={s.inclination_deg} min={0} max={180} step={0.5} onChange={(v) => set({ inclination_deg: v })} /></Field>
        <Field label="Planes P"><Num value={s.num_planes} min={1} max={72} onChange={(v) => set({ num_planes: Math.round(v) })} /></Field>
        <Field label="Sats / plane"><Num value={s.sats_per_plane} min={1} max={72} onChange={(v) => set({ sats_per_plane: Math.round(v) })} /></Field>
      </div>
      <Field label={`Min elevation ε_min: ${s.min_elevation_deg}°`} hint="A satellite is usable only above this angle; lower satellites are blocked by terrain and buildings.">
        <input type="range" min={0} max={60} step={1} value={s.min_elevation_deg} onChange={(e) => set({ min_elevation_deg: +e.target.value })} />
      </Field>
      <Field label={`Time offset: ${s.time_offset_min} min`} hint="Moves the satellites in time from the reference epoch 12 Dec 2026 12:00 UTC.">
        <input type="range" min={-60} max={60} step={1} value={s.time_offset_min} onChange={(e) => set({ time_offset_min: +e.target.value })} />
      </Field>

      <h3>2 · RF payload</h3>
      <Field label="Band" hint="Selects which TR 38.811 tables are used (S-band ≈ 2 GHz, Ka-band ≈ 20 GHz).">
        <Select value={s.band} options={["S-band", "Ka-band"] as const} onChange={(v) => set({ band: v, freq_ghz: v === "S-band" ? 2 : 20 })} />
      </Field>
      <div className="grid2">
        <Field label="Frequency (GHz)"><Num value={s.freq_ghz} min={1} max={50} step={0.5} onChange={(v) => set({ freq_ghz: v })} /></Field>
        <Field label="Bandwidth (MHz)"><Num value={s.bandwidth_mhz} min={0.1} max={500} step={1} onChange={(v) => set({ bandwidth_mhz: v })} /></Field>
        <Field label="EIRP (dBW)" hint="Satellite transmit power plus antenna gain toward the user."><Num value={s.eirp_dbw} min={-10} max={90} step={1} onChange={(v) => set({ eirp_dbw: v })} /></Field>
        <Field label="Beamwidth (°)"><Num value={s.beamwidth_deg} min={0.5} max={120} step={1} onChange={(v) => set({ beamwidth_deg: v })} /></Field>
      </div>
      <Field label={`Frequency reuse K: ${s.reuse_factor}`} hint="Number of orthogonal channels. Used by the stochastic-geometry interference model.">
        <input type="range" min={1} max={32} value={s.reuse_factor} onChange={(e) => set({ reuse_factor: +e.target.value })} />
      </Field>
      <Field label="Beam pointing" hint="Steered: beam centre on the user (no roll-off). Fixed nadir: user sees off-axis antenna loss 12(θ/θ3dB)².">
        <Select value={s.steered_beam ? "Steered spot beam" : "Fixed nadir beam"} options={["Steered spot beam", "Fixed nadir beam"] as const} onChange={(v) => set({ steered_beam: v === "Steered spot beam" })} />
      </Field>

      <h3>3 · Terminal & channel</h3>
      <div className="grid2">
        <Field label="Terminal"><Select value={s.terminal_type} options={["Handheld", "VSAT"] as const} onChange={applyTerminal} /></Field>
        <Field label="G/T (dB/K)" hint="Receiver figure of merit: antenna gain divided by system noise temperature."><Num value={s.terminal_g_over_t_db_k} min={-50} max={40} step={0.5} onChange={(v) => set({ terminal_g_over_t_db_k: v })} /></Field>
        <Field label="Environment"><Select value={s.environment} options={["Dense Urban", "Urban", "Suburban", "Rural"] as const} onChange={(v) => set({ environment: v })} /></Field>
        <Field label="Required SNR (dB)"><Num value={s.required_snr_db} min={-15} max={30} step={0.5} onChange={(v) => set({ required_snr_db: v })} /></Field>
        <Field label="Rain exceed. p (%)" hint="ITU-R P.618: rain attenuation exceeded p% of the time."><Num value={s.rain_unavailability_pct} min={0.01} max={20} step={0.25} onChange={(v) => set({ rain_unavailability_pct: v })} /></Field>
      </div>
      <Field label="Link state" hint="Blend: clutter loss weighted by the LoS probability. Force LoS/NLoS: assume a clear or blocked path.">
        <Select value={s.channel_condition} options={["Expected (LoS/NLoS Blend)", "Force LoS", "Force NLoS"] as const} onChange={(v) => set({ channel_condition: v })} />
      </Field>

      <h3>4 · Region of interest</h3>
      <Field label="Region preset"><Select value={roiName} options={roiNames} onChange={applyRoi} /></Field>
      <div className="grid2">
        <Field label="Target lat (°)"><Num value={s.target_lat} min={-85} max={85} step={0.5} onChange={(v) => { setRoiName("Custom"); set({ target_lat: v }); }} /></Field>
        <Field label="Target lon (°)"><Num value={s.target_lon} min={-180} max={180} step={0.5} onChange={(v) => { setRoiName("Custom"); set({ target_lon: v }); }} /></Field>
        <Field label="Lat min"><Num value={s.lat_min} min={-85} max={85} onChange={(v) => { setRoiName("Custom"); set({ lat_min: v }); }} /></Field>
        <Field label="Lat max"><Num value={s.lat_max} min={-85} max={85} onChange={(v) => { setRoiName("Custom"); set({ lat_max: v }); }} /></Field>
        <Field label="Lon min"><Num value={s.lon_min} min={-180} max={180} onChange={(v) => { setRoiName("Custom"); set({ lon_min: v }); }} /></Field>
        <Field label="Lon max"><Num value={s.lon_max} min={-180} max={180} onChange={(v) => { setRoiName("Custom"); set({ lon_max: v }); }} /></Field>
      </div>
    </aside>
  );
}
