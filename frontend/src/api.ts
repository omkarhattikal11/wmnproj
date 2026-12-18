// Typed client for the FastAPI backend (see api/main.py).
import { useEffect, useRef, useState } from "react";

export type Scenario = {
  preset: string;
  source_mode: "Walker Parametric" | "Bundled TLE" | "Live CelesTrak";
  altitude_km: number;
  inclination_deg: number;
  num_planes: number;
  sats_per_plane: number;
  min_elevation_deg: number;
  time_offset_min: number;
  band: "S-band" | "Ka-band";
  freq_ghz: number;
  bandwidth_mhz: number;
  eirp_dbw: number;
  beamwidth_deg: number;
  reuse_factor: number;
  steered_beam: boolean;
  terminal_type: "Handheld" | "VSAT";
  terminal_g_over_t_db_k: number;
  environment: "Dense Urban" | "Urban" | "Suburban" | "Rural";
  required_snr_db: number;
  rain_unavailability_pct: number;
  channel_condition: "Expected (LoS/NLoS Blend)" | "Force LoS" | "Force NLoS";
  target_lat: number;
  target_lon: number;
  lat_min: number;
  lat_max: number;
  lon_min: number;
  lon_max: number;
};

export const DEFAULT_SCENARIO: Scenario = {
  preset: "LEO - Starlink Shell (550 km)",
  source_mode: "Walker Parametric",
  altitude_km: 550,
  inclination_deg: 53.2,
  num_planes: 24,
  sats_per_plane: 22,
  min_elevation_deg: 25,
  time_offset_min: 0,
  band: "Ka-band",
  freq_ghz: 20,
  bandwidth_mhz: 30,
  eirp_dbw: 34,
  beamwidth_deg: 45,
  reuse_factor: 4,
  steered_beam: true,
  terminal_type: "VSAT",
  terminal_g_over_t_db_k: 15.9,
  environment: "Suburban",
  required_snr_db: 3,
  rain_unavailability_pct: 1,
  channel_condition: "Expected (LoS/NLoS Blend)",
  target_lat: 12.9716,
  target_lon: 77.5946,
  lat_min: 6,
  lat_max: 36,
  lon_min: 68,
  lon_max: 97,
};

export type Num = number | null;

export type LinkBudget = {
  elevation_deg: number;
  slant_range_km: number;
  off_nadir_deg: number;
  eirp_dbw: number;
  beam_rolloff_loss_db: number;
  effective_eirp_dbw: number;
  fspl_db: number;
  los_probability: number;
  clutter_loss_nlos_db: number;
  clutter_loss_applied_db: number;
  sigma_sf_los_db: number;
  sigma_sf_nlos_db: number;
  sigma_sf_applied_db: number;
  gas_loss_db: number;
  cloud_loss_db: number;
  rain_loss_db: number;
  scintillation_loss_db: number;
  atmospheric_total_db: number;
  total_path_loss_los_db: number;
  total_path_loss_nlos_db: number;
  total_path_loss_db: number;
  terminal_g_over_t_db_k: number;
  impl_pol_loss_db: number;
  c_over_n0_db_hz: number;
  bandwidth_mhz: number;
  snr_los_db: number;
  snr_nlos_db: number;
  snr_db: number;
  required_snr_db: number;
  link_margin_db: number;
  coverage_prob_sf: number;
  spectral_efficiency_bps_hz: number;
  estimated_throughput_mbps: number;
  shannon_capacity_mbps: number;
  noise_bandwidth_db_hz: number;
  k_boltzmann_dbw_k_hz: number;
  table_band: string;
  table_row_index: number;
  table_row_elevation_deg: number;
  wavelength_m: number;
  serving_name: string | null;
  serving_visible: boolean;
};

export type SatVis = {
  sat_id: string;
  name: string;
  sub_lat_deg: number;
  sub_lon_deg: number;
  alt_km: number;
  elevation_deg: number;
  azimuth_deg: number;
  slant_range_km: number;
  off_nadir_deg: number;
  one_way_delay_ms: number;
  doppler_shift_khz: number;
  is_visible: boolean;
};

export type Snapshot = {
  status: string;
  warning: string | null;
  timestamp_utc: string;
  geometry: {
    earth_central_angle_deg: number;
    footprint_radius_km: number;
    footprint_area_km2: number;
    max_slant_range_km: number;
    max_off_nadir_deg: number;
    orbital_period_min: number;
    orbital_speed_km_s: number;
    total_satellites: number;
  };
  map_satellites: { name: string; lat: number; lon: number; alt_km: number; footprint: [number, number][][] }[];
  all_satellites: { name: string; lat: number; lon: number; alt_km: number }[];
  visible: SatVis[];
  best_below_mask: SatVis | null;
  link_budget: LinkBudget | null;
  roi: {
    lats: number[];
    lons: number[];
    snr_db: Num[][];
    link_margin_db: Num[][];
    coverage_prob_sf: Num[][];
    visible_count: Num[][];
    throughput_mbps: Num[][];
    best_elevation_deg: Num[][];
    area_coverage_pct: number;
    mean_snr_db: Num;
    mean_visible_sats: number;
    mean_throughput_mbps: number;
  };
  bpp_pc_at_required_snr: number;
};

export type ChannelSweep = {
  elevation_deg: number[];
  slant_range_km: number[];
  fspl_db: number[];
  atmospheric_db: number[];
  environments: Record<string, {
    los_probability: number[];
    clutter_loss_nlos_db: number[];
    path_loss_blend_db: number[];
    path_loss_los_db: number[];
    path_loss_nlos_db: number[];
  }>;
  terminals: Record<string, { g_over_t_db_k: number; link_margin_db: number[] }>;
  active_snr_db: number[];
  active_coverage_prob_sf: number[];
};

export type BppRequest = {
  mode: "benchmark" | "scenario";
  num_satellites: number;
  altitude_km: number;
  num_channels: number;
  walker_planes: number;
  alpha: number;
  fading: "Rayleigh" | "Non-fading";
  mc_trials: number;
  fit_neff: boolean;
};

export type BppAnalysis = {
  params: {
    altitude_km: number; num_satellites: number; num_channels: number; alpha: number; fading: string;
    min_elevation_deg: number; ps_dbw: number; pi_dbw: number; noise_dbw: number;
  };
  geometry: {
    r_min_km: number; r_max_km: number; r_antipode_km: number; visible_cap_fraction: number;
    expected_visible_sats: number; p_no_satellite: number; co_channel_interferers: number;
    p_interferer_visible_at_median_r0: Num; median_serving_distance_km: Num;
    snr_at_r_min_db: number; snr_at_median_r0_db: Num;
  };
  thresholds_db: number[];
  pc_analytical: number[];
  thresholds_mc_db: number[];
  pc_monte_carlo: number[];
  rate_analytical: number;
  rate_monte_carlo: number;
  pc_at_0db: number;
  distance: { r_km: number[]; pdf: number[]; mc_samples_km: number[] };
  neff: null | {
    n_eff: number; n_actual: number; walker_planes: number; walker_sats_per_plane: number;
    inclination_deg: number; user_lat_deg: number; pc_walker: number[]; pc_fitted: number[];
  };
};

export type BppSweeps = {
  k_values: number[];
  rate_vs_k: number[];
  best_k: number;
  altitudes_km: number[];
  altitude_curves: { n: number; pc: number[]; best_altitude_km: number; best_pc: number }[];
  n_values: number[];
  pc_vs_n: number[];
  best_n: number;
  best_pc_vs_n: number;
  altitude_km: number;
  num_channels: number;
};

export type Timeline = {
  timestamps_utc: string[];
  elapsed_min: number[];
  serving_sat_names: string[];
  elevation_deg: Num[];
  slant_range_km: Num[];
  one_way_delay_ms: Num[];
  doppler_shift_khz: Num[];
  doppler_rate_hz_s: Num[];
  total_path_loss_db: Num[];
  snr_db: Num[];
  link_margin_db: Num[];
  visible_count: number[];
  passes: {
    sat_name: string; start_utc: string; end_utc: string; duration_min: number;
    max_elevation_deg: number; min_slant_range_km: number; peak_abs_doppler_khz: number;
  }[];
  serving_changes: number;
  availability_pct: number;
  warning: string | null;
};


export type Presets = {
  constellations: Record<string, {
    name: string; orbit_type: string; altitude_km: number; inclination_deg: number; num_planes: number;
    sats_per_plane: number; eirp_dbw: number; beamwidth_deg: number; min_elevation_deg: number;
    default_band: "S-band" | "Ka-band"; default_freq_ghz: number; default_bandwidth_mhz: number;
  }>;
  rois: Record<string, {
    name: string; lat_min: number; lat_max: number; lon_min: number; lon_max: number; target_lat: number; target_lon: number;
  }>;
  terminals: Record<string, {
    antenna_gain_dbi: number; noise_figure_db: number; antenna_temp_k: number; g_over_t_db_k: number;
    implementation_loss_db: number; polarization_loss_db: number;
  }>;
  tr38811: {
    reference_elevations_deg: number[];
    tables: Record<string, {
      los_probability_pct: number[];
      bands: Record<string, { los_sigma_sf: number[]; nlos_sigma_sf: number[]; nlos_cl: number[] }>;
    }>;
    tropo_scintillation_db: number[];
  };
};

async function call<T>(method: "GET" | "POST", url: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    signal,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status}: ${txt.slice(0, 300)}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  presets: () => call<Presets>("GET", "/api/presets"),
  snapshot: (scenario: Scenario, grid_n: number, s?: AbortSignal) =>
    call<Snapshot>("POST", "/api/snapshot", { scenario, grid_n }, s),
  sweep: (scenario: Scenario, s?: AbortSignal) => call<ChannelSweep>("POST", "/api/channel/elevation-sweep", scenario, s),
  bpp: (scenario: Scenario, req: BppRequest, s?: AbortSignal) =>
    call<BppAnalysis>("POST", "/api/bpp/analysis", { scenario, ...req }, s),
  bppSweeps: (scenario: Scenario, req: BppRequest, s?: AbortSignal) =>
    call<BppSweeps>("POST", "/api/bpp/sweeps", { scenario, ...req }, s),
  timeline: (scenario: Scenario, duration_min: number, step_s: number, s?: AbortSignal) =>
    call<Timeline>("POST", "/api/timeline", { scenario, duration_min, step_s }, s),
  async download(kind: "matlab" | "stk" | "csv", scenario: Scenario) {
    const res = await fetch(`/api/export/${kind}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(scenario),
    });
    const blob = await res.blob();
    const name = /filename="([^"]+)"/.exec(res.headers.get("Content-Disposition") ?? "")?.[1] ?? `export.${kind}`;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    URL.revokeObjectURL(a.href);
  },
};

/** Fetch data whenever `key` changes (debounced), cancelling stale requests. */
export function useApi<T>(fn: (signal: AbortSignal) => Promise<T>, key: string, enabled = true, delayMs = 350) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const fnRef = useRef(fn);
  fnRef.current = fn;

  useEffect(() => {
    if (!enabled) return;
    const ctrl = new AbortController();
    setLoading(true);
    const t = setTimeout(() => {
      fnRef.current(ctrl.signal)
        .then((d) => { setData(d); setError(null); })
        .catch((e: Error) => { if (e.name !== "AbortError") setError(e.message); })
        .finally(() => { if (!ctrl.signal.aborted) setLoading(false); });
    }, delayMs);
    return () => { clearTimeout(t); ctrl.abort(); };
  }, [key, enabled, delayMs]);

  return { data, error, loading };
}
