export type TravelerProfile =
  | "CASUAL_TOURIST"
  | "HIGH_ALTITUDE_TREKKER"
  | "EMERGENCY_TRANSPORT"
  | "CUSTOM";

export type VerdictEnum = "SAFE" | "CAUTION" | "HAZARDOUS" | "DATA_INSUFFICIENT";
export type PassStatus = "OPEN" | "RESTRICTED" | "CLOSED";
export type RiskLevel = "LOW" | "MODERATE" | "HIGH" | "EXTREME";

export interface TerrainObservation {
  forest_fraction: number;
  snow_ice_fraction: number;
  water_fraction: number;
  urban_fraction: number;
  barren_fraction: number;
  cloud_fraction: number;
  mean_entropy: number;
  p95_entropy: number;
  slope_steepness_deg: number;
}

export interface WeatherConditions {
  temperature_c: number;
  wind_speed_kmh: number;
  precipitation_rate_mmh: number;
  visibility_m: number;
  blizzard_warning: boolean;
  avalanche_risk: RiskLevel;
}

export interface RoadStatusReport {
  pass_status: PassStatus;
  active_landslide: boolean;
  surface_ice: boolean;
  trail_viable: boolean;
}

export interface ClimateAnomalyAlert {
  taxonomy_key: string;
  variable_name: string;
  observed_value: number;
  baseline_mean: number;
  baseline_std: number;
  z_score?: number | null;
  surge_ratio?: number | null;
  severity: string;
  narrative: string;
}

export interface SuitabilityDiagnostic {
  raw_score: number;
  uncertainty_deduction: number;
  cloud_deduction: number;
  acute_clamp_applied: boolean;
  acute_clamp_reasons: string[];
  sensitivity_gradients: Record<string, number>;
  tipping_point_margins: Record<string, Record<string, number>>;
  sub_reasons: Record<string, string[]>;
}

export interface SuitabilityResult {
  final_score: number;
  verdict: VerdictEnum;
  traveler_profile: TravelerProfile;
  criteria_weights: Record<string, number>;
  sub_scores: Record<string, number>;
  diagnostics: SuitabilityDiagnostic;
  anomaly_alerts: ClimateAnomalyAlert[];
  data_provenance: Record<string, string>;
  narrative_advisory: string;
}

export interface RegionMetadata {
  region_id: string;
  name: string;
  elevation_m: number;
  center: { lat: number; lon: number };
  bbox_wgs84: [number, number, number, number];
  description: string;
}

export interface SceneAcquisition {
  scene_id: string;
  filename: string;
  asset_type?: string;
  year: number;
  month: number;
  acquisition_date: string;
  date_provenance: string;
  bands: number;
  crs: string;
  bbox_wgs84: [number, number, number, number];
  has_udm2: boolean;
  is_duplicate: boolean;
  exclude_from_splits: boolean;
}

export interface StudyRegionMetadata {
  region_id: string;
  name: string;
  state: string;
  elevation_m: number;
  center: { lat: number; lon: number };
  bbox_wgs84: [number, number, number, number];
  scene_count: number;
  has_climate_baseline: boolean;
  scenes: SceneAcquisition[];
}

export interface MonthlyClimateProfile {
  region_id: string;
  month: number;
  month_name: string;
  temp_mean_c: number;
  temp_std_c: number;
  temp_min_c: number;
  temp_max_c: number;
  precip_mean_mm: number;
  precip_std_mm: number;
  snow_likelihood_pct: number;
  wind_mean_kmh: number;
  wind_std_kmh: number;
  seasonal_norm_score: number;
}

export interface TileMetadata {
  region_id: string;
  min_zoom: number;
  max_zoom: number;
  bounds_wgs84: {
    west: number;
    south: number;
    east: number;
    north: number;
  };
  tile_size: number;
  tiles_available: boolean;
  uncertainty_available: boolean;
  color_palette: Record<string, { label: string; hex: string }>;
}

export interface PlanetScopeSceneMetadata {
  scene_id: string;
  region_id: string;
  acquisition_date: string;
  sensor_type: string;
  bands: number;
  resolution_m: number;
  imagery_available: boolean;
  has_udm2: boolean;
  source_provenance: string;
  license_notice: string;
}

export interface AssistantQueryRequest {
  query: string;
  region_id: string;
  study_region_id?: string | null;
  month: number;
  traveler_profile: TravelerProfile;
  terrain?: Partial<TerrainObservation> | null;
  weather?: Partial<WeatherConditions> | null;
  road?: Partial<RoadStatusReport> | null;
}

export interface ToolCallTrace {
  tool_name: string;
  arguments: Record<string, unknown>;
  provenance: string;
}

export interface AssistantQueryResponse {
  answer: string;
  safety_refusal: boolean;
  refusal_reason?: string | null;
  tool_calls_used: ToolCallTrace[];
  provenance: Record<string, string>;
  verdict?: string | null;
  final_score?: number | null;
}

export interface TerrainModelInfo {
  model_id: string;
  name: string;
  checkpoint_path: string;
  available: boolean;
  experimental: boolean;
  benchmark_note: string;
}

export interface TerrainClassStat {
  class_id: number;
  class_name: string;
  pixel_count: number;
  percentage: number;
  area_km2: number;
  color_hex: string;
}

export type InferenceScope = "quick_preview" | "selected_area" | "full_scene";

export interface TerrainPreflightResponse {
  scene_id: string;
  scope: InferenceScope;
  raster_width: number;
  raster_height: number;
  effective_width: number;
  effective_height: number;
  bands: number;
  estimated_windows: number;
  estimated_memmap_mb: number;
  free_ram_gb: number;
  free_disk_gb: number;
  gpu_name: string;
  gpu_vram_gb: number;
  feasible: boolean;
  warnings: string[];
  blocking_reason?: string | null;
}

export interface TerrainAnalyticsSummary {
  result_key: string;
  region_id: string;
  scene_id: string;
  acquisition_date: string;
  sensor_type: string;
  spectral_mode: string;
  scope: InferenceScope;
  aoi_dims: string;
  aoi_bounds_wgs84?: [number, number, number, number] | null;
  full_scene_bounds_wgs84?: [number, number, number, number] | null;
  aoi_coverage_of_scene_pct?: number | null;
  model_id: string;
  model_fingerprint: string;
  inference_config: Record<string, unknown>;
  experimental_label: string;
  diagnostic_warning?: string | null;
  total_valid_pixels: number;
  valid_coverage_pct: number;
  entropy_available: boolean;
  mean_entropy: number | null;
  snow_ice_pct: number;
  cloud_pct: number;
  uncertain_pct: number;
  udm2_available: boolean;
  udm2_snow_pct?: number | null;
  udm2_cloud_pct?: number | null;
  udm2_shadow_pct?: number | null;
  udm2_haze_pct?: number | null;
  udm2_disagreement_pct?: number | null;
  spectral_diagnostics?: Record<string, number> | null;
  elapsed_seconds: number;
  peak_vram_mb: number;
  abstention_config?: Record<string, unknown>;
  class_stats: TerrainClassStat[];
  raw_class_stats: TerrainClassStat[];
  classified_cog_path: string;
  uncertainty_cog_path: string;
  geojson_path: string;
}

export interface TerrainJobStatus {
  job_id: string;
  status: string;
  stage: string;
  completed_windows: number;
  total_windows: number;
  progress_pct: number;
  elapsed_seconds: number;
  eta_seconds?: number | null;
  peak_vram_mb: number;
  message: string;
  region_id: string;
  scene_id: string;
  model_id: string;
  scope: InferenceScope;
  analytics?: TerrainAnalyticsSummary | null;
  error?: string | null;
}

export interface HealthStatus {
  status: string;
  version: string;
  uptime_seconds: number;
  device: string;
  engines: Record<string, string>;
  tile_cache_path: string;
}

export interface EvaluateSuitabilityRequest {
  region_id: string;
  month: number;
  traveler_profile: TravelerProfile;
  terrain?: Partial<TerrainObservation> | null;
  weather?: Partial<WeatherConditions> | null;
  road?: Partial<RoadStatusReport> | null;
}

export interface ProfileWeight {
  profile: TravelerProfile;
  description: string;
  weights: Record<string, number>;
  consistency_ratio: number;
}

export interface ErrorDetail {
  type: string;
  title: string;
  status: number;
  detail: string;
  instance: string;
  code: string;
}
