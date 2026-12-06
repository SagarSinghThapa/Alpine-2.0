import { create } from "zustand";
import type { GpsBreadcrumb } from "./offline_gps";
import type {
  RoadStatusReport,
  TerrainObservation,
  TravelerProfile,
  WeatherConditions,
} from "./types";

export type SimulationPreset =
  | "pristine_summer"
  | "mid_winter_blizzard"
  | "unseasonal_july_freeze"
  | "dense_cloud_obscuration"
  | "closed_pass_emergency";

export type BasemapStyle = "satellite" | "streets" | "terrain";

export interface AlpineState {
  // Satellite Study Region (Phase 1 canonical registry: Manali, Munsyari, Darjeeling, Ooty)
  studyRegionId: string;
  selectedSceneId: string | null;
  activeResultKey: string | null;
  activeAoiBounds: [number, number, number, number] | null;

  // AHP Travel Corridor (Phase 10 baselines: Manali, Solang_Valley, Rohtang_Pass, Leh_Manali_Corridor)
  regionId: string;
  month: number;
  profile: TravelerProfile;

  // Map & UI controls
  basemap: BasemapStyle;
  tileOpacity: number;
  showPlanetScope: boolean;
  showUdm2: boolean;
  showClassified: boolean;
  showUncertainty: boolean;
  showVectors: boolean;
  sidebarCollapsed: boolean;
  simulationDrawerOpen: boolean;

  // Offline GPS Breadcrumbs
  gpsPoints: GpsBreadcrumb[];

  // Scenario simulation overrides
  activePreset: SimulationPreset | null;
  terrainOverride: Partial<TerrainObservation> | null;
  weatherOverride: Partial<WeatherConditions> | null;
  roadOverride: Partial<RoadStatusReport> | null;

  setStudyRegion: (studyRegionId: string) => void;
  setSelectedScene: (sceneId: string | null) => void;
  setActiveResultKey: (resultKey: string | null) => void;
  setActiveAoiBounds: (bounds: [number, number, number, number] | null) => void;
  setRegion: (regionId: string) => void;
  setMonth: (month: number) => void;
  setProfile: (profile: TravelerProfile) => void;
  setBasemap: (basemap: BasemapStyle) => void;
  setTileOpacity: (opacity: number) => void;
  togglePlanetScope: () => void;
  toggleUdm2: () => void;
  toggleClassified: () => void;
  toggleUncertainty: () => void;
  toggleVectors: () => void;
  toggleSidebar: () => void;
  setSimulationDrawer: (open: boolean) => void;
  setGpsPoints: (points: GpsBreadcrumb[]) => void;
  addGpsPoint: (point: GpsBreadcrumb) => void;
  clearGpsPoints: () => void;
  setTelemetryOverrides: (overrides: {
    terrain?: Partial<TerrainObservation> | null;
    weather?: Partial<WeatherConditions> | null;
    road?: Partial<RoadStatusReport> | null;
  }) => void;
  applyPreset: (presetName: SimulationPreset) => void;
  resetOverrides: () => void;
}

export const useAlpineStore = create<AlpineState>((set) => ({
  studyRegionId: "Manali",
  selectedSceneId: null,
  activeResultKey: null,
  activeAoiBounds: null,
  regionId: "Manali",
  month: 6,
  profile: "CASUAL_TOURIST",
  basemap: "satellite",
  tileOpacity: 0.7,
  showPlanetScope: true,
  showUdm2: false,
  showClassified: true,
  showUncertainty: false,
  showVectors: true,
  sidebarCollapsed: false,
  simulationDrawerOpen: false,
  gpsPoints: [],
  activePreset: null,
  terrainOverride: null,
  weatherOverride: null,
  roadOverride: null,

  setStudyRegion: (studyRegionId) =>
    set({ studyRegionId, selectedSceneId: null, activeResultKey: null, activeAoiBounds: null }),
  setSelectedScene: (selectedSceneId) =>
    set({ selectedSceneId, activeResultKey: null, activeAoiBounds: null }),
  setActiveResultKey: (activeResultKey) => set({ activeResultKey }),
  setActiveAoiBounds: (activeAoiBounds) => set({ activeAoiBounds }),
  setRegion: (regionId) => set({ regionId }),
  setMonth: (month) => set({ month: Math.min(12, Math.max(1, month)) }),
  setProfile: (profile) => set({ profile }),
  setBasemap: (basemap) => set({ basemap }),
  setTileOpacity: (tileOpacity) =>
    set({ tileOpacity: Math.min(1, Math.max(0, tileOpacity)) }),
  togglePlanetScope: () => set((s) => ({ showPlanetScope: !s.showPlanetScope })),
  toggleUdm2: () => set((s) => ({ showUdm2: !s.showUdm2 })),
  toggleClassified: () => set((s) => ({ showClassified: !s.showClassified })),
  toggleUncertainty: () => set((s) => ({ showUncertainty: !s.showUncertainty })),
  toggleVectors: () => set((s) => ({ showVectors: !s.showVectors })),
  toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
  setSimulationDrawer: (simulationDrawerOpen) => set({ simulationDrawerOpen }),
  setGpsPoints: (gpsPoints) => set({ gpsPoints }),
  addGpsPoint: (point) => set((s) => ({ gpsPoints: [...s.gpsPoints, point] })),
  clearGpsPoints: () => set({ gpsPoints: [] }),

  setTelemetryOverrides: (overrides) =>
    set((s) => ({
      activePreset: null,
      terrainOverride:
        overrides.terrain !== undefined ? overrides.terrain : s.terrainOverride,
      weatherOverride:
        overrides.weather !== undefined ? overrides.weather : s.weatherOverride,
      roadOverride:
        overrides.road !== undefined ? overrides.road : s.roadOverride,
    })),

  applyPreset: (presetName) => {
    switch (presetName) {
      case "pristine_summer":
        set({
          month: 6,
          activePreset: presetName,
          terrainOverride: {
            forest_fraction: 0.5,
            snow_ice_fraction: 0.02,
            cloud_fraction: 0.05,
            mean_entropy: 0.12,
            p95_entropy: 0.2,
            slope_steepness_deg: 15.0,
          },
          weatherOverride: {
            temperature_c: 18.0,
            wind_speed_kmh: 10.0,
            precipitation_rate_mmh: 0.0,
            visibility_m: 10000,
            blizzard_warning: false,
            avalanche_risk: "LOW",
          },
          roadOverride: {
            pass_status: "OPEN",
            active_landslide: false,
            surface_ice: false,
            trail_viable: true,
          },
        });
        break;
      case "mid_winter_blizzard":
        set({
          month: 1,
          activePreset: presetName,
          terrainOverride: {
            snow_ice_fraction: 0.65,
            cloud_fraction: 0.3,
            mean_entropy: 0.35,
            p95_entropy: 0.6,
            slope_steepness_deg: 34.0,
          },
          weatherOverride: {
            temperature_c: -12.0,
            wind_speed_kmh: 65.0,
            precipitation_rate_mmh: 8.5,
            visibility_m: 150,
            blizzard_warning: true,
            avalanche_risk: "HIGH",
          },
          roadOverride: {
            pass_status: "CLOSED",
            active_landslide: false,
            surface_ice: true,
            trail_viable: false,
          },
        });
        break;
      case "unseasonal_july_freeze":
        set({
          month: 7,
          activePreset: presetName,
          terrainOverride: {
            snow_ice_fraction: 0.28,
            cloud_fraction: 0.32,
            mean_entropy: 0.3,
            p95_entropy: 0.55,
            slope_steepness_deg: 24.0,
          },
          weatherOverride: {
            temperature_c: 1.0,
            wind_speed_kmh: 42.0,
            precipitation_rate_mmh: 6.0,
            visibility_m: 1200,
            blizzard_warning: false,
            avalanche_risk: "MODERATE",
          },
          roadOverride: {
            pass_status: "RESTRICTED",
            active_landslide: false,
            surface_ice: true,
            trail_viable: false,
          },
        });
        break;
      case "dense_cloud_obscuration":
        set({
          month: 8,
          activePreset: presetName,
          terrainOverride: {
            cloud_fraction: 0.65,
            mean_entropy: 0.45,
            p95_entropy: 0.72,
            slope_steepness_deg: 22.0,
          },
          weatherOverride: {
            temperature_c: 15.0,
            wind_speed_kmh: 18.0,
            precipitation_rate_mmh: 4.0,
            visibility_m: 400,
            blizzard_warning: false,
            avalanche_risk: "LOW",
          },
          roadOverride: {
            pass_status: "OPEN",
            active_landslide: false,
            surface_ice: false,
            trail_viable: true,
          },
        });
        break;
      case "closed_pass_emergency":
        set({
          month: 5,
          activePreset: presetName,
          terrainOverride: {
            snow_ice_fraction: 0.18,
            cloud_fraction: 0.15,
            mean_entropy: 0.22,
            p95_entropy: 0.4,
            slope_steepness_deg: 31.0,
          },
          weatherOverride: {
            temperature_c: 11.0,
            wind_speed_kmh: 22.0,
            precipitation_rate_mmh: 2.5,
            visibility_m: 5000,
            blizzard_warning: false,
            avalanche_risk: "MODERATE",
          },
          roadOverride: {
            pass_status: "CLOSED",
            active_landslide: true,
            surface_ice: false,
            trail_viable: false,
          },
        });
        break;
    }
  },

  resetOverrides: () =>
    set({
      activePreset: null,
      terrainOverride: null,
      weatherOverride: null,
      roadOverride: null,
    }),
}));
