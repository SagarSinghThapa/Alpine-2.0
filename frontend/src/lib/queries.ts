import { useQuery } from "@tanstack/react-query";
import {
  evaluateSuitability,
  fetchHealth,
  fetchPlanetScopeMetadata,
  fetchProfiles,
  fetchRegionAnnualClimate,
  fetchRegions,
  fetchStudyRegions,
  fetchTileMetadata,
} from "./api";
import type {
  RoadStatusReport,
  TerrainObservation,
  TravelerProfile,
  WeatherConditions,
} from "./types";

const STALE_TIME = 60 * 1000;

export const useHealthQuery = () =>
  useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
    refetchInterval: 30 * 1000,
    retry: 1,
  });

export const useRegionsQuery = () =>
  useQuery({
    queryKey: ["regions"],
    queryFn: fetchRegions,
    staleTime: STALE_TIME,
  });

export const useStudyRegionsQuery = () =>
  useQuery({
    queryKey: ["study-regions"],
    queryFn: fetchStudyRegions,
    staleTime: STALE_TIME,
  });

export const useAnnualClimateQuery = (regionId: string) =>
  useQuery({
    queryKey: ["climate-annual", regionId],
    queryFn: () => fetchRegionAnnualClimate(regionId),
    staleTime: STALE_TIME,
    enabled: Boolean(regionId),
  });

export const useTileMetadataQuery = (
  regionId: string,
  resultKey?: string | null
) =>
  useQuery({
    queryKey: ["tile-metadata", regionId, resultKey || null],
    queryFn: () => fetchTileMetadata(regionId, resultKey),
    staleTime: STALE_TIME,
    enabled: Boolean(regionId),
  });

export const usePlanetScopeMetadataQuery = (
  regionId: string,
  sceneId: string | null
) =>
  useQuery({
    queryKey: ["planetscope-metadata", regionId, sceneId],
    queryFn: () => fetchPlanetScopeMetadata(regionId, sceneId as string),
    staleTime: STALE_TIME,
    enabled: Boolean(regionId && sceneId),
  });

export const useProfilesQuery = () =>
  useQuery({
    queryKey: ["profiles"],
    queryFn: fetchProfiles,
    staleTime: STALE_TIME,
  });

export const useSuitabilityQuery = (
  regionId: string,
  month: number,
  profile: TravelerProfile,
  overrides?: {
    terrain?: Partial<TerrainObservation> | null;
    weather?: Partial<WeatherConditions> | null;
    road?: Partial<RoadStatusReport> | null;
  }
) =>
  useQuery({
    queryKey: ["suitability", regionId, month, profile, overrides || null],
    queryFn: () =>
      evaluateSuitability({
        region_id: regionId,
        month,
        traveler_profile: profile,
        terrain: overrides?.terrain ?? null,
        weather: overrides?.weather ?? null,
        road: overrides?.road ?? null,
      }),
    staleTime: STALE_TIME,
    enabled: Boolean(regionId),
  });
