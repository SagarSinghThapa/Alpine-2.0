import type {
  AssistantQueryRequest,
  AssistantQueryResponse,
  ErrorDetail,
  EvaluateSuitabilityRequest,
  HealthStatus,
  MonthlyClimateProfile,
  PlanetScopeSceneMetadata,
  InferenceScope,
  ProfileWeight,
  RegionMetadata,
  StudyRegionMetadata,
  SuitabilityResult,
  TerrainAnalyticsSummary,
  TerrainJobStatus,
  TerrainModelInfo,
  TerrainPreflightResponse,
  TileMetadata,
} from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api/v1";

export class ApiError extends Error {
  status: number;
  code: string;
  detail: string;

  constructor(err: ErrorDetail) {
    super(err.detail || err.title);
    this.name = "ApiError";
    this.status = err.status;
    this.code = err.code;
    this.detail = err.detail;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });

  if (!res.ok) {
    let parsed: ErrorDetail | null = null;
    try {
      parsed = (await res.json()) as ErrorDetail;
    } catch {
      // ignore non-JSON error body
    }
    if (parsed && parsed.code) {
      throw new ApiError(parsed);
    }
    throw new Error(`HTTP ${res.status}: ${res.statusText}`);
  }

  return (await res.json()) as T;
}

export const fetchHealth = (): Promise<HealthStatus> =>
  requestJson<HealthStatus>("/health/");

export const fetchRegions = (): Promise<RegionMetadata[]> =>
  requestJson<RegionMetadata[]>("/regions");

export const fetchStudyRegions = (): Promise<StudyRegionMetadata[]> =>
  requestJson<StudyRegionMetadata[]>("/regions/study");

export const fetchRegionMonthlyClimate = (
  regionId: string,
  month: number
): Promise<MonthlyClimateProfile> =>
  requestJson<MonthlyClimateProfile>(
    `/regions/${encodeURIComponent(regionId)}/climate/${month}`
  );

export const fetchRegionAnnualClimate = (
  regionId: string
): Promise<MonthlyClimateProfile[]> =>
  requestJson<MonthlyClimateProfile[]>(
    `/regions/${encodeURIComponent(regionId)}/climate/annual`
  );

export const fetchTileMetadata = (
  regionId: string,
  resultKey?: string | null
): Promise<TileMetadata> => {
  const qs = resultKey ? `?result_key=${encodeURIComponent(resultKey)}` : "";
  return requestJson<TileMetadata>(`/tiles/metadata/${encodeURIComponent(regionId)}${qs}`);
};

export const fetchPlanetScopeMetadata = (
  regionId: string,
  sceneId: string
): Promise<PlanetScopeSceneMetadata> =>
  requestJson<PlanetScopeSceneMetadata>(
    `/tiles/planetscope/metadata/${encodeURIComponent(regionId)}/${encodeURIComponent(sceneId)}`
  );

export const fetchProfiles = (): Promise<ProfileWeight[]> =>
  requestJson<ProfileWeight[]>("/suitability/profiles");

export const evaluateSuitability = (
  payload: EvaluateSuitabilityRequest
): Promise<SuitabilityResult> =>
  requestJson<SuitabilityResult>("/suitability/evaluate", {
    method: "POST",
    body: JSON.stringify(payload),
  });

export const queryAssistant = (
  payload: AssistantQueryRequest
): Promise<AssistantQueryResponse> =>
  requestJson<AssistantQueryResponse>("/assistant/query", {
    method: "POST",
    body: JSON.stringify(payload),
  });

export const fetchTerrainModels = (): Promise<TerrainModelInfo[]> =>
  requestJson<TerrainModelInfo[]>("/terrain/models");

export const fetchTerrainPreflight = (
  sceneId: string,
  scope: InferenceScope,
  previewSize = 512
): Promise<TerrainPreflightResponse> =>
  requestJson<TerrainPreflightResponse>(
    `/terrain/preflight?scene_id=${encodeURIComponent(sceneId)}&scope=${encodeURIComponent(scope)}&preview_size=${previewSize}`
  );

export const startTerrainAnalysis = (payload: {
  region_id: string;
  scene_id: string;
  model_id: string;
  scope?: InferenceScope;
  preview_size?: number;
}): Promise<TerrainJobStatus> =>
  requestJson<TerrainJobStatus>("/terrain/analyze", {
    method: "POST",
    body: JSON.stringify(payload),
  });

export const fetchTerrainJob = (jobId: string): Promise<TerrainJobStatus> =>
  requestJson<TerrainJobStatus>(`/terrain/jobs/${encodeURIComponent(jobId)}`);

export const cancelTerrainJob = (jobId: string): Promise<TerrainJobStatus> =>
  requestJson<TerrainJobStatus>(`/terrain/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
  });

export const fetchTerrainResults = (
  regionId: string,
  sceneId?: string | null,
  modelId?: string | null,
  scope?: InferenceScope | null
): Promise<TerrainAnalyticsSummary | null> => {
  const params = new URLSearchParams();
  if (sceneId) params.set("scene_id", sceneId);
  if (modelId) params.set("model_id", modelId);
  if (scope) params.set("scope", scope);
  const qs = params.toString() ? `?${params.toString()}` : "";
  return requestJson<TerrainAnalyticsSummary | null>(
    `/terrain/results/${encodeURIComponent(regionId)}${qs}`
  );
};

export const getTerrainCsvExportUrl = (
  regionId: string,
  resultKey?: string | null
): string => {
  const qs = resultKey ? `?result_key=${encodeURIComponent(resultKey)}` : "";
  return `${API_BASE}/terrain/export/${encodeURIComponent(regionId)}/csv${qs}`;
};
