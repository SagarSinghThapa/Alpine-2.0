"use client";

import React, { useEffect, useState } from "react";
import { Download, Play, Square, TriangleAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  cancelTerrainJob,
  fetchTerrainJob,
  fetchTerrainModels,
  fetchTerrainPreflight,
  fetchTerrainResults,
  getTerrainCsvExportUrl,
  startTerrainAnalysis,
} from "@/lib/api";
import { useStudyRegionsQuery } from "@/lib/queries";
import { useAlpineStore } from "@/lib/store";
import type {
  InferenceScope,
  TerrainAnalyticsSummary,
  TerrainJobStatus,
  TerrainModelInfo,
  TerrainPreflightResponse,
} from "@/lib/types";

const PIPELINE_STAGES = [
  { id: "resource_validation", label: "1. Resource Validation" },
  { id: "checkpoint_loading", label: "2. Checkpoint Loading" },
  { id: "raster_window_extraction", label: "3. Window Extraction" },
  { id: "swin_inference", label: "4. Analysis Execution" },
  { id: "tile_and_stats", label: "5. Tiles, Export & Stats" },
  { id: "result_ready", label: "6. Result Ready" },
];

export function TerrainAnalysisWorkspace() {
  const studyRegionId = useAlpineStore((s) => s.studyRegionId);
  const selectedSceneId = useAlpineStore((s) => s.selectedSceneId);
  const setActiveResultKey = useAlpineStore((s) => s.setActiveResultKey);
  const setActiveAoiBounds = useAlpineStore((s) => s.setActiveAoiBounds);
  const { data: studyRegions } = useStudyRegionsQuery();

  const activeRegion = studyRegions?.find((r) => r.region_id === studyRegionId);
  const effectiveSceneId =
    selectedSceneId || activeRegion?.scenes[0]?.scene_id || "manali_jun26";

  const [models, setModels] = useState<TerrainModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState("spectral_physics_v1");
  const [scope, setScope] = useState<InferenceScope>("quick_preview");
  const [scopeFilter, setScopeFilter] = useState<InferenceScope | null>(null);
  const [previewSize, setPreviewSize] = useState<number>(512);
  const [preflight, setPreflight] = useState<TerrainPreflightResponse | null>(null);
  const [job, setJob] = useState<TerrainJobStatus | null>(null);
  const [results, setResults] = useState<TerrainAnalyticsSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchTerrainModels()
      .then((m) => {
        setModels(m);
        if (m[0]) setSelectedModel(m[0].model_id);
      })
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    fetchTerrainPreflight(effectiveSceneId, scope, previewSize)
      .then((p) => setPreflight(p))
      .catch(() => setPreflight(null));
  }, [effectiveSceneId, scope, previewSize]);

  useEffect(() => {
    setResults(null);
    setJob(null);
    setActiveResultKey(null);
    setActiveAoiBounds(null);
    fetchTerrainResults(studyRegionId, effectiveSceneId, selectedModel, scopeFilter)
      .then((r) => {
        setResults(r);
        setActiveResultKey(r?.result_key || null);
        setActiveAoiBounds(r?.aoi_bounds_wgs84 || null);
        if (r && !scopeFilter) {
          setScope(r.scope);
        }
      })
      .catch(() => {
        setResults(null);
        setActiveResultKey(null);
        setActiveAoiBounds(null);
      });
  }, [studyRegionId, effectiveSceneId, selectedModel, scopeFilter, setActiveResultKey, setActiveAoiBounds]);

  useEffect(() => {
    if (!job || (job.status !== "QUEUED" && job.status !== "RUNNING")) return;
    const timer = setInterval(async () => {
      try {
        const updated = await fetchTerrainJob(job.job_id);
        setJob(updated);
        if (updated.status === "COMPLETED" && updated.analytics) {
          setResults(updated.analytics);
          setActiveResultKey(updated.analytics.result_key);
          setActiveAoiBounds(updated.analytics.aoi_bounds_wgs84 || null);
        }
      } catch {
        // ignore transient poll error
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [job, setActiveResultKey, setActiveAoiBounds]);

  const activeModel = models.find((m) => m.model_id === selectedModel);
  const isRunning = job?.status === "QUEUED" || job?.status === "RUNNING";
  const totalAreaKm2 = results
    ? results.class_stats.reduce((acc, s) => acc + s.area_km2, 0)
    : 0;

  const handleStart = async () => {
    setError(null);
    try {
      const started = await startTerrainAnalysis({
        region_id: studyRegionId,
        scene_id: effectiveSceneId,
        model_id: selectedModel,
        scope,
        preview_size: previewSize,
      });
      setJob(started);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start analysis");
    }
  };

  const handleCancel = async () => {
    if (!job) return;
    try {
      const cancelled = await cancelTerrainJob(job.job_id);
      setJob(cancelled);
    } catch {
      // ignore
    }
  };

  return (
    <div className="space-y-4 text-xs">
      <div className="rounded-lg bg-amber-950/40 border border-amber-500/40 p-3 text-amber-200 flex items-start gap-2">
        <TriangleAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
        <div>
          <p className="font-semibold text-amber-100">
            {activeModel
              ? `${activeModel.experimental ? "EXPERIMENTAL" : "OBSERVATIONAL"} — ${activeModel.name}`
              : "EXPERIMENTAL — Historical Phase 6.4 Baseline"}
          </p>
          <p className="text-[11px] text-amber-200/85 mt-0.5">
            {activeModel?.benchmark_note ||
              "34.62% acc · 0.1326 Macro-F1 · 10.59% snow precision · 90.00% snow recall. Not validated navigation evidence."}
          </p>
        </div>
      </div>

      {/* Model & Scope Controls */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
        <div className="space-y-1">
          <label htmlFor="terrain-model-select" className="block text-[11px] text-slate-400">
            Analysis Mode / Checkpoint
          </label>
          <select
            id="terrain-model-select"
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="w-full rounded-lg bg-slate-950 border border-slate-700 px-3 py-2 text-xs text-slate-100"
          >
            {models.map((m) => (
              <option key={m.model_id} value={m.model_id} disabled={!m.available}>
                {m.name} {m.available ? "" : "(Checkpoint Missing)"}
              </option>
            ))}
          </select>
        </div>

        <div className="space-y-1">
          <label htmlFor="terrain-scope-select" className="block text-[11px] text-slate-400">
            Inference Scope
          </label>
          <select
            id="terrain-scope-select"
            value={scope}
            onChange={(e) => {
              const next = e.target.value as InferenceScope;
              setScope(next);
              setScopeFilter(next);
            }}
            className="w-full rounded-lg bg-slate-950 border border-slate-700 px-3 py-2 text-xs text-slate-100"
          >
            <option value="quick_preview">Quick Preview ({previewSize}×{previewSize} AOI)</option>
            <option value="full_scene">Full Scene (Entire Raster)</option>
          </select>
        </div>

        {scope === "quick_preview" ? (
          <div className="space-y-1">
            <label htmlFor="preview-size-select" className="block text-[11px] text-slate-400">
              Preview Dimensions
            </label>
            <select
              id="preview-size-select"
              value={previewSize}
              onChange={(e) => setPreviewSize(Number(e.target.value))}
              className="w-full rounded-lg bg-slate-950 border border-slate-700 px-3 py-2 text-xs text-slate-100"
            >
              <option value={512}>512 × 512 px</option>
              <option value={1024}>1024 × 1024 px</option>
            </select>
          </div>
        ) : (
          <div />
        )}
      </div>

      {/* Preflight Diagnostics */}
      {preflight && (
        <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-300">
          <span>
            Effective Raster: <strong className="font-mono">{preflight.effective_width}×{preflight.effective_height}</strong> · Est. Windows:{" "}
            <strong className="font-mono">{preflight.estimated_windows.toLocaleString()}</strong> · Memmap:{" "}
            <strong className="font-mono">{preflight.estimated_memmap_mb} MB</strong>
          </span>
          <span className="font-mono text-slate-400">
            RAM {preflight.free_ram_gb} GB · Disk {preflight.free_disk_gb} GB · {preflight.gpu_name}
          </span>
        </div>
      )}

      {preflight?.warnings.map((w, idx) => (
        <div key={idx} className="rounded-lg bg-amber-950/30 border border-amber-500/30 p-2.5 text-[11px] text-amber-200">
          {w}
        </div>
      ))}

      <div className="flex flex-wrap items-center gap-2">
        {!isRunning ? (
          <button
            type="button"
            disabled={!activeModel?.available || (preflight ? !preflight.feasible : false)}
            onClick={handleStart}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600/25 hover:bg-sky-600/35 border border-sky-500/40 px-3 py-2 font-medium text-sky-200 disabled:opacity-40"
          >
            <Play className="w-3.5 h-3.5" />
            Start Analysis ({effectiveSceneId})
          </button>
        ) : (
          <button
            type="button"
            onClick={handleCancel}
            className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600/25 hover:bg-rose-600/35 border border-rose-500/40 px-3 py-2 font-medium text-rose-200"
          >
            <Square className="w-3.5 h-3.5" />
            Cancel
          </button>
        )}

        {results && (
          <a
            href={getTerrainCsvExportUrl(studyRegionId, results.result_key)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600 px-3 py-2 text-slate-200"
          >
            <Download className="w-3.5 h-3.5" />
            Export CSV
          </a>
        )}
      </div>

      {/* Live Processing Pipeline */}
      {job && (
        <div className="rounded-lg bg-slate-950/75 border border-slate-800 p-3 space-y-2.5">
          <div className="flex flex-wrap justify-between font-mono text-[11px] gap-2">
            <span>
              Job {job.job_id}: <strong>{job.status}</strong> ({job.completed_windows}/{job.total_windows} windows)
            </span>
            <span className="text-sky-300">
              {job.progress_pct}% · {job.elapsed_seconds}s
              {job.eta_seconds !== null && job.eta_seconds !== undefined ? ` · ETA ${job.eta_seconds}s` : ""}
            </span>
          </div>
          <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
            <div className="h-full bg-sky-400 transition-all" style={{ width: `${job.progress_pct}%` }} />
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-1.5">
            {PIPELINE_STAGES.map((st) => {
              const active = job.stage === st.id;
              return (
                <div
                  key={st.id}
                  className={`rounded px-2 py-1 text-[10px] border ${
                    active
                      ? "bg-sky-500/20 border-sky-400/50 text-sky-200"
                      : "bg-slate-900/60 border-slate-800 text-slate-400"
                  }`}
                >
                  {st.label}
                </div>
              );
            })}
          </div>
          <p className="text-[11px] text-slate-400">{job.message}</p>
        </div>
      )}

      {error && (
        <div className="rounded-lg bg-rose-950/50 border border-rose-500/40 p-2.5 text-rose-200">
          {error}
        </div>
      )}

      {!results ? (
        <div className="rounded-lg bg-slate-950/60 border border-slate-800 p-4 text-slate-400">
          No published terrain classification results found for{" "}
          <span className="font-mono text-slate-200">{studyRegionId} / {effectiveSceneId}</span>.
          Click <strong>Start Analysis</strong> to run bounded out-of-core inference.
        </div>
      ) : (
        <div className="space-y-4">
          {results.diagnostic_warning && (
            <div className="rounded-lg bg-amber-950/50 border border-amber-500/40 p-3 text-amber-200 flex items-start gap-2">
              <TriangleAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
              <div>
                <p className="font-semibold text-amber-100">Diagnostic Class-Dominance Warning</p>
                <p className="text-[11px] text-amber-200/90 mt-0.5">{results.diagnostic_warning}</p>
              </div>
            </div>
          )}

          <div className="rounded-lg bg-slate-950/90 border border-sky-500/30 p-3 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 text-[11px]">
            <div>
              <span className="text-slate-400 block">Selected Acquisition</span>
              <span className="font-mono font-semibold text-slate-100">
                {results.scene_id} ({results.acquisition_date})
              </span>
            </div>
            <div>
              <span className="text-slate-400 block">Analysis Scope</span>
              <span className="font-semibold text-amber-300">
                {results.scope === "full_scene"
                  ? "Full Acquisition Scene"
                  : results.scope === "quick_preview"
                  ? "Central Quick Preview"
                  : "Selected Area AOI"}{" "}
                ({results.aoi_dims} px
                {results.aoi_coverage_of_scene_pct != null
                  ? ` · ${results.aoi_coverage_of_scene_pct.toFixed(2)}% of scene`
                  : ""}
                )
              </span>
            </div>
            <div>
              <span className="text-slate-400 block">Analyzed Area</span>
              <span className="font-mono font-semibold text-slate-100">
                {totalAreaKm2.toFixed(2)} km² ({results.total_valid_pixels.toLocaleString()} px)
              </span>
            </div>
            <div>
              <span className="text-slate-400 block">AOI Bounds (WGS84)</span>
              <span className="font-mono text-sky-300">
                {results.aoi_bounds_wgs84
                  ? `${results.aoi_bounds_wgs84[1].toFixed(4)}°–${results.aoi_bounds_wgs84[3].toFixed(4)}°N, ${results.aoi_bounds_wgs84[0].toFixed(4)}°–${results.aoi_bounds_wgs84[2].toFixed(4)}°E`
                  : "Local raster coords"}
              </span>
            </div>
          </div>

          {results.scope === "quick_preview" &&
            results.aoi_coverage_of_scene_pct != null &&
            results.aoi_coverage_of_scene_pct < 10 && (
              <div className="rounded-lg bg-sky-950/40 border border-sky-500/35 px-3 py-2 text-[11px] text-sky-200">
                Central Quick Preview ({results.aoi_dims}) covers only{" "}
                <strong>{results.aoi_coverage_of_scene_pct.toFixed(2)}%</strong> of this acquisition
                (dashed amber box on map). Switch <strong>Inference Scope</strong> to{" "}
                <strong>Full Scene</strong> for basin-wide mountain &amp; ridge statistics.
              </div>
            )}

          <div className="text-[11px] font-mono text-slate-400">
            Key: {results.result_key} · Provenance: {results.experimental_label} ({results.model_fingerprint})
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
            <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5">
              <div className="text-[11px] text-slate-400">Analyzed Area</div>
              <div className="text-sm font-semibold text-slate-100 mt-0.5">{totalAreaKm2.toFixed(2)} km²</div>
            </div>
            <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5">
              <div className="text-[11px] text-slate-400">Valid Coverage</div>
              <div className="text-sm font-semibold text-slate-100 mt-0.5">{results.valid_coverage_pct.toFixed(1)}%</div>
            </div>
            <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5">
              <div className="text-[11px] text-slate-400">Snow / Ice</div>
              <div className="text-sm font-semibold text-sky-300 mt-0.5">{results.snow_ice_pct.toFixed(1)}%</div>
            </div>
            <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5">
              <div className="text-[11px] text-slate-400">Cloud Cover</div>
              <div className="text-sm font-semibold text-slate-200 mt-0.5">{results.cloud_pct.toFixed(1)}%</div>
            </div>
            <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5">
              <div className="text-[11px] text-slate-400">Mean Entropy</div>
              <div className="text-sm font-semibold text-slate-100 mt-0.5">
                {results.entropy_available && results.mean_entropy !== null
                  ? results.mean_entropy.toFixed(3)
                  : "N/A (Non-Neural)"}
              </div>
            </div>
            <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5">
              <div className="text-[11px] text-slate-400">Duration</div>
              <div className="text-sm font-semibold text-slate-100 mt-0.5">{results.elapsed_seconds.toFixed(2)}s</div>
            </div>
          </div>

          <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-3 space-y-1.5 text-[11px] text-slate-300">
            <div>
              <strong>UDM2 Quality-Mask Indicator</strong> (not ground truth):{" "}
              {results.udm2_available
                ? `Snow ${results.udm2_snow_pct?.toFixed(1)}% · Cloud ${results.udm2_cloud_pct?.toFixed(1)}% · Shadow ${results.udm2_shadow_pct?.toFixed(1)}% · Haze ${results.udm2_haze_pct?.toFixed(1)}% · Model/UDM2 Disagreement ${results.udm2_disagreement_pct?.toFixed(1)}%`
                : "Unavailable for this composite scene (atmospheric quality unknown)."}
            </div>
            {results.spectral_diagnostics && results.model_id === "udm2_observation_v1" && (
              <div className="font-mono text-sky-300">
                UDM2 Observation Policy (Denominator: {results.total_valid_pixels.toLocaleString()} valid px) — Raw Clear: {results.spectral_diagnostics.udm2_raw_clear_pct?.toFixed(2)}% · Snow-Free Clear: {results.spectral_diagnostics.udm2_exclusive_clear_pct?.toFixed(2)}% · Snow: {results.spectral_diagnostics.udm2_snow_pct?.toFixed(2)}% · Clear∩Snow Overlap: {results.spectral_diagnostics.udm2_clear_snow_overlap_pct?.toFixed(2)}% · Multi-Flag Overlap: {results.spectral_diagnostics.udm2_multi_flag_overlap_pct?.toFixed(2)}% (Priority: unknown/unusable &gt; cloud &gt; heavy haze &gt; light haze &gt; shadow &gt; snow &gt; clear)
              </div>
            )}
            {results.spectral_diagnostics && results.model_id !== "udm2_observation_v1" && (
              <div className="font-mono text-sky-300">
                Multispectral Indices — Mean NDVI: {results.spectral_diagnostics.mean_ndvi?.toFixed(3)} · Mean Snow Index (Green–NIR/RE): {results.spectral_diagnostics.mean_snow_score?.toFixed(3)} · Mean Brightness: {results.spectral_diagnostics.mean_brightness?.toFixed(3)}
              </div>
            )}
          </div>

          <div className="h-52 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={results.class_stats}>
                <XAxis dataKey="class_name" tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="rgba(255,255,255,0.1)" />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="rgba(255,255,255,0.1)" unit="%" />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "rgba(255,255,255,0.15)", borderRadius: "8px", fontSize: "12px" }} />
                <Bar dataKey="percentage" name="Coverage (%)" radius={[4, 4, 0, 0]}>
                  {results.class_stats.map((entry) => (
                    <Cell key={entry.class_name} fill={entry.color_hex} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-1.5 pr-3">Class</th>
                  <th className="py-1.5 pr-3">Pixels</th>
                  <th className="py-1.5 pr-3">Filtered %</th>
                  <th className="py-1.5 pr-3">Raw %</th>
                  <th className="py-1.5">Area (km²)</th>
                </tr>
              </thead>
              <tbody>
                {results.class_stats.map((st) => {
                  const rawMatch = results.raw_class_stats?.find((r) => r.class_id === st.class_id);
                  return (
                    <tr key={st.class_id} className="border-b border-slate-800/60">
                      <td className="py-1.5 pr-3 flex items-center gap-2 capitalize">
                        <span className="w-2.5 h-2.5 rounded-sm inline-block" style={{ backgroundColor: st.color_hex }} />
                        {st.class_name
                          .replace("light_haze", "light haze")
                          .replace("heavy_haze", "heavy haze")
                          .replace(/_/g, " / ")}
                      </td>
                      <td className="py-1.5 pr-3 font-mono text-slate-300">{st.pixel_count.toLocaleString()}</td>
                      <td className="py-1.5 pr-3 font-mono text-slate-200">{st.percentage.toFixed(2)}%</td>
                      <td className="py-1.5 pr-3 font-mono text-slate-400">{rawMatch ? `${rawMatch.percentage.toFixed(2)}%` : "—"}</td>
                      <td className="py-1.5 font-mono text-sky-300">{st.area_km2.toFixed(3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
