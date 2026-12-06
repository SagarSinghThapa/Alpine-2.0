"use client";

import dynamic from "next/dynamic";
import React, { useState } from "react";
import {
  Activity,
  Bot,
  CloudRain,
  Compass,
  FileSpreadsheet,
  FlaskConical,
  Gauge,
  Layers,
  LayoutDashboard,
  Navigation,
  Radar,
} from "lucide-react";
import { AssistantPanel } from "@/components/assistant/AssistantPanel";
import { ControlSidebar } from "@/components/controls/ControlSidebar";
import { GpsTracker } from "@/components/controls/GpsTracker";
import { SimulationDrawer } from "@/components/controls/SimulationDrawer";
import { AltimeterGauge } from "@/components/dashboard/AltimeterGauge";
import { ClimateAnomalyChart } from "@/components/dashboard/ClimateAnomalyChart";
import { CriteriaRadarChart } from "@/components/dashboard/CriteriaRadarChart";
import { DiagnosticLedger } from "@/components/dashboard/DiagnosticLedger";
import {
  OverviewWorkspace,
  type WorkspaceId,
} from "@/components/overview/OverviewWorkspace";
import { TerrainAnalysisWorkspace } from "@/components/terrain/TerrainAnalysisWorkspace";
import { ConnectivityPill } from "@/components/ui/ConnectivityPill";
import { ErrorBoundary } from "@/components/ui/ErrorBoundary";
import { GlassCard } from "@/components/ui/GlassCard";
import { SkeletonLoader } from "@/components/ui/SkeletonLoader";
import { useSuitabilityQuery } from "@/lib/queries";
import { useAlpineStore } from "@/lib/store";

const MapViewer = dynamic(() => import("@/components/map/MapViewer"), {
  ssr: false,
  loading: () => <SkeletonLoader className="h-[480px]" />,
});

const WORKSPACES: { id: WorkspaceId; label: string; icon: React.ReactNode }[] = [
  { id: "overview", label: "Overview", icon: <LayoutDashboard className="w-3.5 h-3.5" /> },
  { id: "terrain", label: "Terrain Analysis", icon: <Layers className="w-3.5 h-3.5" /> },
  { id: "suitability", label: "Environmental Suitability", icon: <Compass className="w-3.5 h-3.5" /> },
  { id: "gps", label: "GPS Navigation", icon: <Navigation className="w-3.5 h-3.5" /> },
  { id: "assistant", label: "Grounded Assistant", icon: <Bot className="w-3.5 h-3.5" /> },
];

const MONTH_NAMES = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
];

export default function DashboardPage() {
  const [workspace, setWorkspace] = useState<WorkspaceId>("overview");

  const studyRegionId = useAlpineStore((s) => s.studyRegionId);
  const regionId = useAlpineStore((s) => s.regionId);
  const month = useAlpineStore((s) => s.month);
  const profile = useAlpineStore((s) => s.profile);
  const terrainOverride = useAlpineStore((s) => s.terrainOverride);
  const weatherOverride = useAlpineStore((s) => s.weatherOverride);
  const roadOverride = useAlpineStore((s) => s.roadOverride);
  const setSimulationDrawer = useAlpineStore((s) => s.setSimulationDrawer);

  const {
    data: suitability,
    isLoading,
    isError,
    error,
  } = useSuitabilityQuery(regionId, month, profile, {
    terrain: terrainOverride,
    weather: weatherOverride,
    road: roadOverride,
  });

  return (
    <div className="min-h-screen bg-alpine-bg text-slate-200 flex flex-col">
      <header className="sticky top-0 z-30 border-b border-slate-800 bg-slate-950/90 backdrop-blur-md px-4 sm:px-6 py-3">
        <div className="max-w-[1600px] mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <h1 className="text-base sm:text-lg font-semibold tracking-tight text-slate-100">
              Alpine Explorer 2.0
            </h1>
            <span className="hidden md:inline-flex rounded-md bg-slate-900 border border-slate-700/70 px-2.5 py-0.5 text-xs text-slate-300">
              Study: {studyRegionId} · Corridor: {regionId.replace(/_/g, " ")} ·{" "}
              {MONTH_NAMES[month - 1]}
            </span>
          </div>

          <div className="flex items-center gap-2.5">
            <ConnectivityPill />
            {workspace === "suitability" && (
              <button
                type="button"
                onClick={() => setSimulationDrawer(true)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-100 transition-colors"
              >
                <FlaskConical className="w-3.5 h-3.5 text-sky-400" />
                <span className="hidden sm:inline">Simulate</span>
              </button>
            )}
          </div>
        </div>

        <nav
          aria-label="Dashboard workspaces"
          className="max-w-[1600px] mx-auto mt-2.5 flex flex-wrap gap-1.5"
        >
          {WORKSPACES.map((ws) => (
            <button
              key={ws.id}
              type="button"
              onClick={() => setWorkspace(ws.id)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                workspace === ws.id
                  ? "bg-sky-500/20 border border-sky-500/50 text-sky-200"
                  : "bg-slate-900/70 border border-slate-800 text-slate-400 hover:text-slate-200"
              }`}
            >
              {ws.icon}
              {ws.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="flex-1 max-w-[1600px] w-full mx-auto p-4 sm:p-6 flex flex-col lg:flex-row gap-6">
        {workspace !== "overview" && <ControlSidebar workspace={workspace} />}

        <div className="flex-1 min-w-0 space-y-6">
          {workspace === "overview" && (
            <OverviewWorkspace onNavigate={setWorkspace} />
          )}

          {(workspace === "terrain" || workspace === "gps") && (
            <ErrorBoundary>
              <MapViewer />
            </ErrorBoundary>
          )}

          {workspace === "terrain" && (
            <GlassCard
              title="Terrain Analysis & Scientific Visualization"
              subtitle="Out-of-Core Inference, Per-Class km² Analytics & CSV Export"
              icon={<Layers className="w-4 h-4" />}
            >
              <TerrainAnalysisWorkspace />
            </GlassCard>
          )}

          {workspace === "gps" && (
            <GlassCard
              title="Offline GPS Breadcrumb Tracker & GPX Export"
              subtitle="IndexedDB Persistent Route Recording (NAV-01 / NAV-02)"
              icon={<Navigation className="w-4 h-4" />}
            >
              <GpsTracker />
            </GlassCard>
          )}

          {workspace === "assistant" && (
            <GlassCard
              title="Grounded Travel Intelligence Assistant"
              subtitle="Deterministic Sandboxed Tool-Calling & Hard Safety Guardrails (AI-01 / AI-02)"
              icon={<Bot className="w-4 h-4" />}
            >
              <AssistantPanel />
            </GlassCard>
          )}

          {workspace === "suitability" && (
            <>
              {isError && (
                <div className="rounded-xl bg-rose-950/50 border border-rose-500/40 p-4 text-xs text-rose-200 space-y-1">
                  <p className="font-semibold">Suitability Engine Unreachable</p>
                  <p>{error instanceof Error ? error.message : "Network error"}</p>
                </div>
              )}

              <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
                <GlassCard
                  title="AHP Travel Suitability"
                  subtitle={`Corridor: ${regionId.replace(/_/g, " ")} · ${profile.replace(/_/g, " ")}`}
                  icon={<Gauge className="w-4 h-4" />}
                >
                  {isLoading || !suitability ? (
                    <SkeletonLoader className="h-52" />
                  ) : (
                    <AltimeterGauge
                      score={suitability.final_score}
                      verdict={suitability.verdict}
                      loading={isLoading}
                    />
                  )}
                </GlassCard>

                <GlassCard
                  title="AHP Criteria & Sensitivity"
                  subtitle="Sub-scores vs Profile Weights & ∂S/∂wᵢ Gradients"
                  icon={<Radar className="w-4 h-4" />}
                >
                  {isLoading || !suitability ? (
                    <SkeletonLoader className="h-52" />
                  ) : (
                    <CriteriaRadarChart
                      subScores={suitability.sub_scores}
                      weights={suitability.criteria_weights}
                      sensitivityGradients={
                        suitability.diagnostics.sensitivity_gradients
                      }
                      tippingPointMargins={
                        suitability.diagnostics.tipping_point_margins
                      }
                    />
                  )}
                </GlassCard>

                <GlassCard
                  title="10-Year Climatology & Anomalies"
                  subtitle={`Monthly μ ± 1σ Temperature Band (${regionId.replace(/_/g, " ")})`}
                  icon={<CloudRain className="w-4 h-4" />}
                >
                  <ClimateAnomalyChart
                    regionId={regionId}
                    currentMonth={month}
                    anomalyAlerts={suitability?.anomaly_alerts || []}
                  />
                </GlassCard>

                <GlassCard
                  title="Diagnostic Deduction Ledger"
                  subtitle="Penalties, Data Provenance & Safety Clamps"
                  icon={<FileSpreadsheet className="w-4 h-4" />}
                >
                  {isLoading || !suitability ? (
                    <SkeletonLoader className="h-52" />
                  ) : (
                    <DiagnosticLedger
                      diagnostics={suitability.diagnostics}
                      provenance={suitability.data_provenance}
                      narrative={suitability.narrative_advisory}
                      verdict={suitability.verdict}
                      finalScore={suitability.final_score}
                    />
                  )}
                </GlassCard>
              </div>
            </>
          )}

          <footer className="rounded-xl bg-slate-900/60 border border-slate-800 px-4 py-3 text-[11px] text-slate-400 flex flex-wrap items-center justify-between gap-2">
            <span className="flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-sky-400" />
              Experimental ML baseline (Phase 6.4): 34.62% acc · 0.1326 Macro-F1 ·
              Full 6-class training gated by LabelSufficiencyGate.
            </span>
            <span>Suitability outputs are advisory only.</span>
          </footer>
        </div>
      </main>

      <SimulationDrawer />
    </div>
  );
}
