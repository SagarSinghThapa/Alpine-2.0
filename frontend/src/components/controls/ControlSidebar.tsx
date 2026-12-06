"use client";

import React from "react";
import {
  Calendar,
  ChevronLeft,
  ChevronRight,
  Compass,
  FlaskConical,
  Mountain,
  Satellite,
  UserCheck,
} from "lucide-react";
import { SearchableRegionSelect } from "@/components/controls/SearchableRegionSelect";
import type { WorkspaceId } from "@/components/overview/OverviewWorkspace";
import {
  useProfilesQuery,
  useRegionsQuery,
  useStudyRegionsQuery,
} from "@/lib/queries";
import { useAlpineStore } from "@/lib/store";
import type { TravelerProfile } from "@/lib/types";

const MONTH_NAMES = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
];

const PROFILE_LABELS: Record<
  Exclude<TravelerProfile, "CUSTOM">,
  { title: string; summary: string }
> = {
  CASUAL_TOURIST: {
    title: "Casual Tourist",
    summary: "Prioritizes road access & clear weather",
  },
  HIGH_ALTITUDE_TREKKER: {
    title: "High-Altitude Trekker",
    summary: "Prioritizes terrain stability & storm safety",
  },
  EMERGENCY_TRANSPORT: {
    title: "Emergency Transport",
    summary: "Prioritizes corridor passability & transit",
  },
};

export function ControlSidebar({ workspace }: { workspace: WorkspaceId }) {
  const studyRegionId = useAlpineStore((s) => s.studyRegionId);
  const selectedSceneId = useAlpineStore((s) => s.selectedSceneId);
  const regionId = useAlpineStore((s) => s.regionId);
  const month = useAlpineStore((s) => s.month);
  const profile = useAlpineStore((s) => s.profile);
  const sidebarCollapsed = useAlpineStore((s) => s.sidebarCollapsed);
  const activePreset = useAlpineStore((s) => s.activePreset);

  const setStudyRegion = useAlpineStore((s) => s.setStudyRegion);
  const setSelectedScene = useAlpineStore((s) => s.setSelectedScene);
  const setRegion = useAlpineStore((s) => s.setRegion);
  const setMonth = useAlpineStore((s) => s.setMonth);
  const setProfile = useAlpineStore((s) => s.setProfile);
  const toggleSidebar = useAlpineStore((s) => s.toggleSidebar);
  const setSimulationDrawer = useAlpineStore((s) => s.setSimulationDrawer);

  const { data: studyRegions } = useStudyRegionsQuery();
  const { data: ahpRegions } = useRegionsQuery();
  const { data: profiles } = useProfilesQuery();

  const activeStudyRegion = studyRegions?.find(
    (r) => r.region_id === studyRegionId
  );
  const scenes = activeStudyRegion?.scenes || [];

  const showSatelliteControls =
    workspace === "overview" || workspace === "terrain" || workspace === "gps";
  const showAhpControls =
    workspace === "suitability" || workspace === "assistant";

  if (sidebarCollapsed) {
    return (
      <aside className="shrink-0">
        <button
          type="button"
          onClick={toggleSidebar}
          aria-label="Expand control sidebar"
          className="flex items-center gap-2 rounded-xl bg-slate-900/80 border border-slate-700/50 px-3 py-2.5 text-xs font-medium text-slate-200 hover:border-sky-500/50"
        >
          <ChevronRight className="w-4 h-4 text-sky-400" />
          <span className="lg:hidden">Show Controls</span>
        </button>
      </aside>
    );
  }

  return (
    <aside className="w-full lg:w-80 shrink-0 space-y-4">
      <div className="bg-slate-900/75 backdrop-blur-md border border-slate-700/40 rounded-xl p-4 shadow-lg space-y-5">
        <div className="flex items-center justify-between pb-3 border-b border-slate-700/40">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-lg bg-sky-500/10 border border-sky-500/30 text-sky-400">
              <Mountain className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-xs font-semibold tracking-tight text-slate-100">
                Workspace Controls
              </h2>
              <p className="text-[11px] text-slate-400 capitalize">
                {workspace} mode
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={toggleSidebar}
            aria-label="Collapse control sidebar"
            className="p-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-800 border border-slate-700/60 text-slate-300"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
        </div>

        {showSatelliteControls && (
          <>
            <div className="space-y-2">
              <label className="flex items-center gap-1.5 text-xs font-medium text-slate-200">
                <Satellite className="w-3.5 h-3.5 text-sky-400" />
                Satellite Study Region
              </label>
              <SearchableRegionSelect
                regions={studyRegions || []}
                value={studyRegionId}
                onChange={(rid) => {
                  setStudyRegion(rid);
                  if (rid === "Manali") setRegion("Manali");
                }}
              />
            </div>

            <div className="space-y-1.5">
              <label
                htmlFor="scene-select"
                className="block text-xs font-medium text-slate-300"
              >
                Registry Acquisition Scene
              </label>
              <select
                id="scene-select"
                value={selectedSceneId || ""}
                onChange={(e) => setSelectedScene(e.target.value || null)}
                className="w-full rounded-lg bg-slate-950/80 border border-slate-700/70 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
              >
                <option value="">Default Scene ({scenes[0]?.scene_id || "—"})</option>
                {scenes.map((sc) => (
                  <option key={sc.scene_id} value={sc.scene_id}>
                    {sc.scene_id} · {sc.acquisition_date} ({sc.bands}b
                    {sc.has_udm2 ? ", UDM2" : ""}
                    {sc.asset_type === "superdove_strip" ? ", strip" : ""}
                    {sc.is_duplicate ? ", dup" : ""})
                  </option>
                ))}
              </select>
            </div>
          </>
        )}

        {showAhpControls && (
          <>
            <div className="space-y-1.5">
              <label
                htmlFor="ahp-corridor-select"
                className="flex items-center gap-1.5 text-xs font-medium text-slate-200"
              >
                <Compass className="w-3.5 h-3.5 text-sky-400" />
                AHP Travel Corridor
              </label>
              <select
                id="ahp-corridor-select"
                value={regionId}
                onChange={(e) => setRegion(e.target.value)}
                className="w-full rounded-lg bg-slate-950/80 border border-slate-700/70 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
              >
                {(ahpRegions || []).map((r) => (
                  <option key={r.region_id} value={r.region_id}>
                    {r.name} ({r.elevation_m}m)
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="flex items-center gap-1.5 font-medium text-slate-200">
                  <Calendar className="w-3.5 h-3.5 text-sky-400" />
                  Travel Month
                </span>
                <span className="font-mono text-sky-300">
                  {MONTH_NAMES[month - 1]}
                </span>
              </div>
              <input
                type="range"
                aria-label="Travel month selector"
                min={1}
                max={12}
                step={1}
                value={month}
                onChange={(e) => setMonth(Number(e.target.value))}
                className="w-full accent-sky-400 cursor-pointer h-1.5 bg-slate-800 rounded-lg"
              />
            </div>

            <div className="space-y-2 pt-2 border-t border-slate-800">
              <div className="flex items-center gap-1.5 text-xs font-medium text-slate-200">
                <UserCheck className="w-3.5 h-3.5 text-sky-400" />
                Traveler Profile
              </div>
              <div className="space-y-1.5">
                {(
                  [
                    "CASUAL_TOURIST",
                    "HIGH_ALTITUDE_TREKKER",
                    "EMERGENCY_TRANSPORT",
                  ] as const
                ).map((key) => {
                  const active = profile === key;
                  const meta = PROFILE_LABELS[key];
                  const serverProf = profiles?.find((p) => p.profile === key);
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setProfile(key)}
                      className={`w-full text-left rounded-lg px-3 py-2 border transition-colors ${
                        active
                          ? "bg-sky-500/15 border-sky-500/60 text-slate-100"
                          : "bg-slate-950/50 border-slate-800 text-slate-300 hover:border-slate-700"
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-medium">{meta.title}</span>
                        {serverProf && (
                          <span className="font-mono text-[10px] text-sky-300">
                            CR {serverProf.consistency_ratio.toFixed(3)}
                          </span>
                        )}
                      </div>
                      <p className="text-[11px] text-slate-400 mt-0.5">
                        {meta.summary}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>

            <button
              type="button"
              onClick={() => setSimulationDrawer(true)}
              className="w-full rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600/70 px-3 py-2 text-xs font-medium text-slate-100 transition-colors flex items-center justify-center gap-2"
            >
              <FlaskConical className="w-4 h-4 text-sky-400" />
              Scenario & Hazard Simulator
            </button>

            {activePreset && (
              <p className="text-[11px] text-amber-300 text-center font-mono">
                Simulated preset: {activePreset}
              </p>
            )}
          </>
        )}
      </div>
    </aside>
  );
}
