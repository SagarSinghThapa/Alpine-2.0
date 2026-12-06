"use client";

import React from "react";
import { RotateCcw, ShieldAlert, X } from "lucide-react";
import { useAlpineStore, type SimulationPreset } from "@/lib/store";
import type { RiskLevel } from "@/lib/types";

const PRESETS: { id: SimulationPreset; title: string; subtitle: string }[] = [
  {
    id: "pristine_summer",
    title: "Pristine Summer",
    subtitle: "June · Clear sky · Pass open",
  },
  {
    id: "mid_winter_blizzard",
    title: "Mid-Winter Blizzard",
    subtitle: "Jan · -12°C · 65 km/h · Pass CLOSED",
  },
  {
    id: "unseasonal_july_freeze",
    title: "Unseasonal July Freeze",
    subtitle: "July · 1°C · Heavy precip anomaly",
  },
  {
    id: "dense_cloud_obscuration",
    title: "Dense Cloud Obscuration",
    subtitle: "Aug · 65% cloud → DATA_INSUFFICIENT",
  },
  {
    id: "closed_pass_emergency",
    title: "Closed Pass Emergency",
    subtitle: "May · Pass CLOSED · Active landslide",
  },
];

export function SimulationDrawer() {
  const open = useAlpineStore((s) => s.simulationDrawerOpen);
  const activePreset = useAlpineStore((s) => s.activePreset);
  const terrainOverride = useAlpineStore((s) => s.terrainOverride);
  const weatherOverride = useAlpineStore((s) => s.weatherOverride);
  const roadOverride = useAlpineStore((s) => s.roadOverride);

  const setSimulationDrawer = useAlpineStore((s) => s.setSimulationDrawer);
  const applyPreset = useAlpineStore((s) => s.applyPreset);
  const setTelemetryOverrides = useAlpineStore((s) => s.setTelemetryOverrides);
  const resetOverrides = useAlpineStore((s) => s.resetOverrides);

  if (!open) return null;

  const passClosed = roadOverride?.pass_status === "CLOSED";
  const activeLandslide = Boolean(roadOverride?.active_landslide);
  const blizzardWarning = Boolean(weatherOverride?.blizzard_warning);
  const avalancheRisk = (weatherOverride?.avalanche_risk || "LOW") as RiskLevel;
  const cloudPct = Math.round((terrainOverride?.cloud_fraction ?? 0.1) * 100);

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/50 backdrop-blur-sm">
      <div
        role="dialog"
        aria-label="Scenario Simulation Drawer"
        className="h-full w-full max-w-[380px] bg-[#0a0e27]/95 backdrop-blur-xl border-l border-white/15 p-5 overflow-y-auto shadow-2xl space-y-5"
      >
        <div className="flex items-center justify-between pb-3 border-b border-white/10">
          <div className="flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-amber-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              Scenario Simulator
            </h2>
          </div>
          <button
            type="button"
            aria-label="Close simulation drawer"
            onClick={() => setSimulationDrawer(false)}
            className="p-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-slate-300"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <p className="text-[11px] text-amber-200/80 bg-amber-950/40 border border-amber-500/30 rounded-lg p-2.5">
          Simulated telemetry overrides — used to verify Phase 10 safety clamps
          and uncertainty gating. Not live sensor observations.
        </p>

        {/* Presets */}
        <div className="space-y-2">
          <h3 className="text-xs font-medium text-slate-300">
            5 Preset Scenarios
          </h3>
          <div className="space-y-1.5">
            {PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => applyPreset(p.id)}
                className={`w-full text-left rounded-lg px-3 py-2 border transition-colors ${
                  activePreset === p.id
                    ? "bg-alpine-cyan/20 border-alpine-cyan text-slate-100"
                    : "bg-white/5 border-white/10 text-slate-300 hover:border-white/25"
                }`}
              >
                <div className="text-xs font-semibold">{p.title}</div>
                <div className="text-[11px] text-slate-400">{p.subtitle}</div>
              </button>
            ))}
          </div>
        </div>

        {/* Manual Acute Hazard Overrides */}
        <div className="space-y-3 pt-2 border-t border-white/10">
          <h3 className="text-xs font-medium text-slate-300">
            Manual Acute Hazard Overrides
          </h3>

          <label className="flex items-center justify-between rounded-lg bg-white/5 border border-white/10 px-3 py-2 text-xs cursor-pointer">
            <span>Mountain Pass Closed</span>
            <input
              type="checkbox"
              checked={passClosed}
              onChange={(e) =>
                setTelemetryOverrides({
                  road: {
                    ...(roadOverride || {}),
                    pass_status: e.target.checked ? "CLOSED" : "OPEN",
                  },
                })
              }
              className="accent-rose-500 w-4 h-4"
            />
          </label>

          <label className="flex items-center justify-between rounded-lg bg-white/5 border border-white/10 px-3 py-2 text-xs cursor-pointer">
            <span>Active Landslide Blockage</span>
            <input
              type="checkbox"
              checked={activeLandslide}
              onChange={(e) =>
                setTelemetryOverrides({
                  road: {
                    ...(roadOverride || {}),
                    active_landslide: e.target.checked,
                  },
                })
              }
              className="accent-rose-500 w-4 h-4"
            />
          </label>

          <label className="flex items-center justify-between rounded-lg bg-white/5 border border-white/10 px-3 py-2 text-xs cursor-pointer">
            <span>Blizzard Warning Active</span>
            <input
              type="checkbox"
              checked={blizzardWarning}
              onChange={(e) =>
                setTelemetryOverrides({
                  weather: {
                    temperature_c: weatherOverride?.temperature_c ?? 5.0,
                    wind_speed_kmh: weatherOverride?.wind_speed_kmh ?? 25.0,
                    ...(weatherOverride || {}),
                    blizzard_warning: e.target.checked,
                  },
                })
              }
              className="accent-rose-500 w-4 h-4"
            />
          </label>

          <div className="space-y-1">
            <label
              htmlFor="avalanche-select"
              className="block text-xs text-slate-300"
            >
              Avalanche Risk Level
            </label>
            <select
              id="avalanche-select"
              value={avalancheRisk}
              onChange={(e) =>
                setTelemetryOverrides({
                  weather: {
                    temperature_c: weatherOverride?.temperature_c ?? 5.0,
                    wind_speed_kmh: weatherOverride?.wind_speed_kmh ?? 25.0,
                    ...(weatherOverride || {}),
                    avalanche_risk: e.target.value as RiskLevel,
                  },
                })
              }
              className="w-full rounded-lg bg-slate-900 border border-white/15 px-3 py-2 text-xs text-slate-100"
            >
              <option value="LOW">LOW</option>
              <option value="MODERATE">MODERATE</option>
              <option value="HIGH">HIGH (Triggers Clamp)</option>
              <option value="EXTREME">EXTREME (Triggers Clamp)</option>
            </select>
          </div>

          <div className="space-y-1">
            <div className="flex justify-between text-xs">
              <span className="text-slate-300">Cloud Obscuration Fraction</span>
              <span className="font-mono text-alpine-cyan">{cloudPct}%</span>
            </div>
            <input
              type="range"
              aria-label="Simulated cloud fraction"
              min={0}
              max={100}
              value={cloudPct}
              onChange={(e) =>
                setTelemetryOverrides({
                  terrain: {
                    ...(terrainOverride || {}),
                    cloud_fraction: Number(e.target.value) / 100,
                  },
                })
              }
              className="w-full accent-alpine-cyan cursor-pointer h-1.5 bg-white/10 rounded-lg"
            />
          </div>
        </div>

        {/* Reset */}
        <button
          type="button"
          onClick={resetOverrides}
          className="w-full rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600 px-3 py-2 text-xs font-medium text-slate-100 flex items-center justify-center gap-2"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          Reset All Overrides to Baseline
        </button>
      </div>
    </div>
  );
}
