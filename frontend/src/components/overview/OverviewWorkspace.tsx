"use client";

import React, { useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Bot,
  Compass,
  Database,
  Layers,
  Navigation,
  Server,
} from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { SystemStatusPanel } from "@/components/ui/SystemStatusPanel";
import { useStudyRegionsQuery } from "@/lib/queries";

export type WorkspaceId =
  | "overview"
  | "terrain"
  | "suitability"
  | "gps"
  | "assistant";

interface PipelineStage {
  id: string;
  title: string;
  status: "VERIFIED" | "IMPLEMENTED" | "EXPERIMENTAL" | "BLOCKED";
  branch: "runtime" | "offline";
  inputs: string;
  outputs: string;
  summary: string;
}

const PIPELINE_STAGES: PipelineStage[] = [
  {
    id: "acq",
    title: "1. Satellite Acquisition",
    status: "VERIFIED",
    branch: "runtime",
    inputs: "PlanetScope Dove Classic (4-band) & SuperDove (8-band)",
    outputs: "17 composites + 9 SuperDove strips",
    summary: "Raw GeoTIFF archives across Manali, Munsyari, Darjeeling, and Ooty.",
  },
  {
    id: "reg",
    title: "2. Canonical Registry",
    status: "VERIFIED",
    branch: "runtime",
    inputs: "scenes.json, strips.json",
    outputs: "WGS84 bounds, CRS, SHA256 provenance",
    summary: "Phase 1 registry isolates duplicates and enforces exact scene metadata.",
  },
  {
    id: "prep",
    title: "3. Geospatial Preprocessing",
    status: "VERIFIED",
    branch: "runtime",
    inputs: "Windowed Rasterio reads (224×224)",
    outputs: "Sensor-routed RGB / 8-band tensors",
    summary: "Out-of-core windowed streaming without loading full rasters into RAM.",
  },
  {
    id: "udm2",
    title: "4. UDM2 Quality Assessment",
    status: "VERIFIED",
    branch: "runtime",
    inputs: "8-band UDM2 quality masks",
    outputs: "Snow/cloud/shadow/haze indicators",
    summary: "Quality auditing only; strictly excluded from neural network inputs.",
  },
  {
    id: "gt",
    title: "5. Ground Truth & Splits",
    status: "VERIFIED",
    branch: "offline",
    inputs: "562 harmonized reviews (156 locked test)",
    outputs: ">= 2.0 km spatial-buffer splits",
    summary: "Leakage-aware dataset splitting; Manali March quarantined.",
  },
  {
    id: "swin",
    title: "6. Multispectral Swin",
    status: "EXPERIMENTAL",
    branch: "runtime",
    inputs: "Adapted RGB + Sobel ridge override",
    outputs: "6-class logits (T*=2.3315, tau*=0.34)",
    summary: "Phase 6.4 historical checkpoint (34.62% acc, 0.1326 Macro-F1).",
  },
  {
    id: "train",
    title: "7. Training & Evaluation",
    status: "BLOCKED",
    branch: "offline",
    inputs: "197 train samples (2 classes only)",
    outputs: "Halted by LabelSufficiencyGate",
    summary: "Full 6-class training blocked until all 6 classes have sufficient verified labels.",
  },
  {
    id: "infer",
    title: "8. Sliding-Window Inference",
    status: "IMPLEMENTED",
    branch: "runtime",
    inputs: "224×224 patches, stride 112, Hann window",
    outputs: "Classified COG, Entropy COG, Slippy tiles",
    summary: "Disk-backed memmap accumulation + blockwise COG export.",
  },
  {
    id: "ahp",
    title: "9. AHP Suitability",
    status: "VERIFIED",
    branch: "runtime",
    inputs: "4-criteria AHP + 10-yr climate baselines",
    outputs: "0–100 score, deductions & hazard clamps",
    summary: "Advisory only; non-overridable acute hazard clamps (<= 20.0).",
  },
  {
    id: "gps_ai",
    title: "10. GPS & Grounded AI",
    status: "IMPLEMENTED",
    branch: "runtime",
    inputs: "IndexedDB GPS + sandboxed Phase 10/11 tools",
    outputs: "GPX 1.1 export + safety-gated answers",
    summary: "Deterministic tool-calling assistant (no ungrounded LLM claims).",
  },
];

const STATUS_BADGE: Record<PipelineStage["status"], string> = {
  VERIFIED: "bg-emerald-500/15 border-emerald-500/40 text-emerald-300",
  IMPLEMENTED: "bg-sky-500/15 border-sky-500/40 text-sky-300",
  EXPERIMENTAL: "bg-amber-500/15 border-amber-500/40 text-amber-300",
  BLOCKED: "bg-rose-500/15 border-rose-500/40 text-rose-300",
};

export function OverviewWorkspace({
  onNavigate,
}: {
  onNavigate: (ws: WorkspaceId) => void;
}) {
  const [selectedStage, setSelectedStage] = useState<PipelineStage>(
    PIPELINE_STAGES[5]
  );
  const { data: studyRegions } = useStudyRegionsQuery();
  const totalScenes =
    studyRegions?.reduce((acc, r) => acc + r.scene_count, 0) ?? 17;

  return (
    <div className="space-y-6">
      {/* Hero Summary */}
      <GlassCard
        title="Alpine Explorer 2.0 — Scientific Geospatial Intelligence"
        subtitle="Multispectral Himalayan Terrain Analysis, Uncertainty Quantification & Explainable Travel Suitability"
        icon={<Database className="w-4 h-4" />}
      >
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
          <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-3">
            <div className="text-slate-400">Study Regions</div>
            <div className="text-base font-semibold text-slate-100 mt-0.5">
              4 Regions ({totalScenes} scenes)
            </div>
            <div className="text-[11px] text-slate-500">
              Manali · Munsyari · Darjeeling · Ooty
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-3">
            <div className="text-slate-400">Ground Truth & Strips</div>
            <div className="text-base font-semibold text-slate-100 mt-0.5">
              562 Labels · 9 Strips
            </div>
            <div className="text-[11px] text-slate-500">
              156 Locked Test · 2.0 km Buffer
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-3">
            <div className="text-slate-400">Model Readiness</div>
            <div className="text-base font-semibold text-amber-300 mt-0.5">
              EXPERIMENTAL (6.4)
            </div>
            <div className="text-[11px] text-slate-500">
              34.62% Acc · 0.1326 Macro-F1
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-3">
            <div className="text-slate-400">6-Class Training</div>
            <div className="text-base font-semibold text-rose-300 mt-0.5">
              BLOCKED
            </div>
            <div className="text-[11px] text-slate-500">
              Gated by LabelSufficiencyGate
            </div>
          </div>
        </div>
      </GlassCard>

      {/* Interactive End-to-End Architecture Pipeline */}
      <GlassCard
        title="End-to-End Scientific Architecture Pipeline"
        subtitle="Click any stage to inspect inputs, outputs, and verification status (Training/Eval is an offline development branch)"
      >
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
          {PIPELINE_STAGES.map((st) => {
            const active = selectedStage.id === st.id;
            return (
              <button
                key={st.id}
                type="button"
                onClick={() => setSelectedStage(st)}
                className={`text-left rounded-lg p-2.5 border transition-colors ${
                  active
                    ? "bg-sky-500/15 border-sky-400/60"
                    : "bg-slate-950/60 border-slate-800 hover:border-slate-700"
                }`}
              >
                <div className="flex items-center justify-between gap-1 mb-1">
                  <span className="text-[10px] font-mono uppercase text-slate-400">
                    {st.branch === "offline" ? "Offline Dev" : "Runtime"}
                  </span>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[9px] font-semibold border ${STATUS_BADGE[st.status]}`}
                  >
                    {st.status}
                  </span>
                </div>
                <div className="text-xs font-medium text-slate-100">
                  {st.title}
                </div>
              </button>
            );
          })}
        </div>

        <div className="mt-4 rounded-lg bg-slate-950/80 border border-slate-800 p-3.5 text-xs space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="font-semibold text-slate-100">
              {selectedStage.title}
            </span>
            <span
              className={`rounded px-2 py-0.5 text-[10px] font-semibold border ${STATUS_BADGE[selectedStage.status]}`}
            >
              {selectedStage.status}
            </span>
          </div>
          <p className="text-slate-300">{selectedStage.summary}</p>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1 text-[11px] text-slate-400">
            <div>
              <strong className="text-slate-300">Inputs:</strong>{" "}
              {selectedStage.inputs}
            </div>
            <div>
              <strong className="text-slate-300">Outputs:</strong>{" "}
              {selectedStage.outputs}
            </div>
          </div>
        </div>
      </GlassCard>

      {/* Workspace Navigation Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {[
          {
            id: "terrain" as WorkspaceId,
            title: "Terrain Analysis",
            desc: "Out-of-core Swin inference, RGB/UDM2/entropy layers & km² stats",
            icon: <Layers className="w-4 h-4 text-sky-400" />,
          },
          {
            id: "suitability" as WorkspaceId,
            title: "Environmental Suitability",
            desc: "AHP corridors, 10-yr climate norms, sensitivity & hazard clamps",
            icon: <Compass className="w-4 h-4 text-sky-400" />,
          },
          {
            id: "gps" as WorkspaceId,
            title: "GPS Navigation",
            desc: "Offline IndexedDB breadcrumb tracking, return track & GPX 1.1",
            icon: <Navigation className="w-4 h-4 text-sky-400" />,
          },
          {
            id: "assistant" as WorkspaceId,
            title: "Grounded Assistant",
            desc: "Deterministic sandboxed tool-calling & safety override refusals",
            icon: <Bot className="w-4 h-4 text-sky-400" />,
          },
        ].map((card) => (
          <button
            key={card.id}
            type="button"
            onClick={() => onNavigate(card.id)}
            className="text-left rounded-xl bg-slate-900/75 border border-slate-700/40 hover:border-sky-500/50 p-4 transition-colors space-y-2"
          >
            <div className="flex items-center justify-between">
              {card.icon}
              <ArrowRight className="w-3.5 h-3.5 text-slate-400" />
            </div>
            <div className="text-sm font-semibold text-slate-100">
              {card.title}
            </div>
            <p className="text-xs text-slate-400">{card.desc}</p>
          </button>
        ))}
      </div>

      {/* Scientific Limitations & System Status */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <GlassCard
          title="Key Scientific Limitations"
          icon={<AlertTriangle className="w-4 h-4 text-amber-400" />}
        >
          <ul className="list-disc list-inside space-y-1.5 text-xs text-slate-300">
            <li>
              Phase 6.4 checkpoint is <strong>EXPERIMENTAL</strong> (34.62% acc,
              10.59% snow precision, 90.00% snow recall) and shows snow-class
              dominance.
            </li>
            <li>
              Full 6-class supervised training is blocked by{" "}
              <span className="font-mono">LabelSufficiencyGate</span>.
            </li>
            <li>
              10-year climate baselines exist only for AHP corridors (Manali,
              Solang Valley, Rohtang Pass, Leh-Manali), not Munsyari/Darjeeling/Ooty.
            </li>
            <li>
              PlanetScope imagery is © Planet Labs PBC (internal research display
              only; redistribution prohibited).
            </li>
          </ul>
        </GlassCard>

        <GlassCard
          title="System & Compute Diagnostics"
          subtitle="FastAPI Engine Readiness & Hardware Telemetry"
          icon={<Server className="w-4 h-4" />}
        >
          <SystemStatusPanel />
        </GlassCard>
      </div>
    </div>
  );
}
