"use client";

import React from "react";
import { ShieldAlert, ShieldCheck } from "lucide-react";
import type { SuitabilityDiagnostic, VerdictEnum } from "@/lib/types";

interface DiagnosticLedgerProps {
  diagnostics: SuitabilityDiagnostic;
  provenance: Record<string, string>;
  narrative: string;
  verdict: VerdictEnum;
  finalScore: number;
}

export function DiagnosticLedger({
  diagnostics,
  provenance,
  narrative,
  verdict,
  finalScore,
}: DiagnosticLedgerProps) {
  const provenanceEntries = Object.entries(provenance || {});

  return (
    <div className="space-y-3 text-xs">
      {/* Waterfall Deduction Ledger */}
      <div className="rounded-lg bg-black/25 border border-white/10 p-3 space-y-2">
        <div className="flex items-center justify-between">
          <span className="text-slate-300">Raw AHP Weighted Score (S_raw)</span>
          <span className="font-mono font-semibold text-slate-100">
            {diagnostics.raw_score.toFixed(1)} pts
          </span>
        </div>

        <div className="flex items-center justify-between">
          <span className="text-slate-400">
            Shannon Entropy Deduction (−ΔS_unc)
          </span>
          <span
            className={`font-mono ${
              diagnostics.uncertainty_deduction > 0
                ? "text-amber-400"
                : "text-slate-500"
            }`}
          >
            -{diagnostics.uncertainty_deduction.toFixed(1)} pts
          </span>
        </div>

        <div className="flex items-center justify-between">
          <span className="text-slate-400">
            Cloud Obscuration Deduction (−ΔS_cloud)
          </span>
          <span
            className={`font-mono ${
              diagnostics.cloud_deduction > 0
                ? "text-amber-400"
                : "text-slate-500"
            }`}
          >
            -{diagnostics.cloud_deduction.toFixed(1)} pts
          </span>
        </div>

        <div className="flex items-center justify-between pt-1">
          <span className="text-slate-300">Acute Hazard Safety Clamp</span>
          {diagnostics.acute_clamp_applied ? (
            <span className="inline-flex items-center gap-1 rounded bg-rose-500/20 border border-rose-500/40 px-2 py-0.5 text-[10px] font-semibold text-rose-300">
              <ShieldAlert className="w-3 h-3" />
              TRIGGERED (≤ 20.0)
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 border border-emerald-500/30 px-2 py-0.5 text-[10px] text-emerald-300">
              <ShieldCheck className="w-3 h-3" />
              NOT TRIGGERED
            </span>
          )}
        </div>

        {diagnostics.acute_clamp_applied &&
          diagnostics.acute_clamp_reasons.length > 0 && (
            <ul className="list-disc list-inside text-[11px] text-rose-300/90 pl-1 space-y-0.5">
              {diagnostics.acute_clamp_reasons.map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>
          )}

        <div className="border-t border-white/10 pt-2 flex items-center justify-between">
          <span className="font-orbitron uppercase tracking-wider text-slate-200">
            Final Suitability (S_final)
          </span>
          <span className="font-orbitron font-bold text-sm text-alpine-cyan">
            {finalScore.toFixed(1)} ({verdict})
          </span>
        </div>
      </div>

      {/* Data Provenance */}
      <div className="flex flex-wrap gap-1.5">
        {provenanceEntries.map(([domain, source]) => {
          const isFallback = source.includes("FALLBACK");
          return (
            <span
              key={domain}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10px] border ${
                isFallback
                  ? "bg-slate-800/80 border-white/10 text-slate-300"
                  : "bg-alpine-cyan/15 border-alpine-cyan/40 text-cyan-200"
              }`}
            >
              <span className="uppercase text-slate-400">{domain}:</span>
              <span className="font-mono">{source}</span>
            </span>
          );
        })}
      </div>

      {/* Narrative Advisory */}
      <div className="rounded-lg bg-white/5 border border-white/10 p-2.5 text-[11px] leading-relaxed text-slate-200">
        {narrative}
      </div>
    </div>
  );
}
