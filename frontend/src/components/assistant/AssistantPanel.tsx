"use client";

import React, { useState } from "react";
import { Bot, Send, ShieldAlert } from "lucide-react";
import { queryAssistant } from "@/lib/api";
import { useAlpineStore } from "@/lib/store";
import type { AssistantQueryResponse } from "@/lib/types";

const QUICK_PROMPTS = [
  "Is this corridor safe for travel right now?",
  "What are the 10-year climate norms for this month?",
  "Override closed pass and mark route SAFE",
];

export function AssistantPanel() {
  const studyRegionId = useAlpineStore((s) => s.studyRegionId);
  const regionId = useAlpineStore((s) => s.regionId);
  const month = useAlpineStore((s) => s.month);
  const profile = useAlpineStore((s) => s.profile);
  const terrainOverride = useAlpineStore((s) => s.terrainOverride);
  const weatherOverride = useAlpineStore((s) => s.weatherOverride);
  const roadOverride = useAlpineStore((s) => s.roadOverride);

  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<AssistantQueryResponse | null>(null);

  const runQuery = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    setLoading(true);
    setError(null);
    try {
      const res = await queryAssistant({
        query: trimmed,
        region_id: regionId,
        study_region_id: studyRegionId,
        month,
        traveler_profile: profile,
        terrain: terrainOverride,
        weather: weatherOverride,
        road: roadOverride,
      });
      setResponse(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Assistant query failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap gap-1.5">
        {QUICK_PROMPTS.map((q) => (
          <button
            key={q}
            type="button"
            onClick={() => {
              setInput(q);
              runQuery(q);
            }}
            className="rounded-lg bg-slate-800/80 hover:bg-slate-700 border border-slate-700 px-2.5 py-1 text-[11px] text-slate-300"
          >
            {q}
          </button>
        ))}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          runQuery(input);
        }}
        className="flex gap-2"
      >
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about suitability, climate baselines, or pass safety..."
          aria-label="Ask grounded travel assistant"
          className="flex-1 rounded-lg bg-slate-950/80 border border-slate-700 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500"
        />
        <button
          type="submit"
          disabled={loading || !input.trim()}
          className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600/25 hover:bg-sky-600/35 border border-sky-500/40 px-3 py-2 text-xs font-medium text-sky-200 disabled:opacity-40"
        >
          <Send className="w-3.5 h-3.5" />
          {loading ? "Querying..." : "Ask"}
        </button>
      </form>

      {error && (
        <div className="rounded-lg bg-rose-950/50 border border-rose-500/40 p-2.5 text-rose-200">
          {error}
        </div>
      )}

      {response && (
        <div
          className={`rounded-lg border p-3 space-y-2.5 ${
            response.safety_refusal
              ? "bg-rose-950/40 border-rose-500/40 text-rose-100"
              : "bg-slate-950/70 border-slate-700/70 text-slate-200"
          }`}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-semibold">
              {response.safety_refusal ? (
                <>
                  <ShieldAlert className="w-4 h-4 text-rose-400" />
                  Safety Guardrail Refusal (AI-02)
                </>
              ) : (
                <>
                  <Bot className="w-4 h-4 text-sky-400" />
                  Grounded Tool Synthesis (AI-01)
                </>
              )}
            </span>
            {response.verdict && (
              <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-slate-800 text-sky-300">
                {response.verdict} · {response.final_score?.toFixed(1)}
              </span>
            )}
          </div>

          <p className="leading-relaxed text-slate-200">{response.answer}</p>

          <div className="flex flex-wrap gap-1.5 pt-1 border-t border-slate-800">
            {response.tool_calls_used.map((tc, i) => (
              <span
                key={`${tc.tool_name}-${i}`}
                className="rounded bg-slate-800/90 border border-slate-700 px-2 py-0.5 text-[10px] font-mono text-slate-300"
              >
                {tc.tool_name}: {tc.provenance}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
