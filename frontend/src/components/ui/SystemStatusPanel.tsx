"use client";

import React from "react";
import { Cpu, Server } from "lucide-react";
import { useHealthQuery } from "@/lib/queries";

export function SystemStatusPanel() {
  const { data, isLoading, isError } = useHealthQuery();

  if (isLoading) {
    return (
      <div className="h-24 rounded-lg bg-slate-800/50 animate-pulse" />
    );
  }

  if (isError || !data) {
    return (
      <div className="rounded-lg bg-amber-950/30 border border-amber-500/30 p-3 text-xs text-amber-200">
        Backend diagnostics unavailable. Start FastAPI on port 8000.
      </div>
    );
  }

  return (
    <div className="space-y-3 text-xs">
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
        <div className="rounded-lg bg-slate-800/60 border border-slate-700/50 p-2.5">
          <div className="text-[11px] text-slate-400 flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-sky-400" />
            Compute Device
          </div>
          <div className="mt-1 font-medium text-slate-100 truncate">
            {data.device}
          </div>
        </div>
        <div className="rounded-lg bg-slate-800/60 border border-slate-700/50 p-2.5">
          <div className="text-[11px] text-slate-400 flex items-center gap-1.5">
            <Server className="w-3.5 h-3.5 text-sky-400" />
            API Version & Uptime
          </div>
          <div className="mt-1 font-mono text-slate-100">
            v{data.version} · {data.uptime_seconds.toFixed(0)}s
          </div>
        </div>
        <div className="rounded-lg bg-slate-800/60 border border-slate-700/50 p-2.5">
          <div className="text-[11px] text-slate-400">Tile Cache Path</div>
          <div className="mt-1 font-mono text-slate-300 truncate">
            {data.tile_cache_path}
          </div>
        </div>
      </div>

      <div className="flex flex-wrap gap-2">
        {Object.entries(data.engines).map(([name, state]) => (
          <span
            key={name}
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-800/70 border border-slate-700/50 px-2.5 py-1 text-[11px] text-slate-200"
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                state === "READY" ? "bg-emerald-400" : "bg-amber-400"
              }`}
            />
            <span className="capitalize">{name.replace(/_/g, " ")}:</span>
            <span className="font-mono text-slate-400">{state}</span>
          </span>
        ))}
      </div>
    </div>
  );
}
