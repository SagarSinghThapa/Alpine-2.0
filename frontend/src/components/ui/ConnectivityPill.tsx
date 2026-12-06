"use client";

import React from "react";
import { useHealthQuery } from "@/lib/queries";

export function ConnectivityPill() {
  const { data, isError, isLoading } = useHealthQuery();

  if (isLoading) {
    return (
      <span className="inline-flex items-center gap-2 rounded-full bg-slate-800/80 border border-slate-700 px-3 py-1 text-xs font-medium text-slate-400">
        <span className="w-2 h-2 rounded-full bg-slate-400" />
        Checking API
      </span>
    );
  }

  if (isError || !data || data.status !== "HEALTHY") {
    return (
      <span
        title="FastAPI backend unreachable"
        className="inline-flex items-center gap-2 rounded-full bg-amber-950/60 border border-amber-500/40 px-3 py-1 text-xs font-medium text-amber-300"
      >
        <span className="w-2 h-2 rounded-full bg-amber-400" />
        API Offline
      </span>
    );
  }

  return (
    <span
      title={`API v${data.version} · Healthy`}
      className="inline-flex items-center gap-2 rounded-full bg-emerald-950/50 border border-emerald-500/35 px-3 py-1 text-xs font-medium text-emerald-300"
    >
      <span className="w-2 h-2 rounded-full bg-emerald-400" />
      API Online
    </span>
  );
}
