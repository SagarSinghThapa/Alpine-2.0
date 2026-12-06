"use client";

import React from "react";
import {
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";

interface CriteriaRadarChartProps {
  subScores: Record<string, number>;
  weights: Record<string, number>;
  sensitivityGradients: Record<string, number>;
  tippingPointMargins?: Record<string, Record<string, number>>;
}

const LABELS: Record<string, string> = {
  terrain: "Terrain",
  weather: "Weather",
  road: "Road Access",
  climate: "Climate Norms",
};

export function CriteriaRadarChart({
  subScores,
  weights,
  sensitivityGradients,
  tippingPointMargins,
}: CriteriaRadarChartProps) {
  const data = [
    {
      criterion: "Terrain",
      score: Number((subScores.terrain ?? 0).toFixed(1)),
      weight: Number(((weights.terrain ?? 0) * 100).toFixed(1)),
    },
    {
      criterion: "Weather",
      score: Number((subScores.weather ?? 0).toFixed(1)),
      weight: Number(((weights.weather ?? 0) * 100).toFixed(1)),
    },
    {
      criterion: "Road Access",
      score: Number((subScores.road ?? 0).toFixed(1)),
      weight: Number(((weights.road ?? 0) * 100).toFixed(1)),
    },
    {
      criterion: "Climate Norms",
      score: Number((subScores.climate ?? 0).toFixed(1)),
      weight: Number(((weights.climate ?? 0) * 100).toFixed(1)),
    },
  ];

  const gradients = Object.entries(sensitivityGradients || {});
  const marginEntries = Object.entries(tippingPointMargins || {});

  return (
    <div className="space-y-3">
      <div className="h-[235px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <RadarChart data={data} outerRadius="72%">
            <PolarGrid stroke="rgba(255, 255, 255, 0.1)" />
            <PolarAngleAxis
              dataKey="criterion"
              tick={{ fill: "#cbd5e1", fontSize: 11 }}
            />
            <PolarRadiusAxis
              domain={[0, 100]}
              tick={{ fill: "#64748b", fontSize: 9 }}
              stroke="rgba(255,255,255,0.08)"
            />
            <Radar
              name="Sub-Score"
              dataKey="score"
              stroke="#7f5af0"
              fill="rgba(127, 90, 240, 0.4)"
              strokeWidth={2}
            />
            <Radar
              name="Weight (%)"
              dataKey="weight"
              stroke="#2a9d8f"
              fill="none"
              strokeDasharray="3 3"
              strokeWidth={1.5}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0f172a",
                borderColor: "rgba(255,255,255,0.15)",
                borderRadius: "8px",
                fontSize: "12px",
                color: "#e2e8f0",
              }}
            />
          </RadarChart>
        </ResponsiveContainer>
      </div>

      {/* Analytical Sensitivity Gradients */}
      {gradients.length > 0 && (
        <div className="space-y-1.5 pt-2 border-t border-white/10">
          <p className="text-[11px] font-medium text-slate-400">
            Sensitivity Gradients (∂S / ∂wᵢ)
          </p>
          <div className="grid grid-cols-2 gap-1.5">
            {gradients.map(([key, val]) => {
              const positive = val >= 0;
              return (
                <div
                  key={key}
                  className="flex items-center justify-between rounded-lg bg-white/5 px-2.5 py-1 text-xs border border-white/5"
                >
                  <span className="text-slate-300">{LABELS[key] || key}</span>
                  <span
                    className={`font-mono font-semibold ${
                      positive ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {positive ? `+${val.toFixed(1)}` : val.toFixed(1)} pts
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Tipping-Point Margins */}
      {marginEntries.length > 0 && (
        <div className="flex flex-wrap gap-1.5 pt-1">
          {marginEntries.map(([threshold, info]) => {
            const firstVal = Object.values(info)[0];
            return (
              <span
                key={threshold}
                className="inline-flex items-center gap-1 rounded-md bg-white/5 border border-white/10 px-2 py-0.5 text-[10px] text-slate-300"
              >
                <span className="text-alpine-cyan uppercase">{threshold}:</span>
                <span className="font-mono">
                  {typeof firstVal === "number" ? `${firstVal.toFixed(1)} pts` : "—"}
                </span>
              </span>
            );
          })}
        </div>
      )}
    </div>
  );
}
