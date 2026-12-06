"use client";

import React from "react";
import type { VerdictEnum } from "@/lib/types";

interface AltimeterGaugeProps {
  score: number;
  verdict: VerdictEnum;
  loading?: boolean;
}

const VERDICT_COLORS: Record<VerdictEnum, string> = {
  SAFE: "#2a9d8f",
  CAUTION: "#e9c46a",
  HAZARDOUS: "#e76f51",
  DATA_INSUFFICIENT: "#9d4edd",
};

const CIRCUMFERENCE = 377; // pi * 120

export function AltimeterGauge({
  score,
  verdict,
  loading = false,
}: AltimeterGaugeProps) {
  const clamped = Math.max(0, Math.min(100, Number.isFinite(score) ? score : 0));
  const offset = CIRCUMFERENCE * (1 - clamped / 100);
  const rotation = -90 + (clamped / 100) * 180;
  const color = VERDICT_COLORS[verdict] || "#06b6d4";

  const ticks = Array.from({ length: 11 }, (_, i) => {
    const val = i * 10;
    const angleDeg = -180 + (val / 100) * 180;
    const rad = (angleDeg * Math.PI) / 180;
    const isMajor = val % 20 === 0;
    const rOuter = 120;
    const rInner = isMajor ? 104 : 111;
    const rText = 90;
    return {
      val,
      isMajor,
      x1: 150 + rInner * Math.cos(rad),
      y1: 170 + rInner * Math.sin(rad),
      x2: 150 + rOuter * Math.cos(rad),
      y2: 170 + rOuter * Math.sin(rad),
      tx: 150 + rText * Math.cos(rad),
      ty: 170 + rText * Math.sin(rad),
    };
  });

  return (
    <div className="flex flex-col items-center justify-center">
      <svg
        viewBox="0 0 300 205"
        className={`w-full max-w-[290px] transition-opacity duration-300 ${
          loading ? "opacity-50" : "opacity-100"
        }`}
        role="img"
        aria-label={`Suitability score ${clamped.toFixed(1)}, verdict ${verdict}`}
      >
        <defs>
          <linearGradient id="arcGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#e76f51" />
            <stop offset="45%" stopColor="#e9c46a" />
            <stop offset="75%" stopColor="#2a9d8f" />
            <stop offset="100%" stopColor="#2a9d8f" />
          </linearGradient>
        </defs>

        {/* Background Track */}
        <path
          d="M 30 170 A 120 120 0 0 1 270 170"
          fill="none"
          stroke="#1e2238"
          strokeWidth="20"
          strokeLinecap="round"
        />

        {/* Active Progress Arc */}
        <path
          d="M 30 170 A 120 120 0 0 1 270 170"
          fill="none"
          stroke="url(#arcGrad)"
          strokeWidth="20"
          strokeLinecap="round"
          strokeDasharray={CIRCUMFERENCE}
          strokeDashoffset={offset}
          style={{
            transition: "stroke-dashoffset 1.0s cubic-bezier(0.34, 1.56, 0.64, 1)",
          }}
        />

        {/* Tick Marks */}
        {ticks.map((t) => (
          <g key={t.val}>
            <line
              x1={t.x1}
              y1={t.y1}
              x2={t.x2}
              y2={t.y2}
              stroke={t.isMajor ? "#94a3b8" : "#475569"}
              strokeWidth={t.isMajor ? 2 : 1}
            />
            {t.isMajor && (
              <text
                x={t.tx}
                y={t.ty + 3}
                textAnchor="middle"
                fill="#94a3b8"
                fontSize="9"
                className="font-sans"
              >
                {t.val}
              </text>
            )}
          </g>
        ))}

        {/* Needle */}
        <g
          style={{
            transform: `translate(150px, 170px) rotate(${rotation}deg)`,
            transition: "transform 1.2s cubic-bezier(0.34, 1.56, 0.64, 1)",
          }}
        >
          <polygon points="-4,0 0,-102 4,0" fill="#f8fafc" />
          <circle cx="0" cy="0" r="8" fill={color} stroke="#0a0e27" strokeWidth="2.5" />
        </g>

        {/* Numeric Readout */}
        <text
          x="150"
          y="115"
          textAnchor="middle"
          fill="#f8fafc"
          fontSize="30"
          fontWeight="800"
          className="font-sans"
        >
          {clamped.toFixed(1)}
        </text>
        <text
          x="150"
          y="136"
          textAnchor="middle"
          fill="#94a3b8"
          fontSize="9"
          letterSpacing="1.8"
          className="font-inter"
        >
          SUITABILITY INDEX
        </text>

        {/* Verdict */}
        <text
          x="150"
          y="196"
          textAnchor="middle"
          fill={color}
          fontSize="13"
          fontWeight="700"
          letterSpacing="1.5"
          className="font-sans"
          style={{ filter: `drop-shadow(0 0 8px ${color})` }}
        >
          {verdict.replace("_", " ")}
        </text>
      </svg>

      <p className="text-[10px] text-slate-400 text-center mt-1">
        AHP suitability is advisory only — not a guarantee of travel safety.
      </p>
    </div>
  );
}
