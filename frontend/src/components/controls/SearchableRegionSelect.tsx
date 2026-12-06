"use client";

import React, { useEffect, useRef, useState } from "react";
import { Check, ChevronDown, Search } from "lucide-react";
import type { StudyRegionMetadata } from "@/lib/types";

interface SearchableRegionSelectProps {
  regions: StudyRegionMetadata[];
  value: string;
  onChange: (regionId: string) => void;
}

export function SearchableRegionSelect({
  regions,
  value,
  onChange,
}: SearchableRegionSelectProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const containerRef = useRef<HTMLDivElement | null>(null);

  const selected = regions.find((r) => r.region_id === value);
  const filtered = regions.filter((r) => {
    const q = query.trim().toLowerCase();
    if (!q) return true;
    return (
      r.name.toLowerCase().includes(q) ||
      r.state.toLowerCase().includes(q) ||
      r.region_id.toLowerCase().includes(q)
    );
  });

  useEffect(() => {
    const handleOutside = (e: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(e.target as Node)
      ) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, []);

  return (
    <div ref={containerRef} className="relative">
      <button
        type="button"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label="Select satellite study region"
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center justify-between rounded-lg bg-slate-950/80 border border-slate-700/70 px-3 py-2 text-left text-xs text-slate-100 hover:border-sky-500/60 focus:outline-none focus:ring-2 focus:ring-sky-500/40"
      >
        <div className="min-w-0">
          <div className="font-medium truncate">
            {selected ? selected.name : value}
          </div>
          {selected && (
            <div className="text-[11px] text-slate-400 truncate">
              {selected.state} · {selected.elevation_m}m ·{" "}
              {selected.scene_count} scenes
            </div>
          )}
        </div>
        <ChevronDown
          className={`w-4 h-4 text-slate-400 shrink-0 transition-transform ${
            open ? "rotate-180" : ""
          }`}
        />
      </button>

      {open && (
        <div className="absolute z-40 mt-1.5 w-full rounded-lg bg-slate-950 border border-slate-700 shadow-2xl overflow-hidden">
          <div className="flex items-center gap-2 px-2.5 py-2 border-b border-slate-800">
            <Search className="w-3.5 h-3.5 text-slate-400 shrink-0" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search Manali, Munsyari, Darjeeling, Ooty..."
              aria-label="Filter satellite study regions"
              autoFocus
              className="w-full bg-transparent text-xs text-slate-100 placeholder-slate-500 focus:outline-none"
            />
          </div>
          <ul role="listbox" className="max-h-52 overflow-y-auto py-1">
            {filtered.length === 0 ? (
              <li className="px-3 py-2 text-xs text-slate-500">
                No matching study region
              </li>
            ) : (
              filtered.map((r) => {
                const isSelected = r.region_id === value;
                return (
                  <li key={r.region_id}>
                    <button
                      type="button"
                      role="option"
                      aria-selected={isSelected}
                      onClick={() => {
                        onChange(r.region_id);
                        setOpen(false);
                        setQuery("");
                      }}
                      className={`w-full flex items-center justify-between px-3 py-2 text-left text-xs transition-colors ${
                        isSelected
                          ? "bg-sky-500/15 text-sky-200"
                          : "text-slate-200 hover:bg-slate-800/80"
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="font-medium">{r.name}</div>
                        <div className="text-[11px] text-slate-400">
                          {r.state} · {r.elevation_m}m · {r.scene_count} scenes
                        </div>
                      </div>
                      {isSelected && (
                        <Check className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                      )}
                    </button>
                  </li>
                );
              })
            )}
          </ul>
        </div>
      )}
    </div>
  );
}
