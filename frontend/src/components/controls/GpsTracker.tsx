"use client";

import React, { useEffect, useRef, useState } from "react";
import { Download, Navigation, Play, Square, Trash2, TriangleAlert } from "lucide-react";
import {
  clearBreadcrumbs,
  loadBreadcrumbs,
  saveBreadcrumb,
  serializeGpx11,
  type GpsBreadcrumb,
} from "@/lib/offline_gps";
import { useAlpineStore } from "@/lib/store";

const SIMULATED_STEP_OFFSET = 0.0025;

export function GpsTracker() {
  const gpsPoints = useAlpineStore((s) => s.gpsPoints);
  const studyRegionId = useAlpineStore((s) => s.studyRegionId);
  const setGpsPoints = useAlpineStore((s) => s.setGpsPoints);
  const addGpsPoint = useAlpineStore((s) => s.addGpsPoint);
  const clearGpsPoints = useAlpineStore((s) => s.clearGpsPoints);

  const [tracking, setTracking] = useState(false);
  const [backgroundWarning, setBackgroundWarning] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const watchIdRef = useRef<number | null>(null);
  const wakeLockRef = useRef<WakeLockSentinel | null>(null);
  const sessionIdRef = useRef<string>(`trk-${Date.now()}`);

  useEffect(() => {
    loadBreadcrumbs().then((saved) => {
      if (saved.length > 0) setGpsPoints(saved);
    });
  }, [setGpsPoints]);

  useEffect(() => {
    const onVisibility = () => {
      if (tracking && document.visibilityState === "hidden") {
        setBackgroundWarning(true);
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
  }, [tracking]);

  useEffect(() => {
    return () => {
      if (watchIdRef.current !== null && "geolocation" in navigator) {
        navigator.geolocation.clearWatch(watchIdRef.current);
      }
      if (wakeLockRef.current) {
        wakeLockRef.current.release().catch(() => undefined);
      }
    };
  }, []);

  const startTracking = async () => {
    if (!("geolocation" in navigator)) {
      setStatusMessage("Browser Geolocation API unavailable — use Simulated Step for desktop testing.");
      return;
    }

    setStatusMessage(null);
    setBackgroundWarning(false);
    setTracking(true);

    if ("wakeLock" in navigator) {
      try {
        wakeLockRef.current = await navigator.wakeLock.request("screen");
      } catch {
        // WakeLock optional; visibilitychange warning still guards backgrounding
      }
    }

    watchIdRef.current = navigator.geolocation.watchPosition(
      async (pos) => {
        const point: GpsBreadcrumb = {
          session_id: sessionIdRef.current,
          lat: pos.coords.latitude,
          lon: pos.coords.longitude,
          altitude_m: pos.coords.altitude,
          accuracy_m: pos.coords.accuracy,
          timestamp: new Date(pos.timestamp).toISOString(),
        };
        const saved = await saveBreadcrumb(point);
        addGpsPoint(saved);
      },
      (err) => {
        setStatusMessage(`GPS error (${err.code}): ${err.message}`);
        setTracking(false);
      },
      { enableHighAccuracy: true, maximumAge: 5000, timeout: 15000 }
    );
  };

  const stopTracking = () => {
    if (watchIdRef.current !== null && "geolocation" in navigator) {
      navigator.geolocation.clearWatch(watchIdRef.current);
      watchIdRef.current = null;
    }
    if (wakeLockRef.current) {
      wakeLockRef.current.release().catch(() => undefined);
      wakeLockRef.current = null;
    }
    setTracking(false);
  };

  const handleSimulatedStep = async () => {
    const last = gpsPoints[gpsPoints.length - 1];
    const baseLat = last ? last.lat : 32.2396;
    const baseLon = last ? last.lon : 77.1887;
    const point: GpsBreadcrumb = {
      session_id: sessionIdRef.current,
      lat: Number((baseLat + SIMULATED_STEP_OFFSET).toFixed(6)),
      lon: Number((baseLon + SIMULATED_STEP_OFFSET * 0.8).toFixed(6)),
      altitude_m: last?.altitude_m ? last.altitude_m + 18 : 2050,
      accuracy_m: 5.0,
      timestamp: new Date().toISOString(),
    };
    const saved = await saveBreadcrumb(point);
    addGpsPoint(saved);
    setStatusMessage("Recorded simulated GPS breadcrumb to IndexedDB.");
  };

  const handleExportGpx = () => {
    const xml = serializeGpx11(gpsPoints, `${studyRegionId} Offline Track`);
    const blob = new Blob([xml], { type: "application/gpx+xml" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${studyRegionId.toLowerCase()}_track.gpx`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleClear = async () => {
    await clearBreadcrumbs();
    clearGpsPoints();
    setStatusMessage("Cleared offline GPS track.");
  };

  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Navigation className="w-4 h-4 text-sky-400" />
          <span className="font-medium text-slate-200">
            Breadcrumbs Stored: <span className="font-mono text-sky-300">{gpsPoints.length}</span>
          </span>
        </div>
        <div className="flex flex-wrap gap-2">
          {!tracking ? (
            <button
              type="button"
              onClick={startTracking}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 px-2.5 py-1.5 text-emerald-200 font-medium"
            >
              <Play className="w-3.5 h-3.5" />
              Start GPS
            </button>
          ) : (
            <button
              type="button"
              onClick={stopTracking}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600/20 hover:bg-rose-600/30 border border-rose-500/40 px-2.5 py-1.5 text-rose-200 font-medium"
            >
              <Square className="w-3.5 h-3.5" />
              Stop GPS
            </button>
          )}

          <button
            type="button"
            onClick={handleSimulatedStep}
            className="rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600/70 px-2.5 py-1.5 text-slate-200"
          >
            + Simulated Step
          </button>

          <button
            type="button"
            disabled={gpsPoints.length === 0}
            onClick={handleExportGpx}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/40 px-2.5 py-1.5 text-sky-200 disabled:opacity-40 disabled:cursor-not-allowed"
          >
            <Download className="w-3.5 h-3.5" />
            Export GPX 1.1
          </button>

          <button
            type="button"
            disabled={gpsPoints.length === 0}
            onClick={handleClear}
            className="inline-flex items-center gap-1 rounded-lg bg-slate-800/80 hover:bg-slate-800 border border-slate-700 px-2.5 py-1.5 text-slate-300 disabled:opacity-40 disabled:cursor-not-allowed"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Clear
          </button>
        </div>
      </div>

      {/* NAV-02 Background Geolocation Execution Limit Guidance */}
      <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5 text-[11px] text-slate-400 flex items-start gap-2">
        <TriangleAlert className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
        <span>
          Browsers throttle <span className="font-mono text-slate-300">watchPosition</span> when tabs are backgrounded or OS battery-saver is active. Keep screen active (WakeLock requested when supported) and export GPX regularly.
          {backgroundWarning && (
            <strong className="block text-amber-300 mt-1">
              Tab was backgrounded while tracking — verify recent breadcrumbs for gaps.
            </strong>
          )}
        </span>
      </div>

      {statusMessage && (
        <p className="text-[11px] text-sky-300 font-mono">{statusMessage}</p>
      )}
    </div>
  );
}
