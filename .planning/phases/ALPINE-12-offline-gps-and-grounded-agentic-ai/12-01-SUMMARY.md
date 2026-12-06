---
phase: "12"
plan: "01"
subsystem: "offline-gps"
tags: ["indexeddb", "gpx-1.1", "wakelock", "geolocation", "maplibre"]
requires:
  - "11-02 MapViewer.tsx and Zustand store"
provides:
  - "frontend/src/lib/offline_gps.ts (IndexedDB breadcrumb persistence + GPX 1.1 XML serializer)"
  - "frontend/src/components/controls/GpsTracker.tsx (WakeLock, visibilitychange warning, simulated step)"
  - "MapViewer.tsx live gps-track GeoJSON polyline"
  - "tests/test_offline_gps.py"
duration: "8m"
completed: "2026-12-06"
---

# Plan 12-01 Summary: Offline GPS Breadcrumb Tracking & GPX 1.1 Export

Implemented IndexedDB breadcrumb persistence (`offline_gps.ts`), GPX 1.1 XML download, `WakeLock` + `visibilitychange` background-throttling guidance (`GpsTracker.tsx`), desktop simulated GPS step mode, and live MapLibre `gps-track` polyline.

## Verification
- `pytest tests/test_offline_gps.py -v`: **2 passed** (`0.59s`)
- `npm --prefix frontend run typecheck`: **0 errors**
- Commit: `672aa78`
