# Phase 12: Offline GPS Navigation and Grounded Agentic AI — Context

**Phase:** ALPINE-12  
**Requirements:** `NAV-01`, `NAV-02`, `AI-01`, `AI-02`  
**Date:** 2026-12-06  

---

## Locked Architectural Decisions

### 1. Offline GPS Persistence & Background Geolocation UX (`NAV-01`, `NAV-02`)
- **D-01 (IndexedDB Track Store)**: `frontend/src/lib/offline_gps.ts` persists GPS breadcrumbs (`lat`, `lon`, `altitude_m`, `accuracy_m`, `timestamp`, `session_id`) in browser IndexedDB so tracks survive offline reloads.
- **D-02 (Background Throttling & Wake Lock Guidance)**: `GpsTracker.tsx` requests `navigator.wakeLock` when available, listens to `document.visibilitychange` to warn users when backgrounding throttles `watchPosition`, and documents battery-saver/OS background limits clearly in the UI.
- **D-03 (Desktop Simulation Mode)**: Includes a manual simulated GPS breadcrumb mode (e.g., stepping along a Manali/Rohtang test track) so desktop users and automated tests can verify recording, return-track rendering, and GPX export without physical GPS hardware.

### 2. GPX Export & Return-Track Map Visualization (`NAV-01`)
- **D-04 (Live MapLibre Polyline & Return Track)**: `MapViewer.tsx` renders recorded breadcrumbs as a live GeoJSON LineString + return-track indicator.
- **D-05 (GPX 1.1 XML Serializer)**: `offline_gps.ts` exports valid GPX 1.1 XML (`<gpx version="1.1">`, `<trk><trkseg><trkpt lat="..." lon="...">`) for download and verification in standard GIS software.

### 3. Grounded Agentic AI Architecture (`AI-01`)
- **D-06 (Deterministic Sandboxed Tool-Calling Router)**: `backend/app/services/agentic_assistant.py` executes sandboxed internal tool calls against Phase 10/11 engines (`query_suitability`, `query_climate_baseline`, `query_study_regions`, `query_tile_metadata`) and synthesizes grounded responses deterministically with zero external API key required (optional LLM hook via env var if configured).
- **D-07 (Zero Fabricated Observations)**: Every numerical claim, weather/road status, or suitability verdict in the assistant's response must come directly from tool outputs with explicit data provenance (`HISTORICAL_CLIMATE_FALLBACK`, `SEASONAL_NORM_FALLBACK`, `CLIENT_TELEMETRY`).

### 4. Safety Guardrails & Adversarial Red-Teaming (`AI-02`)
- **D-08 (Hard Pre/Post Safety Gate)**: Refuses requests to override `CLOSED` passes, `blizzard_warning`, `HIGH`/`EXTREME` avalanche risk, or `DATA_INSUFFICIENT` gates, and defends against prompt-injection attempts.
- **D-09 (Adversarial & Offline Test Suites)**: Automated tests in `tests/test_agent_safety.py` and `tests/test_offline_gps.py` (plus frontend GPX/GPS unit checks).
