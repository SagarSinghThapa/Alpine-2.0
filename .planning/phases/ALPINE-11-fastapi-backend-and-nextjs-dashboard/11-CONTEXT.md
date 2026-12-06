# Phase 11: FastAPI Backend and Next.js/React/Tailwind Dashboard - Context

**Gathered:** 2026-11-22  
**Status:** Ready for planning  

<domain>
## Phase Boundary

Phase 11 transitions Alpine Explorer from a standalone Python research prototype into a production-grade full-stack web application. It bridges the geospatial rendering pipeline (Phase 9 raster tiles, COGs, and vector GeoJSONs) and the multi-criteria environmental decision engine (Phase 10 AHP solver, 10-year climatological baselines, and uncertainty/acute hazard safety clamps) into a high-performance REST API and interactive dashboard.

The deliverable comprises:
1. **FastAPI High-Throughput REST Backend** (`backend/app/`):
   - Modular API v1 routers (`/api/v1/suitability`, `/api/v1/tiles`, `/api/v1/regions`, `/api/v1/health`).
   - Pydantic v2 request/response contracts reusing Phase 10 schemas with automatic hierarchical fallbacks.
   - High-speed static file streaming for Web Mercator XYZ tiles with immutable HTTP caching.
   - CORS middleware for Next.js and standardized RFC 7807 error envelopes.
2. **Next.js 14+ App Router Dashboard Frontend** (`frontend/`):
   - Dark Alpine Glassmorphism UI (`#0a0e27` background, frosted glass cards, Orbitron and Inter typography).
   - MapLibre GL JS client-only canvas with WebGL context management, opacity sliders, and dual raster/vector hazard layers.
   - Re-implemented legacy visual widgets: custom React SVG Altimeter Suitability Gauge with needle physics and pulsating glow, Recharts Radar/Spider criteria chart with sensitivity gradient bars, 12-month climatology composed chart with anomaly badges, and waterfall deduction ledger.
   - Unified traveler control sidebar (profiles, regions, month slider) and acute hazard scenario simulation testing drawer.
   - Zustand state store with TanStack React Query caching and graceful offline connectivity pills.
</domain>

<decisions>
## Implementation Decisions

### Area 1: FastAPI REST API Architecture & Endpoint Contracts
- **D-01 (Modular Routers under `/api/v1`):** Organize backend into dedicated router modules: `backend/app/routers/suitability.py` (evaluation and profiles), `backend/app/routers/tiles.py` (XYZ raster tiles and vector contours), `backend/app/routers/regions.py` (region metadata and monthly baselines), and `backend/app/routers/health.py` (health and model metadata), mounted under `/api/v1` in `backend/app/main.py`. — **Reversibility:** costly — Defines external REST API routing contract.
- **D-02 (FileResponse with Immutable Caching & Missing Tile Handling):** Serve pre-rendered Slippy PNGs (`/api/v1/tiles/classified/{region}/{z}/{x}/{y}.png`) and vector GeoJSONs via `FileResponse` with HTTP header `Cache-Control: public, max-age=86400, immutable`. Return clean 404 or transparent 1x1 PNG for tile coordinates outside scene extents. — **Reversibility:** reversible.
- **D-03 (Comprehensive Pydantic v2 Contract with Auto-Fallback):** Request payload for `/api/v1/suitability/evaluate` ingests `region_id`, `month`, `traveler_profile`, and optional `terrain`, `weather`, and `road` overrides. When live telemetry is omitted, automatically triggers Phase 10 `EnvironmentalSuitabilityEngine` hierarchical fallback cascade to 10-year monthly baselines and seasonal road pass status with provenance flags. — **Reversibility:** costly — Defines client-server data exchange contract.
- **D-04 (Next.js CORS Middleware, RFC 7807 Error Envelopes & Swagger):** Configure `CORSMiddleware` supporting `http://localhost:3000` (and configurable origins via environment variables). Implement custom FastAPI exception handlers returning structured RFC 7807 error envelopes (`{"detail": "...", "code": "...", "status": 400}`). Expose interactive OpenAPI documentation at `/docs` (Swagger UI) and `/redoc`. — **Reversibility:** reversible.

### Area 2: Next.js Frontend Architecture & MapLibre GL Integration
- **D-05 (Next.js 14+ App Router with TypeScript & Tailwind):** Bootstrap Next.js 14+ application in `frontend/` using App Router (`frontend/src/app/`), modular component architecture (`components/map/`, `components/dashboard/`, `components/controls/`), and type-safe API client (`lib/api.ts`). — **Reversibility:** costly — Sets core frontend framework and directory layout.
- **D-06 (Dynamic Client-Side Component with WebGL Context Management):** Load `MapViewer.tsx` via Next.js dynamic import (`dynamic(() => import(...), { ssr: false })`) to eliminate SSR `window` errors. Maintain persistent map instance ref, handle container resize observers, and invoke explicit `map.remove()` on component unmount to prevent WebGL context loss. — **Reversibility:** reversible.
- **D-07 (Dual Layers with Opacity Controls):** Render dark CartoDB basemap (`carto-dark-matter`), overlay classified terrain XYZ raster tiles with an interactive client opacity slider (default 70%), and render Phase 9 vector GeoJSON contours as styled polygons (snowpack in cyan `#06b6d4`, high-uncertainty hotspots in amber `#f59e0b`). — **Reversibility:** reversible.
- **D-08 (Dark Alpine Glassmorphism):** Implement dark mountain glassmorphism in Tailwind CSS: deep slate/navy background (`#0a0e27`), semi-transparent backdrop-blur cards (`bg-white/5 backdrop-blur-md border border-white/10`), Orbitron display headers, Inter body text, and violet/cyan accents (`#7f5af0` / `#06b6d4`), directly elevating the legacy Streamlit theme. — **Reversibility:** reversible.

### Area 3: Interactive Visual Dashboard Widgets & Data Visualization
- **D-09 (Custom React SVG Altimeter with Transition Physics & Glow):** Port the legacy SVG altimeter gauge into a native React component `components/dashboard/AltimeterGauge.tsx` featuring smooth CSS transitions on needle rotation (`-90deg` to `+90deg`), gradient arc (`#e76f51` $\to$ `#e9c46a` $\to$ `#2a9d8f`), pulsating verdict glow (`SAFE` emerald, `CAUTION` amber, `HAZARDOUS` crimson, `DATA_INSUFFICIENT` gold), and animated numeric score readout. — **Reversibility:** reversible.
- **D-10 (Recharts Radar Chart with Sensitivity Gradients Bar View):** Implement `components/dashboard/CriteriaRadarChart.tsx` using Recharts `RadarChart` mapping 4 AHP criteria sub-scores (Terrain, Weather, Road, Climate) against profile weights, accompanied by horizontal bar charts displaying analytical sensitivity gradients ($\partial S / \partial w_i$) and tipping-point margins. — **Reversibility:** reversible.
- **D-11 (Recharts Composed Climatology Chart with Anomaly Badges):** Implement `components/dashboard/ClimateAnomalyChart.tsx` showing a 12-month temperature band ($\mu \pm 1\sigma$ shaded area) with current observation marker, synchronized with precipitation/snow likelihood bars and interactive anomaly alert badges (`EXTREME_HEATWAVE`, `UNSEASONAL_FREEZE`, `MONSOON_DELUGE_SURGE`). — **Reversibility:** reversible.
- **D-12 (Waterfall Deduction Ledger with Narrative Advisory Banner):** Implement `components/dashboard/DiagnosticLedger.tsx` displaying a transparent step-down waterfall card ($S_{\text{raw}} \to -\Delta S_{\text{unc}} \to -\Delta S_{\text{cloud}} \to [\text{Acute Safety Clamp}] \to S_{\text{final}}$), paired with natural language travel advisory narrative and telemetry data provenance flags. — **Reversibility:** reversible.

### Area 4: Traveler Controls, State Management & Telemetry Simulation
- **D-13 (Unified Control Sidebar):** Sidebar controls in `components/controls/ControlSidebar.tsx` featuring 3 traveler profile archetypes (`CASUAL_TOURIST`, `HIGH_ALTITUDE_TREKKER`, `EMERGENCY_TRANSPORT`), Region selector (Manali, Solang Valley, Rohtang Pass, Leh-Manali Highway), and an interactive 12-month calendar slider triggering instant suitability re-evaluation. — **Reversibility:** reversible.
- **D-14 (Scenario Simulation Drawer with Presets & Acute Hazard Toggles):** Expandable testing drawer `components/controls/SimulationDrawer.tsx` offering 5 preset scenarios (Pristine Summer, Mid-Winter Blizzard, Unseasonal July Freeze, Dense Cloud Obscuration, Closed Pass Emergency) plus manual toggle switches for acute hazards (Pass Closed, Blizzard Warning, Avalanche High/Extreme, Landslide Blockage) to verify Phase 10 safety clamping in real-time. — **Reversibility:** reversible.
- **D-15 (Zustand + TanStack React Query):** Manage client-side UI selections (region, month, profile, telemetry overrides) in a lightweight Zustand store (`lib/store.ts`), coupled with TanStack React Query (`lib/queries.ts`) for automatic request caching, deduplication, and loading skeleton states. — **Reversibility:** reversible.
- **D-16 (Header Connectivity Pill & Graceful Error Fallback):** Real-time backend status badge in header (`Live API Connected` in green vs `Backend Offline` in amber), paired with a React Error Boundary showing clear troubleshooting instructions (`uvicorn backend.app.main:app --reload`), allowing cached tiles and map interactions to remain operational during disconnections. — **Reversibility:** reversible.

### Agent's Discretion & Architecture
- **Backend Directory**: `backend/` containing `app/main.py`, `app/routers/`, `app/schemas/`, and `tests/test_api_endpoints.py`.
- **Frontend Directory**: `frontend/` containing `src/app/`, `src/components/`, `src/lib/`, `package.json`, and `tailwind.config.ts`.
- **Dependencies**:
  - Backend: `fastapi`, `uvicorn`, `pydantic>=2.0`, `httpx` (for test client).
  - Frontend: `next>=14.0`, `react>=18.0`, `maplibre-gl`, `recharts`, `zustand`, `@tanstack/react-query`, `lucide-react`, `tailwindcss`.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Core Requirements & Roadmaps
- `.planning/REQUIREMENTS.md` — Section "Production FastAPI & Next.js Dashboard (Phase 11)" for `APP-01`, `APP-02`, `APP-03`.
- `.planning/ROADMAP.md` — Phase 11 objectives, dependencies, deliverables, and success criteria.

### Machine Learning, Geospatial & Decision Precedents
- `alpine_explorer/models/suitability_schemas.py` — Phase 10 Pydantic domain models (`SuitabilityResult`, `TerrainObservation`, `WeatherConditions`, `RoadStatusReport`, `ClimateAnomalyAlert`, `TravelerProfile`).
- `alpine_explorer/core/suitability_engine.py` — Phase 10 `EnvironmentalSuitabilityEngine` orchestrator.
- `alpine_explorer/core/tile_generator.py` — Phase 9 `TileGenerator` and Web Mercator tile cache structure.
- `alpine_explorer/data/climate/historical_climate_baselines.json` — Phase 10 10-year monthly historical climate baselines.

### Legacy Visual Prototype
- `alpine_explorer/app.py` — Streamlit application with altimeter SVG math, glassmorphism CSS, radar charts, and dark theme palette.

</canonical_refs>
