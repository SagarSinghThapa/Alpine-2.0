# Phase 11: FastAPI Backend and Next.js/React/Tailwind Dashboard - Discussion Log

**Date:** 2026-11-22  
**Participants:** User & Antigravity  

---

## Gray Area 1: FastAPI REST API Architecture & Endpoint Contracts

### Question 1.1: Routing & Versioning Structure
- **Question:** How should the FastAPI backend routing structure and versioning be organized?
- **Options Presented:**
  1. Modular Routers under /api/v1 — Separate dedicated router modules (`routers/suitability.py`, `routers/tiles.py`, `routers/regions.py`, `routers/health.py`) mounted under `/api/v1` prefix in `backend/app/main.py`. *(Recommended)*
  2. Flat Router in main.py — All route handlers declared directly in a single `main.py` file.
  3. Unversioned Root Endpoints (`/suitability`, `/tiles/{z}/{x}/{y}`) — Simple direct routing without API version prefixes.
- **Selected Answer:** **Modular Routers under /api/v1**
- **Rationale:** Clear separation of concerns between geospatial tile streaming, suitability evaluations, regional metadata, and health probes, enabling independent testing and seamless API versioning.

### Question 1.2: Tile Serving Strategy & Caching Headers
- **Question:** How should raster XYZ Slippy tiles and vector GeoJSON layers be served by the FastAPI backend?
- **Options Presented:**
  1. FileResponse with Immutable Caching & Missing Tile Handling — Serve pre-rendered Slippy PNGs and GeoJSONs via `FileResponse` with `Cache-Control: public, max-age=86400, immutable`; return clean 404 / transparent 1x1 PNG for coordinates outside scene bounds. *(Recommended)*
  2. FastAPI StaticFiles Mount — Directly mount the tiles directory using `app.mount('/api/v1/tiles', StaticFiles(directory=...))`.
  3. Dynamic On-the-Fly Rasterio Warp — Warp native GeoTIFFs dynamically on every incoming tile request without using disk cache.
- **Selected Answer:** **FileResponse with Immutable Caching & Missing Tile Handling**
- **Rationale:** Delivers sub-10ms response times for pre-rendered tiles while attaching standard HTTP immutable caching headers and gracefully handling exterior tile coordinates.

### Question 1.3: Suitability Evaluation Endpoint Contract
- **Question:** What request payload and fallback behavior should the suitability evaluation endpoint (`/api/v1/suitability/evaluate`) use?
- **Options Presented:**
  1. Comprehensive Pydantic v2 Contract with Auto-Fallback — Accept `region_id`, `month`, `traveler_profile`, and optional `terrain`, `weather`, and `road` overrides; automatically trigger Phase 10 hierarchical fallback cascade to historical baselines when live inputs are omitted. *(Recommended)*
  2. Strict Telemetry Requirement — Require explicit values for all terrain, weather, and road telemetry fields; reject with 422 if any telemetry is missing.
  3. Minimal Query Parameters Only — Accept only region and month via query parameters; evaluate fixed default conditions.
- **Selected Answer:** **Comprehensive Pydantic v2 Contract with Auto-Fallback**
- **Rationale:** Maximizes flexibility: client applications can submit live telemetry when available or rely entirely on Phase 10 10-year climatological baselines and seasonal road pass norms during offline expeditions.

### Question 1.4: CORS, Error Handling & API Documentation
- **Question:** How should CORS, custom exception formatting, and OpenAPI documentation be configured?
- **Options Presented:**
  1. Next.js CORS Middleware, RFC 7807 Error Envelopes & Interactive Swagger — Configure `CORSMiddleware` for `http://localhost:3000` (and configurable origins), custom exception handler for `InconsistentAHPMatrixError` / `ValidationError` returning structured error JSON, and full OpenAPI Swagger (`/docs`). *(Recommended)*
  2. Wildcard CORS with Default Error Formatting — Allow all origins (`*`) and use standard default FastAPI exception handlers.
  3. Strict Single-Origin with Swagger Disabled — Restrict strictly to identical host and disable `/docs` and `/redoc`.
- **Selected Answer:** **Next.js CORS Middleware, RFC 7807 Error Envelopes & Interactive Swagger**
- **Rationale:** Standardizes cross-origin frontend communication, provides informative error envelopes for debugging, and provides interactive OpenAPI docs for exploration and testing.

---

## Gray Area 2: Next.js Frontend Architecture & MapLibre GL Integration

### Question 2.1: Project Structure & Routing
- **Question:** How should the frontend project architecture and routing be structured?
- **Options Presented:**
  1. Next.js 14+ App Router with TypeScript & Tailwind — Directory structure under `frontend/` with `app/` layout, page, modular component directories (`components/map`, `components/dashboard`, `components/controls`), and typed API client (`lib/api.ts`). *(Recommended)*
  2. Next.js Pages Router — Traditional `pages/` directory structure with `pages/_app.tsx` and `pages/index.tsx`.
  3. Vite + React SPA — Standalone Vite single-page application without Next.js server runtime.
- **Selected Answer:** **Next.js 14+ App Router with TypeScript & Tailwind**
- **Rationale:** State-of-the-art React architecture providing streaming SSR, clean file-based routing, strict type safety, and optimal component tree organization.

### Question 2.2: MapLibre GL Lifecycle & Context Management
- **Question:** How should MapLibre GL JS be integrated into Next.js React components to prevent SSR errors and WebGL leaks?
- **Options Presented:**
  1. Dynamic Client-Side Component with WebGL Context Management — Load `MapViewer` via dynamic import with `ssr: false`; manage map instance ref, resize observers, and explicit `map.remove()` on component unmount to prevent WebGL context loss. *(Recommended)*
  2. Standard Static Import with Window Guards — Import MapLibre directly and check `typeof window !== 'undefined'` inside `useEffect`.
  3. Leaflet.js Fallback — Use Leaflet / React-Leaflet 2D raster viewer instead of MapLibre GL JS.
- **Selected Answer:** **Dynamic Client-Side Component with WebGL Context Management**
- **Rationale:** Eliminates Node.js server-side window exceptions, guarantees clean WebGL teardown, and prevents browser tab memory leaks during route transitions.

### Question 2.3: Tile Layers, Vector Contours & Opacity Controls
- **Question:** How should Phase 9 terrain raster tiles and vector hazard contours be rendered on the MapLibre map?
- **Options Presented:**
  1. Dual Layers (Raster Slippy + GeoJSON Contours) with Opacity Controls — Overlay classified terrain XYZ tiles (`/api/v1/tiles/classified/{region}/{z}/{x}/{y}.png`) with client opacity slider, plus GeoJSON vector layer for snowpack and high-risk hazard boundaries over dark CartoDB basemap. *(Recommended)*
  2. Raster Tiles Only — Display only the 4-channel classified PNG tiles without vector hazard polygon contours.
  3. Vector Contours Only — Display only simplified vector GeoJSON polygons without raster tile layers.
- **Selected Answer:** **Dual Layers (Raster Slippy + GeoJSON Contours) with Opacity Controls**
- **Rationale:** Gives travelers complete cartographic visibility: continuous 6-class land cover blending smoothly over the satellite basemap, overlaid with distinct vector risk contours highlighting avalanche-prone snowpack and uncertainty hotspots.

### Question 2.4: Visual Theme & Styling System
- **Question:** What visual theme and styling system should the dashboard frontend implement?
- **Options Presented:**
  1. Dark Alpine Glassmorphism — Deep navy/slate background (`#0a0e27`), frosted glass cards (`bg-white/5 backdrop-blur-md border-white/10`), Orbitron title headers, Inter body text, and violet/cyan accents (`#7f5af0` / `#06b6d4`), directly elevating the legacy Streamlit theme. *(Recommended)*
  2. Clean Light Minimalist — Standard white/light gray background (`#f8fafc`), solid cards, neutral slate borders, and blue primary accents.
  3. Dual-Mode System Toggle (Light & Dark) — Full theme switching with `next-themes` supporting both light and dark mode styles.
- **Selected Answer:** **Dark Alpine Glassmorphism**
- **Rationale:** Preserves brand continuity with the legacy B.Tech minor project while creating an immersive, high-tech, aerospace-grade cockpit aesthetic for high-altitude mountain intelligence.

---

## Gray Area 3: Interactive Visual Dashboard Widgets & Data Visualization

### Question 3.1: Altimeter Suitability Gauge
- **Question:** How should the Altimeter Suitability Gauge be implemented in the Next.js React frontend?
- **Options Presented:**
  1. Custom React SVG Altimeter with Transition Physics & Glow — Native SVG component in `components/dashboard/AltimeterGauge.tsx` with smooth CSS transitions for needle rotation (`-90deg` to `+90deg`), arc stroke-dashoffset, dynamic color gradient (`#e76f51` $\to$ `#e9c46a` $\to$ `#2a9d8f`), and pulsating verdict glow. *(Recommended)*
  2. Third-Party React Gauge Library — Use an external library like `react-gauge-chart` or `react-d3-speedometer`.
  3. Flat Linear Progress Bar — Replace the radial altimeter with a standard linear 0–100 progress bar.
- **Selected Answer:** **Custom React SVG Altimeter with Transition Physics & Glow**
- **Rationale:** Zero heavy third-party bundle dependencies, 100% responsive vector scaling, exact visual parity with the signature Streamlit altimeter gauge, and smooth 60fps needle animations.

### Question 3.2: AHP Criteria Breakdown & Sensitivity Visualization
- **Question:** How should the 4 AHP criteria sub-scores, weights, and sensitivity gradients be visualized?
- **Options Presented:**
  1. Recharts Radar Chart with Sensitivity Gradients Bar View — Interactive Radar/Spider chart mapping criteria sub-scores (Terrain, Weather, Road, Climate) against profile weights, paired with horizontal sensitivity gradient bars ($\partial S / \partial w_i$) and tipping margins. *(Recommended)*
  2. Chart.js Radar Component — Use Chart.js with `react-chartjs-2` wrapper.
  3. Stacked Bar Chart Only — Display criterion contributions as stacked horizontal bars without a spider/radar chart.
- **Selected Answer:** **Recharts Radar Chart with Sensitivity Gradients Bar View**
- **Rationale:** Combines multi-dimensional criteria balance (radar view) with actionable mathematical sensitivity insights (gradient bars showing how weight shifts alter verdicts).

### Question 3.3: Historical Climate Trend & Anomaly Charting
- **Question:** How should 10-year monthly historical climate baselines and Z-score anomalies be visualized?
- **Options Presented:**
  1. Recharts Composed Climatology Chart with Anomaly Badges — 12-month temperature band (mean $\pm$ 1 std shaded area) with current observation pin, paired with precipitation/snow likelihood bars and interactive anomaly alert badges. *(Recommended)*
  2. Static 12-Month Comparison Table — Tabular view showing monthly numbers without chart visualizations.
  3. Simple Line Chart (Temperature Only) — Single line chart showing monthly average temperature.
- **Selected Answer:** **Recharts Composed Climatology Chart with Anomaly Badges**
- **Rationale:** Immediately clarifies whether current observations fall within expected 10-year variance bands or represent dangerous unseasonal anomalies.

### Question 3.4: Diagnostic Trace & Deductions Waterfall
- **Question:** How should the diagnostic trace and uncertainty deduction breakdown be presented in the dashboard?
- **Options Presented:**
  1. Waterfall Deduction Ledger with Narrative Advisory Banner — Visual step-down card (Raw Score $\to$ Uncertainty Deduction $\to$ Cloud Deduction $\to$ Acute Safety Clamp $\to$ Final Score) paired with explainable natural language travel advisory and provenance flags. *(Recommended)*
  2. Raw JSON Modal / Drawer — Provide a simple JSON view of the `SuitabilityDiagnostic` schema.
  3. Text Advisory Only — Display only the narrative text without numerical deduction breakdowns.
- **Selected Answer:** **Waterfall Deduction Ledger with Narrative Advisory Banner**
- **Rationale:** Delivers complete transparency and accountability: users see the exact mathematical points deducted for model uncertainty or acute hazard clamps, preventing black-box skepticism.

---

## Gray Area 4: Traveler Controls, State Management & Telemetry Simulation

### Question 4.1: Unified Control Sidebar
- **Question:** What interactive traveler controls should the dashboard sidebar/toolbar provide?
- **Options Presented:**
  1. Unified Control Sidebar (Profile, Region, Month Slider) — Sidebar controls with 3 traveler archetypes (Casual Tourist, Mountaineer/Trekker, Emergency Transport), Region selector, and interactive 12-month slider triggering instant suitability re-evaluation. *(Recommended)*
  2. Top Navigation Bar Dropdowns Only — Minimal horizontal header with region and month dropdowns.
  3. Freeform Pairwise Matrix Editor in UI — Interactive 4x4 matrix sliders for custom user comparison weights.
- **Selected Answer:** **Unified Control Sidebar (Profile, Region, Month Slider)**
- **Rationale:** Streamlined, ergonomic traveler controls that immediately update the map, altimeter, radar charts, and advisories upon user selection.

### Question 4.2: Scenario Simulation Drawer & Acute Hazard Overrides
- **Question:** How should users and evaluators test extreme conditions and Phase 10 safety clamps in the UI?
- **Options Presented:**
  1. Scenario Simulation Drawer with Presets & Acute Hazard Toggles — Expandable testing drawer with 5 preset scenarios (Pristine Summer, Mid-Winter Blizzard, Unseasonal Freeze, Dense Cloud, Closed Pass) plus manual toggle switches for acute hazards to observe live safety clamping. *(Recommended)*
  2. Preset Scenarios Dropdown Only — Simple dropdown with presets without individual hazard toggle switches.
  3. Static Telemetry Only — No interactive hazard overrides or scenario simulations in the user interface.
- **Selected Answer:** **Scenario Simulation Drawer with Presets & Acute Hazard Toggles**
- **Rationale:** Essential for academic project defense and evaluator demonstration: allows testing the non-overridable acute hazard clamp and uncertainty gating in real time with a single click.

### Question 4.3: State Management & API Caching
- **Question:** How should client-side state management and API query caching be handled in the frontend?
- **Options Presented:**
  1. Zustand + TanStack React Query — Lightweight Zustand store for UI selections (region, month, profile, overrides) with React Query for automatic caching, deduping, and loading skeleton states. *(Recommended)*
  2. Pure React useState & useEffect — State lifted to top-level page component with direct fetch calls and prop drilling.
  3. Redux Toolkit — Full Redux store with slices and RTK Query.
- **Selected Answer:** **Zustand + TanStack React Query**
- **Rationale:** Eliminates boilerplate, guarantees fast local state updates without re-render thrashing, and automatically manages cached network responses (`staleTime: 60s`).

### Question 4.4: Connectivity & Error Handling
- **Question:** How should backend disconnections or API errors be handled in the frontend UI?
- **Options Presented:**
  1. Header Connectivity Pill & Graceful Error Fallback — Real-time connection badge in the header (`API Online` / `Backend Offline`), error boundary card with actionable server startup command, and cached map view retention during disconnections. *(Recommended)*
  2. Standard Full-Page Error — Throw to Next.js `error.tsx` boundary with reload button.
  3. Silent Fail with Console Logs — Log network errors to console without visible UI fallback banners.
- **Selected Answer:** **Header Connectivity Pill & Graceful Error Fallback**
- **Rationale:** Resilient user experience: travelers or examiners immediately know the status of the backend API without experiencing catastrophic blank-screen failures.
