---
phase: "11"
slug: "fastapi-backend-and-nextjs-dashboard"
status: draft
nyquist_compliant: true
wave_0_complete: false
created: "2026-11-23"
---

# Phase 11 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Backend Framework** | pytest 9.2.0 + FastAPI TestClient (HTTPX) |
| **Frontend Framework** | Node.js, TypeScript (`tsc --noEmit`), Next.js Build |
| **Backend Quick Command** | `.venv\Scripts\python -m pytest tests/test_api_endpoints.py -v` |
| **Full Suite Command** | `.venv\Scripts\python -m pytest tests/ -v` |
| **Frontend Build Command** | `npm --prefix frontend run build` |
| **Estimated Runtime** | ~20 seconds (backend) + ~30 seconds (frontend build) |

---

## Sampling Rate

- **After every backend task commit:** Run `.venv\Scripts\python -m pytest tests/test_api_endpoints.py -v`
- **After every frontend task commit:** Run TypeScript typecheck / build verification in `frontend/`
- **After every plan wave:** Run full repository test suite
- **Before `/gsd-verify-work`:** Full backend test suite must be green (167 baseline + Phase 11 tests) and frontend build must succeed with zero errors
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 11-01-01 | 01 | 1 | APP-01 | — | FastAPI bootstrap, CORS middleware, RFC 7807 error envelopes | unit | `.venv\Scripts\python -m pytest tests/test_api_endpoints.py::test_cors_and_error_envelopes -v` | ❌ W0 | ⬜ pending |
| 11-01-02 | 01 | 1 | APP-01 | — | Health probe & model metadata returning 200 with calibration params | unit | `.venv\Scripts\python -m pytest tests/test_api_endpoints.py::test_health_and_metadata -v` | ❌ W0 | ⬜ pending |
| 11-01-03 | 01 | 1 | APP-01 | — | Regional metadata and monthly climatology baseline endpoints | unit | `.venv\Scripts\python -m pytest tests/test_api_endpoints.py::test_regions_and_climatology -v` | ❌ W0 | ⬜ pending |
| 11-01-04 | 01 | 1 | APP-01 | — | Pre-rendered Slippy tile streaming with immutable cache headers & 404 fallback | unit | `.venv\Scripts\python -m pytest tests/test_api_endpoints.py::test_tile_streaming_headers -v` | ❌ W0 | ⬜ pending |
| 11-01-05 | 01 | 1 | APP-01 | — | Vector GeoJSON hazard contours endpoint returns valid FeatureCollection | unit | `.venv\Scripts\python -m pytest tests/test_api_endpoints.py::test_vector_geojson_endpoint -v` | ❌ W0 | ⬜ pending |
| 11-01-06 | 01 | 1 | APP-01 | — | Suitability evaluation with live telemetry & hierarchical fallback cascade | unit | `.venv\Scripts\python -m pytest tests/test_api_endpoints.py::test_suitability_evaluation -v` | ❌ W0 | ⬜ pending |
| 11-01-07 | 01 | 1 | APP-01 | — | Two-tier uncertainty gating (0.0 DATA_INSUFFICIENT) & acute hazard clamps | unit | `.venv\Scripts\python -m pytest tests/test_api_endpoints.py::test_safety_gates_and_clamps -v` | ❌ W0 | ⬜ pending |
| 11-01-08 | 01 | 1 | APP-01 | — | API response latency benchmark (< 50ms for tiles, < 100ms for suitability) | perf | `.venv\Scripts\python -m pytest tests/test_api_endpoints.py::test_api_latency_benchmarks -v` | ❌ W0 | ⬜ pending |
| 11-02-01 | 02 | 2 | APP-02 | — | Next.js 14+ App Router project scaffolding with TypeScript & Tailwind CSS | build | `npm --prefix frontend run build` | ❌ W0 | ⬜ pending |
| 11-02-02 | 02 | 2 | APP-02 | — | Type-safe API client (lib/api.ts) & Zustand UI state store (lib/store.ts) | unit | `npm --prefix frontend run typecheck` | ❌ W0 | ⬜ pending |
| 11-02-03 | 02 | 2 | APP-02 | — | Dynamic client-only MapViewer.tsx with WebGL lifecycle & context teardown | unit | `npm --prefix frontend run build` | ❌ W0 | ⬜ pending |
| 11-02-04 | 02 | 2 | APP-02 | — | Dual-layer cartographic rendering (XYZ raster overlay + GeoJSON vector risk) | unit | `npm --prefix frontend run build` | ❌ W0 | ⬜ pending |
| 11-03-01 | 03 | 3 | APP-03 | — | Custom React SVG Altimeter Gauge with transition physics & pulsating glow | unit | `npm --prefix frontend run build` | ❌ W0 | ⬜ pending |
| 11-03-02 | 03 | 3 | APP-03 | — | Recharts Radar criteria chart with analytical sensitivity gradient bars | unit | `npm --prefix frontend run build` | ❌ W0 | ⬜ pending |
| 11-03-03 | 03 | 3 | APP-03 | — | 12-Month climatology composed chart with anomaly badges & waterfall ledger | unit | `npm --prefix frontend run build` | ❌ W0 | ⬜ pending |
| 11-03-04 | 03 | 3 | APP-02, APP-03 | — | Control sidebar (profiles, region, month slider) & simulation testing drawer | unit | `npm --prefix frontend run build` | ❌ W0 | ⬜ pending |
| 11-03-05 | 03 | 3 | APP-01, APP-02, APP-03 | — | End-to-end full-stack integration and production build validation | e2e | `npm --prefix frontend run build` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/test_api_endpoints.py` — Test suite for FastAPI REST API endpoints, caching headers, fallback cascade, gating, and RFC 7807 error envelopes.
- [ ] `frontend/package.json` — Frontend package definition with Next.js, MapLibre GL, Recharts, Zustand, React Query, and Tailwind CSS dependencies.

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Altimeter needle animation & pulse | APP-03 | Visual verification of CSS transition physics and pulsating verdict glow | Open dashboard in browser, switch traveler profiles and scenarios, verify 60fps needle movement. |
| MapLibre raster/vector visual layering | APP-02 | Visual verification of WebGL map rendering over CartoDB basemap | Inspect map at zoom levels 11–14, verify classified terrain raster alignment and vector contours. |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 30s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** verified 2026-11-23
