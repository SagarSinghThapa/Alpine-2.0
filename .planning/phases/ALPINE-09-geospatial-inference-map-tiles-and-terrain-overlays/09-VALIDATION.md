---
phase: "09"
slug: "geospatial-inference-map-tiles-and-terrain-overlays"
status: draft
nyquist_compliant: true
wave_0_complete: false
created: "2026-11-21"
---

# Phase 9 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 9.2.0 |
| **Config file** | none — standard pytest discovery |
| **Quick run command** | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py -v` |
| **Full suite command** | `.venv\Scripts\python -m pytest tests/ -v` |
| **Estimated runtime** | ~25 seconds |

---

## Sampling Rate

- **After every task commit:** Run `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py -v`
- **After every plan wave:** Run `.venv\Scripts\python -m pytest tests/ -v`
- **Before `/gsd-verify-work`:** Full suite must be green (137+ tests passing)
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 09-01-01 | 01 | 1 | GEO-01 | — | 2D Hann window symmetry & boundary decay | unit | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py::test_hann_window_generation -v` | ❌ W0 | ⬜ pending |
| 09-01-02 | 01 | 1 | GEO-01 | — | Overlap partition of unity constant ~1.0 | unit | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py::test_partition_of_unity -v` | ❌ W0 | ⬜ pending |
| 09-01-03 | 01 | 1 | GEO-01 | — | Reflective margin padding & unpadded shape restoration | unit | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py::test_reflective_padding_restoration -v` | ❌ W0 | ⬜ pending |
| 09-01-04 | 01 | 1 | GEO-01 | — | Bounded peak VRAM < 1000 MB during batch 16 inference | integration | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py::test_gpu_memory_bounds -v` | ❌ W0 | ⬜ pending |
| 09-01-05 | 01 | 1 | GEO-01 | — | Priority Snow Rule (tau*=0.34) decision parity | unit | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py::test_priority_snow_threshold_rule -v` | ❌ W0 | ⬜ pending |
| 09-01-06 | 01 | 1 | GEO-01 | — | Normalized Shannon entropy bounds [0.0, 1.0] | unit | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py::test_normalized_entropy_bounds -v` | ❌ W0 | ⬜ pending |
| 09-01-07 | 01 | 1 | GEO-02 | — | Output GeoTIFF affine transform drift < 1e-6 px | unit | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py::test_affine_transform_preservation -v` | ❌ W0 | ⬜ pending |
| 09-01-08 | 01 | 1 | GEO-02 | — | Embedded GDAL color table matches TERRAIN_COLORS | unit | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py::test_embedded_gdal_color_table -v` | ❌ W0 | ⬜ pending |
| 09-01-09 | 01 | 1 | GEO-03 | — | Vector GeoJSON extraction & area filtering (>100 m²) | unit | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py::test_vector_polygon_extraction -v` | ❌ W0 | ⬜ pending |
| 09-02-01 | 02 | 2 | GEO-03 | — | Slippy tile coordinate roundtrip inversion < 1e-5 deg | unit | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py::test_slippy_tile_coordinate_math -v` | ❌ W0 | ⬜ pending |
| 09-02-02 | 02 | 2 | GEO-03 | — | Tile RGBA Alpha=0 for NoData and Alpha=255 for terrain | unit | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py::test_tile_rgba_transparency -v` | ❌ W0 | ⬜ pending |
| 09-02-03 | 02 | 2 | GEO-01, GEO-02, GEO-03 | — | End-to-end whole-scene synthetic pipeline execution | e2e | `.venv\Scripts\python -m pytest tests/test_geospatial_inference.py::test_end_to_end_synthetic_scene -v` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/test_geospatial_inference.py` — comprehensive test suite covering all 12 test targets (TEST-GEO-01 to TEST-GEO-12)

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Visual MapLibre GL Tile Overlay Inspection | GEO-03 | Visual inspection of cartographic alpha blending over basemap tiles | Open rendered tiles in local HTML test viewer and verify visual alignment with OpenStreetMap basemap. |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 30s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** verified 2026-11-21
