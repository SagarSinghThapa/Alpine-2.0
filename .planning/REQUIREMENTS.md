# Requirements: Alpine Explorer 2.0

**Defined:** 2026-11-19  
**Core Value:** Deliver scientifically verified, georeferenced mountain terrain intelligence and explainable travel suitability assessments that strictly eliminate false snow/cloud hallucinations without over-claiming automated safety guarantees.

## Major Project Requirements

### Repository & State Reconciliation (Phase 0)
- [x] **AUDIT-01**: Comprehensive audit of existing brownfield code, datasets, checkpoints, and legacy `.gsd` state.
- [x] **AUDIT-02**: Establish GSD 2.0 `.planning/` directory structure, project state, requirements, and 14-phase roadmap.
- [x] **AUDIT-03**: Verify preservation rules: no checkpoint deletion, no dataset destruction, and frozen review integrity.

### Satellite Registry & Acquisition Provenance (Phase 1)
- [x] **REG-01**: Centralized metadata registry tracking 17 original composites (4-band and 8-band) across Manali, Munsyari, Darjeeling, and Ooty.
- [x] **REG-02**: Ingestion of 9 PlanetScope SuperDove strips with verified band count, dimensions, CRS, bounding boxes, and SHA256 hashes.
- [x] **REG-03**: Explicit documentation and handling of exact duplicate rasters (Manali March vs April SHA256 identity).

### Multispectral Geospatial Data Loader (Phase 2)
- [x] **LOAD-01**: Streaming windowed patch extraction (224x224) directly from large GeoTIFFs using Rasterio/GDAL with constant RAM consumption.
- [x] **LOAD-02**: Pluggable channel ordering adapter for 8-band (B6/B4/B2 RGB) and 4-band (B3/B2/B1 RGB) inputs.
- [x] **LOAD-03**: Retention of affine geospatial transform and patch coordinate bounds attached to PyTorch tensors.

### UDM2 Quality & Cloud Filtering (Phase 3)
- [x] **UDM-01**: Systematic parsing of PlanetScope 8-band UDM2 quality masks (clear, snow, shadow, haze, cloud, invalid).
- [x] **UDM-02**: Generation of comprehensive patch quality manifest classifying accepted vs rejected patches based on valid and cloud thresholds.
- [x] **UDM-03**: Strict architectural isolation preventing raw UDM2 masks from entering neural network input layers.

### Ground-Truth Reconstruction & Verification (Phase 4)
- [x] **GT-01**: Unification and verification of 229 legacy human review records (225 completed, 4 skipped).
- [x] **GT-02**: Cryptographic lock and preservation of Phase 7 reviewed sample (`human_review_v2_frozen.csv`, SHA256 verified, 100 samples).
- [x] **GT-03**: Standardized 6-class gold-standard ground truth taxonomy (`forest`, `snow_ice`, `water`, `urban`, `barren`, `cloud`) with clear handling of mixed/nodata.

### Leakage-Aware Dataset Splitting (Phase 5)
- [x] **SPLIT-01**: Spatial buffer zone enforcement ($\ge 2\text{ km}$ buffer) between training, validation, and test patches.
- [x] **SPLIT-02**: Temporal stratification ensuring independent seasonal holdouts across acquisition dates.
- [x] **SPLIT-03**: Absolute zero spatial and patch overlap verification between training splits and locked evaluation sets.

### Swin Transformer Multi-Band Architecture (Phase 6)
- [x] **ARCH-01**: Modular Swin-Tiny Transformer backbone supporting 3-channel RGB, 4-channel multispectral, and 8-channel SuperDove inputs.
- [x] **ARCH-02**: Dynamic spectral gate and elevation-aware ridge line override (Sobel gradient edge integration).
- [x] **ARCH-03**: Strict logit contract outputting unnormalized raw class logits (no embedded softmax) compatible with custom focal loss.

### GPU Training & Checkpoint Management (Phase 7)
- [x] **TRAIN-01**: Memory-optimized training loop executing within 4.0 GB VRAM on NVIDIA RTX 3050 Laptop GPU using PyTorch AMP (FP16).
- [x] **TRAIN-02**: Dynamic class-weighted focal loss ($\gamma = 2.0$) with elevation scaling to prevent model collapse into majority classes.
- [x] **TRAIN-03**: Structured checkpointing saving best validation macro-F1, optimizer state, epoch metadata, and loss history.

### Independent Scientific Evaluation & Calibration (Phase 8)
- [x] **EVAL-01**: Single-shot evaluation on locked test set using decision thresholds tuned strictly on validation probabilities.
- [x] **EVAL-02**: Post-hoc temperature scaling calibration and calculation of Expected Calibration Error (ECE) and reliability diagrams.
- [x] **EVAL-03**: Publication-grade comparative audit against historical Phase 6.4 baseline with confusion matrices and per-class metrics.

### Geospatial Inference & Tile Service (Phase 9)
- [x] **GEO-01**: Sliding-window whole-scene inference with overlap blending to eliminate patch boundary seamlines.
- [x] **GEO-02**: Export of georeferenced classified GeoTIFFs preserving source CRS and pixel resolution.
- [x] **GEO-03**: Generation of Web Mercator Slippy tiles (XYZ / GeoJSON contours) for interactive map rendering.

### Environmental Suitability & AHP Engine (Phase 10)
- [ ] **AHP-01**: Multi-criteria Analytic Hierarchy Process (AHP) synthesizing terrain, live weather, road status, and 10-year climate baselines.
- [ ] **AHP-02**: Mathematical verification of AHP consistency ratio ($CR < 0.10$) across all comparison matrices.
- [ ] **AHP-03**: Uncertainty-aware scoring penalty discounting travel suitability when terrain classification confidence is low or cloud cover is high.

### Production FastAPI & Next.js Dashboard (Phase 11)
- [x] **APP-01**: High-performance FastAPI REST API with Pydantic validation serving tiles, suitability scores, and model metadata.
- [x] **APP-02**: Interactive Next.js 14+ dashboard utilizing Tailwind CSS, MapLibre GL JS, and responsive layout.
- [x] **APP-03**: Interactive visual widgets including altimeter suitability gauge, radar criteria breakdowns, and historical climate trends.

### Offline Navigation & Grounded Agentic AI (Phase 12)
- [x] **NAV-01**: Client-side offline GPS breadcrumb recording, IndexedDB route persistence, and GPX track export.
- [x] **NAV-02**: Documented UX handling of browser background geolocation execution limits and battery throttling.
- [x] **AI-01**: Grounded agentic AI travel assistant utilizing sandboxed function tools (terrain, weather, roads) with zero fabricated live conditions.
- [x] **AI-02**: Strict safety guardrails preventing AI assistant from overriding official mountain travel warnings or hazard closures.

### End-to-End Verification & Research Documentation (Phase 13)
- [ ] **DOC-01**: End-to-end integration test suite validating the entire pipeline from raw GeoTIFF ingestion to UI rendering.
- [ ] **DOC-02**: Containerized multi-service deployment setup via Docker and Docker Compose.
- [ ] **DOC-03**: Comprehensive Major Project Research Report detailing methodology, ablation experiments, failure analyses, and scientific limitations.

---

## Out of Scope
| Feature | Reason |
|---------|--------|
| Live Satellite Tasking | Scope limited to pre-acquired PlanetScope archives. |
| Autonomous Safety Guarantee | Mountain terrain carries intrinsic hazard; AI is strictly an advisory aid. |
| Direct UDM2 Input to CNN/Transformer | Empirically proven to cause catastrophic test-time collapse when masks are unavailable. |
| Unbounded Web Browsing for AI Agent | Agent operates strictly on structured, verified API data tools. |

---

## Traceability Matrix

| Requirement | Phase | Status |
|-------------|-------|--------|
| AUDIT-01 | Phase 0 | Completed |
| AUDIT-02 | Phase 0 | Completed |
| AUDIT-03 | Phase 0 | Completed |
| REG-01 | Phase 1 | Completed |
| REG-02 | Phase 1 | Completed |
| REG-03 | Phase 1 | Completed |
| LOAD-01 | Phase 2 | Completed |
| LOAD-02 | Phase 2 | Completed |
| LOAD-03 | Phase 2 | Completed |
| UDM-01 | Phase 3 | Completed |
| UDM-02 | Phase 3 | Completed |
| UDM-03 | Phase 3 | Completed |
| GT-01 | Phase 4 | Completed |
| GT-02 | Phase 4 | Completed |
| GT-03 | Phase 4 | Completed |
| SPLIT-01 | Phase 5 | Completed |
| SPLIT-02 | Phase 5 | Completed |
| SPLIT-03 | Phase 5 | Completed |
| ARCH-01 | Phase 6 | Completed |
| ARCH-02 | Phase 6 | Completed |
| ARCH-03 | Phase 6 | Completed |
| TRAIN-01 | Phase 7 | Completed |
| TRAIN-02 | Phase 7 | Completed |
| TRAIN-03 | Phase 7 | Completed |
| EVAL-01 | Phase 8 | Completed |
| EVAL-02 | Phase 8 | Completed |
| EVAL-03 | Phase 8 | Completed |
| GEO-01 | Phase 9 | Completed |
| GEO-02 | Phase 9 | Completed |
| GEO-03 | Phase 9 | Completed |
| AHP-01 | Phase 10 | Completed |
| AHP-02 | Phase 10 | Completed |
| AHP-03 | Phase 10 | Completed |
| APP-01 | Phase 11 | Completed |
| APP-02 | Phase 11 | Completed |
| APP-03 | Phase 11 | Completed |
| NAV-01 | Phase 12 | Completed |
| NAV-02 | Phase 12 | Completed |
| AI-01 | Phase 12 | Completed |
| AI-02 | Phase 12 | Completed |
| DOC-01 | Phase 13 | Pending |
| DOC-02 | Phase 13 | Pending |
| DOC-03 | Phase 13 | Pending |
