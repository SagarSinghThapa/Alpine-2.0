# Roadmap: Alpine Explorer 2.0

## Overview

Alpine Explorer 2.0 elevates the initial B.Tech minor project into a research-grade Major Project. The journey begins with a meticulous repository and GSD state audit (Phase 0), moves through rigorous remote sensing data engineering and atmospheric quality auditing (Phases 1–5), advances through deep learning model development, GPU training, and scientific calibration (Phases 6–8), delivers full-stack geospatial inference, multi-criteria decision modeling, and modern web interfaces (Phases 9–11), and culminates in offline navigation, safety-grounded agentic AI, and an academic major project thesis (Phases 12–13).

## Phases

- [x] **Phase 0: Repository Audit and GSD Reconciliation** - Audit legacy state, reconcile artifacts into .planning, verify baseline preservation.
- [x] **Phase 1: Satellite Registry and Acquisition Provenance** - Build canonical multi-scene/strip metadata registry with cryptographic integrity checks.
- [x] **Phase 2: Multi-Scene 4-Band/8-Band Geospatial Data Loader** - Implement out-of-core streaming patch generator supporting variable band orders.
- [x] **Phase 3: UDM2 Processing and Cloud/Snow Quality Assessment** - Extract atmospheric QA masks and build patch quality filtering pipeline.
- [x] **Phase 4: Human Ground-Truth Reconstruction** - Harmonize legacy and Phase 7 frozen review datasets into gold-standard benchmark.
- [x] **Phase 5: Geographic and Temporal Leakage-Aware Dataset Splitting** - Implement spatial buffer clustering and temporal holdouts.
- [x] **Phase 6: RGB, 4-Band and 8-Band Swin Transformer Model Architecture** - Construct modular Swin-Tiny architecture with multi-spectral adapters.
- [x] **Phase 7: GPU Training, Experiment Tracking and Checkpointing** - Train Swin variants with mixed precision and focal loss within 4GB VRAM.
- [x] **Phase 8: Independent Scientific Evaluation, Uncertainty and Calibration** - Execute single-shot locked test evaluation with temperature scaling.
- [x] **Phase 9: Geospatial Inference, Map Tiles and Terrain Overlays** - Sliding-window whole-scene inference and Web Mercator tile generation.
- [x] **Phase 10: AHP, Historical Climate and Environmental Suitability Engine** - Multi-criteria suitability scoring with uncertainty penalties.
- [ ] **Phase 11: FastAPI Backend and Next.js/React/Tailwind Dashboard** - Production REST API and interactive MapLibre frontend dashboard.
- [ ] **Phase 12: Offline GPS Navigation and Grounded Agentic AI** - Client-side breadcrumb tracking and grounded travel assistant.
- [ ] **Phase 13: End-to-End Testing, Deployment, Documentation and Research Report** - Full integration testing, containerization, and major project report.

---

## Phase Details

### Phase 0: Repository Audit and GSD Reconciliation
**Goal**: Reconcile legacy project state, establish GSD 2.0 planning artifacts, and lock down asset preservation rules without data loss.  
**Depends on**: Nothing (Initial baseline phase)  
**Requirements**: [AUDIT-01, AUDIT-02, AUDIT-03]  
**Objectives**:
- Audit existing `.gsd`, source code, datasets, checkpoints, and reports.
- Translate and reconcile historical progress into `.planning/` (`PROJECT.md`, `REQUIREMENTS.md`, `ROADMAP.md`, `STATE.md`, `config.json`).
- Ensure no deletion or mutation of existing checkpoints or frozen datasets.
**Scope**: Configuration, repository state inspection, documentation synchronization, Git verification.  
**Existing code to reuse**: `.gsd/STATE.md`, `.gsd/ROADMAP.md`, `.gsd/phases/6.4/`, `PROJECT_RULES.md`.  
**New implementation requirements**: Modern GSD 2.0 planning directory structure, project metadata schema, validation checks.  
**Dependencies**: None.  
**Exact deliverables**:
- `.planning/config.json`
- `.planning/PROJECT.md`
- `.planning/REQUIREMENTS.md`
- `.planning/ROADMAP.md`
- `.planning/STATE.md`
**Success Criteria**:
1. All legacy checkpoints, review CSVs, and GeoTIFFs remain completely untouched.
2. `.planning/` directory established and verified by GSD tools without parsing warnings.
3. Historical metrics (Phase 6.4 locked test results) formally documented as baseline comparison.
**Test Strategy**: Inspect file hashes and directory structures; run `gsd-tools roadmap validate` and `gsd-tools state`.  
**Scientific Risks**: Loss of provenance or inadvertent corruption of locked test data during migration.  
**Completion Evidence**: GSD state query returns valid project state, SHA256 of `human_review_v2_frozen.csv` verified (`F63E0BCB028D291B690A5D2B5CB8001312ECC4233C0F9298FBAFF899BCCA65BF`).  
**Plans**: 1 plan completed in Phase 0.

---

### Phase 1: Satellite Registry and Acquisition Provenance
**Goal**: Formalize canonical multi-scene and strip metadata registry with acquisition provenance, geographic extents, and cryptographic hashing.  
**Depends on**: Phase 0  
**Requirements**: [REG-01, REG-02, REG-03]  
**Objectives**:
- Catalog 17 original composites (4-band and 8-band) across Manali, Munsyari, Darjeeling, and Ooty.
- Ingest and validate 9 new PlanetScope SuperDove strips with matching UDM2 files across Jan, Feb, and May 2026.
- Detect and flag exact raster duplicates (e.g. Manali March and April identical hashes).
**Scope**: Ingestion scripts, Pydantic metadata models, SHA256 verification suite, geographic bounding box calculations.  
**Existing code to reuse**: `scratch/phase7/scene_registry.csv`, `scratch/phase7/strip_registry.csv`, `scratch/phase7/audit_planet_archives.py`.  
**New implementation requirements**:
- Production registry module `core/dataset_registry.py` with typed schemas.
- Automatic raster validation verifying band count, width, height, projection (CRS), and affine transform.
- JSON/CSV export of registry with immutable cryptographic fingerprints.
**Dependencies**: Phase 0  
**Exact deliverables**:
- `alpine_explorer/core/dataset_registry.py`
- `alpine_explorer/data/registry/scenes.json`
- `alpine_explorer/data/registry/strips.json`
- `tests/test_dataset_registry.py`
**Success Criteria**:
1. All 17 legacy scenes and 9 SuperDove strips load into registry with verified properties.
2. Manali Mar/Apr duplicate detected programmatically with identical SHA256 warnings.
3. Test suite validates CRS integrity and geo-transform alignment.
**Test Strategy**: Pytest test suite asserting band counts, CRS, bounds overlap, and non-empty file paths.  
**Scientific Risks**: Sensor calibration variations between PlanetScope generations (Dove Classic vs SuperDove PSB.SD).  
**Completion Evidence**: Automated registry test pass log and signed scene registry JSON.  
**Plans**: 2 plans

Plans:
- [x] 01-01: Core Pydantic metadata schemas, path resolution, and canonical JSON/CSV registry generation
- [x] 01-02: CLI verification interface, performance benchmark, and automated test suite

---

### Phase 2: Multi-Scene 4-Band/8-Band Geospatial Data Loader
**Goal**: Build a streaming windowed GeoTIFF patch generator and PyTorch Dataset supporting 4-band and 8-band imagery with zero memory leaks.  
**Depends on**: Phase 1  
**Requirements**: [LOAD-01, LOAD-02, LOAD-03]  
**Objectives**:
- Enable out-of-core windowed patch extraction (224x224) via Rasterio directly from multi-GB GeoTIFFs.
- Provide pluggable channel adapters mapping 8-band (B6/B4/B2) and 4-band (B3/B2/B1) to standard RGB or multispectral tensors.
- Retain exact spatial coordinates and CRS metadata for every extracted patch.
**Scope**: PyTorch Dataset classes, Rasterio windowed generators, reflectance scaling ($0\text{--}10000 \to 0.0\text{--}1.0$).  
**Existing code to reuse**: `core/tif_loader.py`, `scratch/phase6_4/test_preprocessing_contract.py`.  
**New implementation requirements**:
- Unified `GeospatialPatchDataset` handling both single-scene composites and multi-strip directories.
- Memory leak prevention on Windows (forcing garbage collection and window context management).
- Affine coordinate bounding box tracking per patch for seamless GIS re-projection.
**Dependencies**: Phase 1  
**Exact deliverables**:
- `alpine_explorer/core/geospatial_loader.py`
- `tests/test_geospatial_loader.py`
- `benchmarks/loader_memory_benchmark.py`
**Success Criteria**:
1. Continuous extraction of 10,000+ patches with flat RAM footprint under 500 MB.
2. Correct RGB channel extraction validated against known radiometric standards.
3. Zero missing or corrupt patch reads across all 9 SuperDove strips.
**Test Strategy**: Synthetic GeoTIFF tests, window boundary clipping tests, memory profiling over 1,000 iterations.  
**Scientific Risks**: Boundary artifacts at scene edges; nodata padding causing artificial edge gradient features.  
**Completion Evidence**: Memory profiling benchmark log and unit test green report.  
**Plans**: 2 plans

Plans:
- [x] 02-01: Core GeospatialPatchDataset, WorkerHandleCache, and sensor-verified spectral routing
- [x] 02-02: Performance benchmarking harness and comprehensive automated Pytest suite

---

### Phase 3: UDM2 Processing and Cloud/Snow Quality Assessment
**Goal**: Systematically evaluate PlanetScope 8-band UDM2 quality masks to filter unusable atmospheric artifacts without dropping genuine snow.  
**Depends on**: Phase 1, Phase 2  
**Requirements**: [UDM-01, UDM-02, UDM-03]  
**Objectives**:
- Extract pixel-level quality flags: clear, snow, shadow, light haze, heavy haze, cloud, and unmapped/nodata.
- Construct quality manifest filtering unusable patches (valid fraction $\ge 0.95$, cloud $\le 0.05$).
- Ensure UDM2 is strictly employed for sample quality auditing and never fed as a direct neural network input.
**Scope**: Batch mask analysis, patch quality labeling, atmospheric condition distribution analysis.  
**Existing code to reuse**: `core/udm2_processor.py`, `scratch/phase7/build_patch_manifest.py`.  
**New implementation requirements**:
- Standardized `UDM2QualityFilter` with configurable acceptance thresholds.
- Manifest generation tracking valid fraction, cloud fraction, and snow fraction across all 13,834 patches.
- Diagnostic script reporting false cloud vs snow confusion in UDM2 itself.
**Dependencies**: Phase 1, Phase 2  
**Exact deliverables**:
- `alpine_explorer/core/udm2_quality.py`
- `alpine_explorer/data/manifests/patch_manifest_v2.csv`
- `tests/test_udm2_quality.py`
**Success Criteria**:
1. 13,834 patches categorized into quality accepted (9,645 expected) vs rejected (4,189 expected).
2. Architectural verification that UDM2 masks are completely absent from model input tensors.
3. Unit test coverage over all 8 UDM2 bitflags and combinations.
**Test Strategy**: Tests on synthetic masks with known cloud/shadow patterns, assert valid fraction calculations.  
**Scientific Risks**: UDM2 known flaws where thin high-altitude clouds are labeled as snow or vice-versa.  
**Completion Evidence**: Verified patch manifest CSV with summary statistics and test run output.  
**Plans**: 2 plans

Plans:
- [x] 03-01: Core atmospheric quality engine, UDM2QualityPolicy, vectorized masks, and unit tests
- [x] 03-02: Batch quality manifest generator, statistical quality reporting, and manifest integrity test suite

---

### Phase 4: Human Ground-Truth Reconstruction
**Goal**: Synthesize, verify, and freeze a gold-standard human review dataset across legacy and Phase 7 annotation campaigns.  
**Depends on**: Phase 1, Phase 3  
**Requirements**: [GT-01, GT-02, GT-03]  
**Objectives**:
- Unify 229 legacy review records (225 completed, 4 skipped) with the 100 frozen Phase 7 records.
- Preserve SHA256 integrity of `human_review_v2_frozen.csv` (`F63E0BCB028D...`).
- Map all annotations into the canonical 6-class taxonomy (`forest`, `snow_ice`, `water`, `urban`, `barren`, `cloud`).
**Scope**: Dataset harmonization, schema normalization, cryptographic integrity verification, disagreement resolution.  
**Existing code to reuse**: `scratch/snow_candidates_human_review.csv`, `scratch/phase7/human_review_v2_frozen.csv`, `scratch/phase7/blind_reviewer_v2.py`.  
**New implementation requirements**:
- Immutable `GroundTruthRegistry` providing access to validated labels.
- Handling of mixed, uncertain, and nodata patches with clear scientific exclusion rules.
- Cryptographic hash regression test in CI/test suite.
**Dependencies**: Phase 1, Phase 3  
**Exact deliverables**:
- `alpine_explorer/core/ground_truth_manager.py`
- `alpine_explorer/data/ground_truth/gold_standard_labels.csv`
- `tests/test_ground_truth_integrity.py`
**Success Criteria**:
1. Zero mutation of `human_review_v2_frozen.csv` SHA256 (`F63E0BCB028D291B690A5D2B5CB8001312ECC4233C0F9298FBAFF899BCCA65BF`).
2. 562 total human-reviewed candidate patches across 3 review campaigns audited and structured with full provenance (156 locked test, 55 historical validation, 103 pending leakage audit, 196 training candidates, 52 excluded/ambiguous).
3. Clear separation between training-eligible samples and strictly locked test evaluation samples.
**Test Strategy**: SHA256 hash assertions, categorical integrity checks, bounding box coordinate verification.  
**Scientific Risks**: Small sample size in minority classes (urban, water); subjective human label ambiguity on mixed terrain.  
**Completion Evidence**: Ground truth audit report and passing integrity test suite.  
**Plans**: 2 plans

Plans:
- [x] 04-01: Core Ground-Truth Data Models & Registry Manager
- [x] 04-02: Batch Harmonization, Gold-Standard Catalog & Audit Suite

---

### Phase 5: Geographic and Temporal Leakage-Aware Dataset Splitting
**Goal**: Implement spatial buffer zones and temporal holdout partitions guaranteeing zero data leakage between training and evaluation.  
**Depends on**: Phase 3, Phase 4  
**Requirements**: [SPLIT-01, SPLIT-02, SPLIT-03]  
**Objectives**:
- Implement spatial buffer clustering ($\ge 2\text{ km}$ buffer) to prevent spatial autocorrelation leakage.
- Design temporal holdouts ensuring models are evaluated on unseen acquisition dates.
- Assign all patches in `patch_manifest_v2.csv` to `train`, `val`, or `locked_test` splits.
**Scope**: Geospatial distance algorithms, UTM coordinate clustering, split manifest generation, spatial leak verification.  
**Existing code to reuse**: `scratch/phase6_4/reports/final_scientific_audit_report.md`, `scratch/phase7/patch_manifest_v1.csv`.  
**New implementation requirements**:
- Spatial clustering splitter (`core/dataset_splitter.py`) enforcing buffer boundaries.
- Verification algorithm computing minimum distance between all train and test coordinate pairs.
- Export of frozen split indices with immutable hashes.
**Dependencies**: Phase 3, Phase 4  
**Exact deliverables**:
- `alpine_explorer/core/dataset_splitter.py`
- `alpine_explorer/data/splits/dataset_splits_v2.json`
- `tests/test_spatial_leakage.py`
**Success Criteria**:
1. Exactly 0.0% spatial overlap between train and test patches.
2. Minimum pairwise Euclidean/Haversine distance between train and test centroids $\ge 2.0\text{ km}$.
3. Evaluation splits contain independent temporal acquisitions.
**Test Strategy**: Exhaustive pairwise distance calculation tests; assertion of disjoint patch IDs.  
**Scientific Risks**: Overly aggressive spatial buffering reducing available training volume for rare classes.  
**Completion Evidence**: Spatial leakage audit report, GIS split boundary visualization, and test pass log.  
**Plans**: 2 plans

Plans:
- [x] 05-01: Spatial Buffer Engine, Distance Vectorization & Core Dataset Splitter
- [x] 05-02: Split Manifest Generation, Mathematical Leakage Audit & Full Verification Suite

---

### Phase 6: RGB, 4-Band and 8-Band Swin Transformer Model Architecture
**Goal**: Implement a modular Swin-Tiny Transformer architecture supporting 3-channel, 4-channel, and 8-channel multispectral inputs with elevation-aware ridge line gating.  
**Depends on**: Phase 2  
**Requirements**: [ARCH-01, ARCH-02, ARCH-03]  
**Objectives**:
- Construct pluggable spectral input adapters for RGB (3-ch), RGB+NDSI (4-ch), and SuperDove (8-ch).
- Implement elevation-aware ridge line override (Sobel gradient edge filter) to eliminate snow/cloud confusion at high altitudes.
- Guarantee strict logit output contract (raw logits to loss, no embedded softmax).
**Scope**: PyTorch `nn.Module` classes, Hugging Face `SwinForImageClassification` / `timm` integration, Sobel operators.  
**Existing code to reuse**: `core/terrain_classifier.py`, `core/loss.py`, `scratch/phase6_4/verify_model_loss_contract.py`.  
**New implementation requirements**:
- Clean modular model definition in `core/models/swin_multispectral.py`.
- Dynamic elevation gate with calibrated Sobel ridge-line sensitivity.
- Parameter freezing utilities supporting frozen-backbone (Exp B style) and selective fine-tuning.
**Dependencies**: Phase 2  
**Exact deliverables**:
- `alpine_explorer/core/models/swin_multispectral.py`
- `alpine_explorer/core/models/spectral_adapters.py`
- `tests/test_model_architecture.py`
**Success Criteria**:
1. Successful forward pass across 3-ch, 4-ch, and 8-ch tensors producing shape $(B, 6)$.
2. Output verified as unbounded raw logits (no softmax saturation).
3. Memory footprint $< 1.5\text{ GB}$ VRAM during forward pass with batch size 16.
**Test Strategy**: Gradient flow tests, dummy tensor forward passes, deterministic seed tests, parameter freeze assertions.  
**Scientific Risks**: Initializing 8-band projection weights from 3-channel RGB pretrained weights without destabilizing early representations.  
**Completion Evidence**: Model architecture summary report, parameter count breakdown, and test suite green output.  
**Plans**: 2 plans

Plans:
- [x] 06-01: Modular Multispectral Input Adapter, Replicate-Padded Sobel Filter & Morphological Ridge Override
- [x] 06-02: Unified Multispectral Swin-Tiny Architecture, Backward-Compatible Facade & 11-Test Verification Suite

---

### Phase 7: GPU Training, Experiment Tracking and Checkpointing
**Goal**: Execute reproducible, mixed-precision GPU training tailored to 4.0 GB VRAM with dynamic focal loss and checkpointing.  
**Depends on**: Phase 5, Phase 6  
**Requirements**: [TRAIN-01, TRAIN-02, TRAIN-03]  
**Objectives**:
- Implement PyTorch AMP (FP16) training pipeline running reliably on NVIDIA RTX 3050 Laptop GPU.
- Enforce dynamic class-weighted focal loss ($\gamma = 2.0$) with elevation scaling to prevent model collapse.
- Save structured checkpoints containing model weights, optimizer state, epoch metadata, and validation metrics.
**Scope**: Training loops, learning rate scheduling, mixed precision, gradient clipping, VRAM safeguards ($< 3.5\text{ GB}$).  
**Existing code to reuse**: `core/train.py`, `phase6_train.py`, `scratch/phase6_4/train_exp_b.py`, `core/loss.py`.  
**New implementation requirements**:
- Modular `Trainer` class with deterministic seeding (`torch.manual_seed(42)`).
- Metric tracking logging loss, accuracy, and macro-F1 per epoch to CSV and JSON.
- Memory watchdog halting training if VRAM approaches hardware ceiling.
**Dependencies**: Phase 5, Phase 6  
**Exact deliverables**:
- `alpine_explorer/core/training_pipeline.py`
- `alpine_explorer/configs/train_config.yaml`
- `scripts/train_model.py`
- `tests/test_training_smoke.py`
**Success Criteria**:
1. 1-epoch smoke test passes in $< 5\text{ minutes}$ on RTX 3050 without CUDA OOM.
2. VRAM utilization strictly bounded under 3.5 GB throughout execution.
3. Checkpoints correctly save and resume training state without metric degradation.
**Test Strategy**: Mock dataset smoke tests, VRAM allocation assertions, checkpoint reload parity verification.  
**Scientific Risks**: Thermal throttling on laptop GPU during full training runs; extreme class imbalance causing loss instability.  
**Completion Evidence**: Smoke test execution log, VRAM profile graph, and verified checkpoint artifact.  
**Plans**: 2 plans

Plans:
- [x] 07-01: Configuration Schema, Label-Sufficiency Gate, Measured Warmup Sizer & Decoupled Checkpointing
- [x] 07-02: Trainer Execution Engine, Production CLI Runner & Comprehensive Smoke Verification Suite

---

### Phase 8: Independent Scientific Evaluation, Uncertainty and Calibration
**Goal**: Perform single-shot evaluation on the locked test set with temperature scaling calibration, ECE measurement, and scientific audit.  
**Depends on**: Phase 7, Phase 4, Phase 5  
**Requirements**: [EVAL-01, EVAL-02, EVAL-03]  
**Objectives**:
- Tune optimal decision thresholds strictly on validation probabilities.
- Execute single-shot evaluation on the locked test set without iterative test-set leakage.
- Compute Expected Calibration Error (ECE), reliability diagrams, per-class precision/recall, and macro-F1.
- Audit performance gains directly against historical Phase 6.4 baseline.
**Scope**: Model calibration, temperature scaling, confusion matrix generation, statistical audit reporting.  
**Existing code to reuse**: `core/evaluator.py`, `scratch/phase6_4/evaluate_locked_test.py`, `scratch/phase6_4/reports/final_scientific_audit_report.md`.  
**New implementation requirements**:
- `ScientificEvaluator` computing ECE, Brier score, and Monte Carlo dropout uncertainty.
- Automated publication-quality confusion matrix figure generation.
- Structured comparative report contrasting against Phase 6.4 (34.62% acc, 0.1326 macro-F1, 10.59% snow precision).
**Dependencies**: Phase 7, Phase 4, Phase 5  
**Exact deliverables**:
- `alpine_explorer/core/scientific_evaluator.py`
- `alpine_explorer/reports/scientific_evaluation_report.md`
- `alpine_explorer/reports/test_metrics.json`
- `tests/test_evaluator.py`
**Success Criteria**:
1. Single-shot evaluation completed on locked test without retrospective threshold adjustment.
2. Significant improvement in snow precision ($\ge 40\%$ vs 10.59% baseline) and reduction in cloud-to-snow confusion.
3. Comprehensive calibration curves and uncertainty metrics documented.
**Test Strategy**: Unit test metric functions against synthetic confusion matrices; verify temperature scaling optimization.  
**Scientific Risks**: Distributional shift between validation acquisitions and locked test scenes causing calibration degradation.  
**Completion Evidence**: Signed scientific evaluation audit report with confusion matrices and ECE plots.  
**Plans**: 2 plans

Plans:
- [x] 08-01: Threshold Tuning, Temperature Scaling, and Calibration Primitives
- [x] 08-02: Scientific Evaluator, Report Generation, Two-Stage CLI & Baseline Re-verification

---

### Phase 9: Geospatial Inference, Map Tiles and Terrain Overlays
**Goal**: Build whole-scene sliding-window inference with overlap blending, georeferenced raster export, and Web Mercator tile generation.  
**Depends on**: Phase 6, Phase 8  
**Requirements**: [GEO-01, GEO-02, GEO-03]  
**Objectives**:
- Run sliding-window inference across multi-gigapixel GeoTIFFs with window blending to prevent edge seamlines.
- Export georeferenced classification GeoTIFFs preserving source CRS and spatial resolution.
- Generate standard Web Mercator XYZ Slippy tiles and vector GeoJSON masks for interactive web mapping.
**Scope**: Rasterio windowed inference, Gaussian overlap weighting, GDAL tile generation, GeoJSON vectorization.  
**Existing code to reuse**: `core/map_renderer.py`, `core/satellite_data.py`.  
**New implementation requirements**:
- `GeospatialInferenceEngine` streaming large rasters without loading full scenes into RAM.
- Fast tile server endpoint or static tile builder generating PNG tiles at zoom levels 10–15.
- Vector contour extractor converting classified raster clusters into GeoJSON polygons.
**Dependencies**: Phase 6, Phase 8  
**Exact deliverables**:
- `alpine_explorer/core/geospatial_inference.py`
- `alpine_explorer/core/tile_generator.py`
- `tests/test_geospatial_inference.py`
**Success Criteria**:
1. Whole-scene inference produces continuous, seamless terrain maps without visible patch grid lines.
2. Output GeoTIFF spatial bounds and CRS match input imagery within sub-pixel tolerance.
3. Slippy tiles load cleanly in MapLibre GL with low latency ($< 50\text{ ms}$ per tile).
**Test Strategy**: Verification of raster coordinates against reference control points; tile coordinate boundary tests.  
**Scientific Risks**: Inference coordinate drift caused by mismatched half-pixel affine transform offsets.  
**Completion Evidence**: Sample classified GeoTIFF, gdalinfo bounding box verification, and tile server test pass.  
**Plans**: 2 plans

Plans:
- [x] 09-01: Sliding-Window Inference, 2D Hann Blending, COG Export, and Vector Contours
- [x] 09-02: Web Mercator XYZ Slippy Tile Generator and Validation Test Suite

---

### Phase 10: AHP, Historical Climate and Environmental Suitability Engine
**Goal**: Upgrade the Analytic Hierarchy Process (AHP) and historical climate engine to compute explainable travel suitability with uncertainty penalties.  
**Depends on**: Phase 8, Phase 9  
**Requirements**: [AHP-01, AHP-02, AHP-03]  
**Objectives**:
- Synthesize multi-source environmental criteria: terrain slope/snow, live weather, road status, and 10-year monthly historical baselines.
- Implement mathematical consistency checking ($CR < 0.10$) for pairwise comparison matrices.
- Apply dynamic suitability discounts when terrain classification uncertainty or cloud cover is elevated.
**Scope**: Decision analysis mathematics, matrix algebra, climatological baseline integration, explainability scoring.  
**Existing code to reuse**: `core/ahp_engine.py`, `core/historical_engine.py`.  
**New implementation requirements**:
- Upgraded `SuitabilityEngine` integrating terrain confidence maps into safety weighting.
- Consistency ratio calculation using random index (RI) validation.
- Explainability breakdown returning weighted contributions of each factor to the final 0–100 score.
**Dependencies**: Phase 8, Phase 9  
**Exact deliverables**:
- `alpine_explorer/core/suitability_engine.py`
- `alpine_explorer/core/climate_baseline.py`
- `tests/test_suitability_engine.py`
**Success Criteria**:
1. Travel suitability score computed in $[0, 100]$ with transparent criterion breakdown.
2. All pairwise matrices verify $CR < 0.10$; inconsistent matrices automatically flagged.
3. Elevated cloud cover ($\ge 30\%$) or classification entropy mathematically penalizes suitability score.
**Test Strategy**: Boundary tests (extreme blizzard, clear summer, total cloud cover); mathematical proof of matrix eigenvalues.  
**Scientific Risks**: Subjective bias in expert pairwise priority rankings; failure to penalize high uncertainty leading to hazardous routes.  
**Completion Evidence**: AHP mathematical verification report and scenario sensitivity analysis table.  
**Plans**: 2 plans (10-01: AHP matrix engine and consistency validation, 10-02: Historical climate integration and uncertainty penalties).

Plans:
- [x] 10-01: Core AHP Engine, Pydantic Schemas, Saaty Consistency & Sensitivity Gradients
- [x] 10-02: 10-Year Climate Baselines, Z-Score Anomaly Detector & Environmental Suitability Coordinator

---

### Phase 11: FastAPI Backend and Next.js/React/Tailwind Dashboard
**Goal**: Replace the Streamlit prototype with an enterprise-grade full-stack architecture featuring a FastAPI REST API and Next.js dashboard.  
**Depends on**: Phase 9, Phase 10  
**Requirements**: [APP-01, APP-02, APP-03]  
**Objectives**:
- Develop high-throughput FastAPI REST API with Pydantic validation serving tiles, suitability, and model metrics.
- Build modern Next.js 14+ frontend with Tailwind CSS, MapLibre GL JS, and responsive layout.
- Re-implement interactive dashboard widgets: altimeter suitability gauge, radar charts, and terrain layer toggles.
**Scope**: REST API architecture, Next.js App Router, MapLibre GL map styling, client-server contract.  
**Existing code to reuse**: `app.py` (visual aesthetics, altimeter SVG calculations, color palettes), `core/pipeline_logger.py`.  
**New implementation requirements**:
- FastAPI application in `backend/app/` with OpenAPI documentation and CORS support.
- Next.js application in `frontend/` with TypeScript and MapLibre geospatial layer integration.
- API endpoints for `/api/v1/suitability`, `/api/v1/tiles/{z}/{x}/{y}`, and `/api/v1/regions`.
**Dependencies**: Phase 9, Phase 10  
**Exact deliverables**:
- `backend/app/main.py`
- `backend/app/routers/`
- `frontend/src/app/`
- `frontend/src/components/MapViewer.tsx`
- `tests/test_api_endpoints.py`
**Success Criteria**:
1. REST API responds in $< 100\text{ ms}$ for cached tiles and $< 500\text{ ms}$ for full suitability evaluations.
2. Next.js dashboard renders map, terrain overlays, altimeter gauge, and radar charts seamlessly.
3. Clean decoupled architecture allowing independent backend and frontend testing.
**Test Strategy**: FastAPI TestClient integration tests; frontend unit tests; end-to-end API response contract validation.  
**Scientific Risks**: WebGL context loss or memory leaks in MapLibre when rendering large raster terrain overlays.  
**Completion Evidence**: Passing API test suite, Swagger OpenAPI documentation page, and UI rendering screenshots.  
**Plans**: 3 plans (11-01: FastAPI REST service and schemas, 11-02: Next.js frontend setup and MapLibre map viewer, 11-03: Dashboard widgets and integration).

Plans:
- [x] 11-01: FastAPI REST API, Modular Routers & Automated Test Suite
- [x] 11-02: Next.js Frontend Setup, Tailwind Glassmorphism & MapLibre GL Integration
- [x] 11-03: Interactive Dashboard Widgets, Controls, Simulation & Full Integration

---

### Phase 11.1: Terrain Analysis and Scientific Visualization *(Inserted)*
**Goal**: Integrate bounded background terrain inference (`GeospatialInferenceEngine`), per-class $\text{km}^2$ analytics, unique `(region, scene, model, fingerprint, config)` result keying, and the 5-workspace dashboard UI.  
**Depends on**: Phase 9, Phase 11  
**Requirements**: [TERRAIN-01, TERRAIN-02, TERRAIN-03]  
**Plans**:
- [x] 11.1-01: Terrain Analysis Background Inference, Analytics & 5-Workspace UI

---

### Phase 12: Offline GPS Navigation and Grounded Agentic AI
**Goal**: Implement client-side offline GPS breadcrumb tracking and a safety-grounded agentic travel assistant with strict tool sandboxing.  
**Depends on**: Phase 10, Phase 11  
**Requirements**: [NAV-01, NAV-02, AI-01, AI-02]  
**Objectives**:
- Provide offline GPS breadcrumb recording via IndexedDB with return-track visualization and GPX export.
- Address browser background geolocation execution limits and power-saving throttling with clear user guidance.
- Build a grounded agentic AI assistant powered by sandboxed tool calls (terrain query, weather lookup, road status) with zero hallucinated conditions.
- Enforce strict safety guardrails preventing the AI from overriding official government travel warnings.
**Scope**: ServiceWorker, IndexedDB, Geolocation API, GPX serializer, LLM tool-calling agent, prompt injection defenses.  
**Existing code to reuse**: None (new research component).  
**New implementation requirements**:
- Offline storage manager in TypeScript (`frontend/src/lib/offline_gps.ts`).
- Grounded Agent service in Python (`backend/app/services/agentic_assistant.py`) with strict tool schemas.
- Adversarial test harness asserting zero ungrounded safety statements.
**Dependencies**: Phase 10, Phase 11  
**Exact deliverables**:
- `frontend/src/lib/offline_gps.ts`
- `frontend/src/components/GpsTracker.tsx`
- `backend/app/services/agentic_assistant.py`
- `tests/test_agent_safety.py`
- `tests/test_offline_gps.py`
**Success Criteria**:
1. GPS breadcrumbs record and persist in IndexedDB across page reloads without network connectivity.
2. Clean GPX file exported and verified in standard GIS software.
3. AI assistant answers queries exclusively using verified tool data and refuses unsafe travel overrides.
**Test Strategy**: Mock Geolocation API unit tests; red-teaming adversarial prompts testing safety boundaries.  
**Scientific Risks**: Device GPS multipath errors in steep mountain terrain; LLM reasoning drift under ambiguous tool responses.  
**Completion Evidence**: Offline tracking verification report and red-team safety evaluation transcript.  
**Plans**: 2 plans (12-01: Offline GPS tracking and GPX export, 12-02: Grounded agentic assistant and safety guards).

Plans:
- [x] 12-01: Offline GPS Breadcrumb Tracking, Background Throttling UX & GPX 1.1 Export
- [x] 12-02: Grounded Agentic AI Assistant & Safety Guardrails

---

### Phase 13: End-to-End Testing, Deployment, Documentation and Research Report
**Goal**: Complete end-to-end integration testing, containerized deployment, reproducibility artifacts, and academic Major Project thesis.  
**Depends on**: Phase 0 through Phase 12  
**Requirements**: [DOC-01, DOC-02, DOC-03]  
**Objectives**:
- Execute complete integration testing from raw GeoTIFF ingestion to UI rendering and agent interaction.
- Provide production containerization with Docker and Docker Compose.
- Author comprehensive academic Major Project Research Report detailing methodology, ablation studies, and limitations.
**Scope**: CI/CD automation, Docker orchestration, technical documentation, academic research thesis authoring.  
**Existing code to reuse**: `PROJECT_REPORT_DETAILS.md`, all phase summaries and evaluation reports.  
**New implementation requirements**:
- Root `docker-compose.yml` orchestrating FastAPI backend, Next.js frontend, and tile cache.
- Full-suite integration test runner (`tests/test_e2e_pipeline.py`).
- Publication-quality Major Project Report (`docs/MAJOR_PROJECT_REPORT.md`).
**Dependencies**: All preceding phases  
**Exact deliverables**:
- `docker-compose.yml`
- `Dockerfile.backend`
- `Dockerfile.frontend`
- `docs/MAJOR_PROJECT_REPORT.md`
- `tests/test_e2e_pipeline.py`
**Success Criteria**:
1. Single command (`docker compose up`) launches backend, frontend, and services cleanly.
2. 100% passing status across all unit, integration, and safety tests.
3. Major Project Research Report complete with literature review, methodology, benchmarks, and ethics discussion.
**Test Strategy**: Automated full-system smoke test in clean Docker environment.  
**Scientific Risks**: Differences in GPU driver or CUDA runtimes between local development and containerized environments.  
**Completion Evidence**: Full test suite pass log, container health check pass, signed major project thesis document.  
**Plans**: 2 plans (13-01: End-to-end testing and containerized deployment, 13-02: Major project research report and reproducibility package).

Plans:
- [ ] 13-01: End-to-End Pipeline Integration Suite & Docker Containerization
- [ ] 13-02: Academic Major Project Research Report
