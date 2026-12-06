---
last_mapped_commit: b523a718ca05a0e5f10e5cb17dd6dc2550854e9e
last_mapped_at: 2026-11-18
---
<!-- refreshed: 2026-11-18 -->

# Architecture

**Analysis Date:** 2026-11-18

## System Overview

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                       Presentation & Visualization Layer                     │
├──────────────────────────────┬───────────────────────────────────────────────┤
│     Streamlit Dashboard      │            Interactive Map Renderer           │
│   `alpine_explorer/app.py`   │    `alpine_explorer/core/map_renderer.py`     │
└──────────────┬───────────────┴───────────────────────┬───────────────────────┘
               │                                       │
               ▼                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                        Domain & Decision Engines                             │
├──────────────────────────────┬───────────────────────────────────────────────┤
│       AHP Safety Engine      │         Historical Baseline Engine            │
│ `alpine_explorer/core/       │ `alpine_explorer/core/historical_engine.py`   │
│  ahp_engine.py`              │                                               │
└──────────────┬───────────────┴───────────────────────┬───────────────────────┘
               │                                       │
               └───────────────────┬───────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                 Hybrid Terrain Inference & Grounding Layer                   │
│             `alpine_explorer/core/terrain_classifier.py`                     │
│  [SwinTerrainHead (Swin-T + DEMPatchEncoder + TemporalEmbedding +            │
│   ElevationAwareGate)]  ──►  [Spectral Pixel Loop + Geographic Overrides]    │
└──────────────────────────────────┬───────────────────────────────────────────┘
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                    Geospatial Ingestion & Spectral Layer                     │
├──────────────────────────────┬───────────────────────────────────────────────┤
│   Satellite Data Pipeline    │        GeoTIFF / UDM2 / DEM Loader            │
│ `alpine_explorer/core/       │ `alpine_explorer/core/tif_loader.py`          │
│  satellite_data.py`          │                                               │
└──────────────┬───────────────┴───────────────────────┬───────────────────────┘
               │                                       │
               ▼                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│              Shared Configuration, Observability & Persistence               │
│  Config: `alpine_explorer/config.py`                                         │
│  Trace Logger: `alpine_explorer/core/pipeline_logger.py`                     │
│  Raster Store: `alpine_explorer/satellite_data/`                             │
│  Checkpoints: `alpine_explorer/checkpoints/` & `alpine_explorer/scratch/`    │
└──────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────────┐
│               Offline Training, Loss & Scientific Audit Layer                │
│  Loss: `alpine_explorer/core/loss.py`                                        │
│  Metrics: `alpine_explorer/core/evaluator.py`                                │
│  Trainers: `alpine_explorer/core/train.py`, `alpine_explorer/phase6_train.py`│
│  Phase 6.4 Suite: `alpine_explorer/scratch/phase6_4/`                        │
│  Diagnostics: `alpine_explorer/failure_analysis.py`, `validation_suite.py`   │
└──────────────────────────────────────────────────────────────────────────────┘
```

## Component Responsibilities

| Component | Responsibility | File |
|-----------|----------------|------|
| Streamlit Dashboard | Renders UI controls, theme CSS, SVG altimeter, 6 analysis tabs, debug metrics from `outputs/evaluation_report.json`, and orchestrates the end-to-end inference pipeline | `alpine_explorer/app.py` |
| Central Configuration | Defines 8-band SuperDove band indices, spectral/cloud/elevation thresholds, seasonal priors, 5 hill station profiles with 12-month baselines, 6 terrain classes, AHP matrix, and model name | `alpine_explorer/config.py` |
| Pipeline Logger | Collects timestamped structured `LogEntry` records across pipeline stages (`INGESTION`, `VISION`, `AHP`, `VALIDATION`, `MAP`) for Tab 5 trace rendering | `alpine_explorer/core/pipeline_logger.py` |
| Satellite Data Pipeline | Facade coordinating GeoTIFF loading and DEM tile loading into a 7-element tuple consumed by inference and AHP | `alpine_explorer/core/satellite_data.py` |
| GeoTIFF & UDM2 Loader | Locates station/month rasters, performs windowed center-crop reads (`224×224`), scales uint16 reflectance, computes NDVI, snow score, brightness, spectral + UDM2 cloud masks (with snow protection), and loads DEM tiles | `alpine_explorer/core/tif_loader.py` |
| Terrain Classifier & Swin-T | Houses `SwinTerrainHead` (`DEMPatchEncoder`, `TemporalEmbedding`, `ElevationAwareGate`, `SobelEdgeDetector`), class-level checkpoint cache, and hybrid neural + empirical spectral/geographic grounding returning `ClassificationResult` | `alpine_explorer/core/terrain_classifier.py` |
| AHP Suitability Engine | Computes eigenvector priority weights and Consistency Ratio from `AHP_MATRIX`, enforces >70% cloud `DATA_INSUFFICIENT` gate, scores Safety/Weather/Accessibility/Scenic, and emits `SAFE`/`CAUTION`/`HAZARDOUS` verdict | `alpine_explorer/core/ahp_engine.py` |
| Historical Baseline Engine | Compares validated terrain probabilities against 10-year monthly station baselines, flags deviations >10%, and supplies 12-month trend data | `alpine_explorer/core/historical_engine.py` |
| Map Renderer | Builds Folium interactive satellite/topo maps: dominant-terrain rectangle + optional RGBA cloud overlay (`build_map`) and an 8×8 synthetic spatial safety grid (`build_safety_map`) | `alpine_explorer/core/map_renderer.py` |
| Dynamic Focal Loss | Context-aware training loss combining focal loss (`γ=2.0`), Sobel edge boost for `snow_ice`, winter/elevation bias, and Type-B Hard Negative Mining | `alpine_explorer/core/loss.py` |
| Model Evaluator | Computes sklearn classification metrics, Cohen's kappa, confusion matrix, per-class IoU, spatial splits, and writes `outputs/evaluation_report.json` | `alpine_explorer/core/evaluator.py` |
| Training & Experiment Pipelines | Fine-tunes `SwinTerrainHead` on GeoTIFF patch manifests with AMP, gradient accumulation, balanced sampling, validation threshold tuning, and locked test auditing | `alpine_explorer/core/train.py`, `alpine_explorer/phase6_train.py`, `alpine_explorer/scratch/phase6_4/train_exp_b.py` |

## Pattern Overview

**Overall:** Layered Hybrid Neuro-Symbolic Geospatial Pipeline (Streamlit UI → Raster Ingestion → Deep Vision Backbone + Deterministic Spectral/Geographic Grounding → Multi-Criteria Decision Analysis).

**Key Characteristics:**
- **Strict Grounded Inference:** Neural predictions from `SwinTerrainHead` are never consumed blindly by downstream scoring; `TerrainClassifier.classify()` grounds `cloud`, `snow_ice`, `forest`, and `water` against pixel-level multispectral evidence and geographic/seasonal constraints, then redistributes remaining probability mass across unfixed classes.
- **Backward-Compatible Provenance Wrapper:** `ClassificationResult(dict)` in `alpine_explorer/core/terrain_classifier.py` subclasses `dict` so downstream consumers (`AHPEngine`, `HistoricalEngine`, `MapRenderer`) treat it as a plain `{class: prob}` mapping while `app.py` inspects `.raw_probs` and `.spectral_evidence` for transparency.
- **Constructor-Injected Observability:** Every runtime service in `alpine_explorer/core/` accepts a `PipelineLogger` instance at construction time, decoupling stage tracing from stdout and UI rendering.
- **Separation of Runtime vs. Experimental ML:** Production serving lives in `alpine_explorer/core/` and loads `alpine_explorer/checkpoints/best_model.pt`, while iterative training, cloud-mask audits, threshold calibration, and locked-test validation live under `alpine_explorer/scratch/phase6_*`.
- **Workspace Dual-Structure:** Repository root (`D:\1830639`) hosts model-agnostic GSD governance/skills/workflows (`.agent/`, `.gsd/`, `adapters/`, `scripts/`), while the runnable Python application is self-contained inside `alpine_explorer/`.

## Layers

**Presentation Layer:**
- Purpose: Collects station/month/overlay selections, triggers analysis, caches session state, and renders gauges, Plotly charts, Folium maps, and pipeline traces.
- Location: `alpine_explorer/app.py`, `alpine_explorer/core/map_renderer.py`
- Contains: Streamlit layout, inline CSS/SVG (`render_altimeter`), Plotly charts, Folium map builders.
- Depends on: `alpine_explorer/config.py`, all runtime classes in `alpine_explorer/core/`.
- Used by: End users via `streamlit run app.py`.

**Decision & Validation Layer:**
- Purpose: Converts 6-class terrain probability vectors into actionable travel suitability scores (`0–100`), verdicts, textual rationales, and historical anomaly alerts.
- Location: `alpine_explorer/core/ahp_engine.py`, `alpine_explorer/core/historical_engine.py`
- Contains: `AHPEngine` (eigenvector weighting, cloud gating, 4 domain scoring functions) and `HistoricalEngine` (variance/anomaly checks).
- Depends on: `alpine_explorer/config.py`, `alpine_explorer/core/pipeline_logger.py`.
- Used by: `alpine_explorer/app.py`.

**Inference & Grounding Layer:**
- Purpose: Runs Vision Transformer inference on `224×224` RGB + DEM + Month inputs and applies deterministic pixel-level spectral and geographic overrides.
- Location: `alpine_explorer/core/terrain_classifier.py`
- Contains: `SwinTerrainHead`, `DEMPatchEncoder`, `TemporalEmbedding`, `ElevationAwareGate`, `SobelEdgeDetector`, `ClassificationResult`, `TerrainClassifier`.
- Depends on: `alpine_explorer/config.py`, `torch`, `transformers`, `scipy.ndimage`, `PIL`, `alpine_explorer/checkpoints/best_model.pt`.
- Used by: `alpine_explorer/app.py`, `alpine_explorer/validation_suite.py`, `alpine_explorer/failure_analysis.py`, training/evaluation scripts.

**Geospatial Ingestion Layer:**
- Purpose: Discovers station/month GeoTIFFs, decodes multispectral bands to reflectance `[0, 1]`, derives NDVI, snow score, brightness, spectral + UDM2 cloud masks, and loads/normalizes DEM tiles.
- Location: `alpine_explorer/core/satellite_data.py`, `alpine_explorer/core/tif_loader.py`
- Contains: `SatelliteDataPipeline`, `TifLoader`, `to_reflectance`, `compute_cloud_mask`.
- Depends on: `alpine_explorer/config.py`, `rasterio`, `scipy.ndimage`, `numpy`, `PIL`, `alpine_explorer/satellite_data/`.
- Used by: `alpine_explorer/app.py`, `alpine_explorer/failure_analysis.py`, `alpine_explorer/core/train.py`, `alpine_explorer/phase6_train.py`, `alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py`.

**Configuration & Observability Layer:**
- Purpose: Centralizes domain constants, spectral band definitions, station metadata, and structured execution trace logging.
- Location: `alpine_explorer/config.py`, `alpine_explorer/core/pipeline_logger.py`
- Contains: Pure constants/dictionaries (`HILL_STATIONS` expanded at import time for months `1..12`) and `LogEntry` / `PipelineLogger`.
- Depends on: `numpy` (in `config.py`), Python stdlib (`dataclasses`, `datetime`, `typing`).
- Used by: All layers.

**Offline Training, Evaluation & Audit Layer:**
- Purpose: Trains `SwinTerrainHead` checkpoints on GeoTIFF patch manifests, enforces preprocessing/loss contracts, calibrates decision thresholds on validation sets, and evaluates locked test splits.
- Location: `alpine_explorer/core/loss.py`, `alpine_explorer/core/train.py`, `alpine_explorer/core/evaluator.py`, `alpine_explorer/phase6_train.py`, `alpine_explorer/validation_suite.py`, `alpine_explorer/failure_analysis.py`, `alpine_explorer/scratch/phase6_2/`, `alpine_explorer/scratch/phase6_2_cloudmask/`, `alpine_explorer/scratch/phase6_3/`, `alpine_explorer/scratch/phase6_4/`
- Contains: Custom PyTorch `Dataset` classes (`TerrainDataset`, `Phase4Dataset`, `CachingTerrainDataset`, `LockedTestDataset`), `DynamicFocalLoss`, training CLIs, threshold tuning, and contract tests.
- Depends on: `alpine_explorer/config.py`, `alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/core/tif_loader.py`, `scikit-learn`, `rasterio`, `torch`.
- Used by: Developers and GSD verification workflows via CLI.

## Data Flow

### Primary Inference Request Path (Streamlit Dashboard)

1. **User Selection & Trigger:** User selects `city`, `selected_month_idx`, and `show_cloud` in the sidebar and clicks `RUN ANALYSIS` (`alpine_explorer/app.py:197-249`). Seeds (`np.random.seed(42)`, `torch.manual_seed(42)`) are enforced at module import (`alpine_explorer/app.py:10-15`).
2. **Raster & DEM Ingestion:** `SatelliteDataPipeline.fetch_image()` (`alpine_explorer/core/satellite_data.py:9-39`) invokes `TifLoader.load_tif()` (`alpine_explorer/core/tif_loader.py:107-303`) to locate the GeoTIFF under `satellite_data/`, center-crop large rasters (`>2000px` → `4000×4000` window) downsampled to `224×224`, extract RGB (`B6, B4, B2` for 8-band), scale reflectance (`cap=10000.0`), compute `ndvi_map`, `snow_score_map`, `brightness_map`, spectral `cloud_mask`, and bitwise-OR optional `_udm2.tif` bands 3/5/6 (subject to Snow Protection where `snow_score_map >= 0.02`). It then calls `TifLoader.load_dem_tile()` (`alpine_explorer/core/tif_loader.py:68-105`) to load `{city}_dem.tif` or generate a flat station-elevation plane. If no `.tif` exists, `app.py:284-286` halts via `st.stop()`.
3. **Hybrid Terrain Classification:** `TerrainClassifier.classify()` (`alpine_explorer/core/terrain_classifier.py:427-716`):
   - Runs `SwinTerrainHead.forward()` (`alpine_explorer/core/terrain_classifier.py:274-343`) on `(1, 3, 224, 224)` HF-normalized RGB, `(1, 1, 224, 224)` DEM tensor, `month`, and `snow_susceptibility` to produce `raw_probs`.
   - Executes a `224×224` pixel scan (`alpine_explorer/core/terrain_classifier.py:551-596`) computing empirical `actual_cloud_ratio`, `actual_forest_ratio`, `actual_snow_ratio`, and `actual_water_ratio`.
   - Applies deterministic grounding rules (`alpine_explorer/core/terrain_classifier.py:603-666`) fixing `cloud` to empirical mask, zeroing/capping/raising `snow_ice` per `can_snow`/`SEASONAL_SNOW_PRIOR`/`snow_susceptibility`, and bounding `forest` and `water`.
   - Redistributes remaining probability mass across unfixed classes (`alpine_explorer/core/terrain_classifier.py:671-696`) and returns `ClassificationResult(final_probs, raw_probs, spectral_evidence)`.
4. **AHP Suitability Scoring:** `AHPEngine.compute_score()` (`alpine_explorer/core/ahp_engine.py:24-69`) checks `cloud_mask` coverage against `MAX_CLOUD_FRACTION` (`0.70`, returning `DATA_INSUFFICIENT` if exceeded), scores Safety, Weather, Accessibility, and Scenic (`0–100`), computes weighted dot product against the AHP eigenvector, and assigns `SAFE`/`CAUTION`/`HAZARDOUS`.
5. **Historical Validation:** `HistoricalEngine.validate()` (`alpine_explorer/core/historical_engine.py:7-33`) diffs `terrain_probs` against `HILL_STATIONS[city]["baselines"][month]` and flags variances exceeding `±10%`.
6. **Map & Dashboard Rendering:** `MapRenderer.build_map()` and `MapRenderer.build_safety_map()` (`alpine_explorer/core/map_renderer.py:101-274`) generate Folium maps; `app.py:310-323` caches all outputs in `st.session_state.results` and renders KPI cards, SVG altimeter, Plotly charts, Folium widgets, and the `PipelineLogger` trace table.

### Offline Training & Audit Flow (Phase 6.4 Pipeline)

1. **Contract Verification:** `alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py` and `verify_model_loss_contract.py` validate 8-band/4-band RGB ordering, reflectance normalization, zero spatial leakage across TRAIN/VAL/TEST CSV manifests, and raw-logit loss compatibility.
2. **Patch Loading & Sampling:** `CachingTerrainDataset` (`alpine_explorer/scratch/phase6_4/train_exp_b.py:31-131`) opens each GeoTIFF lazily (`rasterio.open`), reads `224×224` windows by `(x, y)` coordinates from `train_tasks_split.csv`, normalizes RGB via `AutoImageProcessor`, pairs with station scalar DEM, and feeds a `WeightedRandomSampler` DataLoader (`num_workers=0`, `pin_memory=False`).
3. **Frozen-Backbone Training:** `train_exp_b()` (`alpine_explorer/scratch/phase6_4/train_exp_b.py:140-316`) freezes Swin backbone Stages 0–3, trains head + `DEMPatchEncoder` + `TemporalEmbedding` with `torch.amp.autocast('cuda')`, gradient accumulation, `model(..., return_logits=True)`, and class-weighted `CrossEntropyLoss`, checkpointing by composite validation score to `scratch/phase6_4/checkpoints_b/best_model.pt`.
4. **Threshold Tuning & Locked Evaluation:** `alpine_explorer/scratch/phase6_4/tune_threshold_validation.py` sweeps decision thresholds strictly on the 2,472-sample validation split (yielding $\tau^* = 0.34$), after which `evaluate_locked_test.py` runs single-shot evaluation on the 156-sample locked test split and writes JSON/Markdown audit reports to `alpine_explorer/scratch/phase6_4/reports/`.

**State Management:**
- **Process-level singleton cache:** `TerrainClassifier._cached_model` and `TerrainClassifier._cached_processor` (`alpine_explorer/core/terrain_classifier.py:388-389`) hold the loaded PyTorch model and HuggingFace image processor across requests within a Python process.
- **Per-session UI state:** `st.session_state.analysis_run` and `st.session_state.results` (`alpine_explorer/app.py:185-188, 310-323`) store the latest run output so toggling Dark Mode or Cloud Overlay does not re-run rasterio/Swin inference (only `MapRenderer.build_map()` re-executes on rerun at `alpine_explorer/app.py:339-340`).
- **Stateless engines:** `SatelliteDataPipeline`, `TifLoader`, `AHPEngine`, `HistoricalEngine`, `MapRenderer`, and `PipelineLogger` are freshly instantiated per analysis run.

## Key Abstractions

**`SwinTerrainHead`:**
- Purpose: Domain-adapted Vision Transformer fusing 3-channel RGB patch embeddings with gated DEM patch tokens (`DEMPatchEncoder`) and learned seasonal vectors (`TemporalEmbedding`), followed by a 6-class MLP head and soft `ElevationAwareGate`.
- Examples: `alpine_explorer/core/terrain_classifier.py:203-343`, extended in `alpine_explorer/scratch/phase6_3/model_a.py:11-90` (`SwinTerrainHeadDirectionA`).
- Pattern: PyTorch `nn.Module` wrapping HuggingFace `SwinModel`; callers MUST pass `return_logits=True` during training and leave default `return_logits=False` for inference probabilities.

**`ClassificationResult(dict)`:**
- Purpose: Preserves plain-dictionary probability semantics (`{class_name: float}`) while attaching `.raw_probs` and `.spectral_evidence` metadata for UI inspection and debugging.
- Examples: `alpine_explorer/core/terrain_classifier.py:373-382`, consumed in `alpine_explorer/app.py:415-452`.
- Pattern: Built-in `dict` subclass with auxiliary attributes.

**`PipelineLogger` & `LogEntry`:**
- Purpose: Captures structured execution traces without coupling core logic to Streamlit or standard logging handlers.
- Examples: `alpine_explorer/core/pipeline_logger.py:5-20`, injected into every class under `alpine_explorer/core/` (headless callers/datasets define minimal `_SilentLogger` / `DummyLogger` duck types).
- Pattern: Dependency-injected event collector (duck-typed `.log(stage, event, detail, icon)`).

**`DynamicFocalLoss` (`WeightedTerrainLoss`):**
- Purpose: Training criterion combining focal weighting, Sobel edge snow boost, winter/altitude alpha modulation, and Type-B Hard Negative Mining (topographic shadow predicted as cloud).
- Examples: `alpine_explorer/core/loss.py:28-217`, used by `alpine_explorer/core/train.py`, `alpine_explorer/phase6_train.py`, `alpine_explorer/smoke_test.py`.
- Pattern: Stateful `nn.Module` registering non-trainable Sobel convolution buffers and returning `(loss, diag_dict)`.

**`TifLoader` Spectral/Masking Functions:**
- Purpose: Standardized reflectance conversion and multispectral cloud detection shared across inference and preprocessing contract verification.
- Examples: `to_reflectance()` and `compute_cloud_mask()` in `alpine_explorer/core/tif_loader.py:10-57`, `TifLoader` in `alpine_explorer/core/tif_loader.py:60-303`.
- Pattern: Pure NumPy/Rasterio transformation functions + stateful path-resolving loader class.

## Entry Points

**Web Dashboard (Primary Runtime):**
- Location: `alpine_explorer/app.py`
- Triggers: `streamlit run app.py` (executed with CWD = `alpine_explorer/`).
- Responsibilities: Initializes determinism, renders Streamlit UI, runs the full ingestion → classification → AHP → historical → map pipeline, displays results and debug metrics.

**Core Model Trainer (Simple Directory Format):**
- Location: `alpine_explorer/core/train.py`
- Triggers: `python core/train.py --data_dir ./training_data --epochs 30 --lr 1e-4`
- Responsibilities: Loads `images/` + `labels.csv`, trains `SwinTerrainHead` with differential LRs and `DynamicFocalLoss`, saves `checkpoints/best_model.pt` and `final_model.pt`.

**Phase 6 Resumable Patch Trainer:**
- Location: `alpine_explorer/phase6_train.py`
- Triggers: CLI invocation (`python phase6_train.py ...`) from `alpine_explorer/`.
- Responsibilities: Streams `224×224` windows from large GeoTIFFs via `Phase4Dataset`, runs AMP + gradient accumulation with atomic `last_model.pt`/`best_model.pt` checkpointing and CSV logging.

**Phase 6.4 Experiment & Audit CLIs (Current Verified ML Workflow):**
- Location: `alpine_explorer/scratch/phase6_4/train_exp_b.py`, `train_exp_c.py`, `tune_threshold_validation.py`, `evaluate_locked_test.py`, `verify_model_loss_contract.py`, `test_preprocessing_contract.py`
- Triggers: Direct Python CLI execution.
- Responsibilities: Verifies data/model contracts, trains frozen-backbone baseline (Exp B) and QC-filtered (Exp C) models, tunes validation threshold, and executes single-shot locked test audit.

**Diagnostics & Validation CLIs:**
- Location: `alpine_explorer/failure_analysis.py`, `alpine_explorer/validation_suite.py`, `alpine_explorer/smoke_test.py`
- Triggers: Direct Python CLI execution from `alpine_explorer/`.
- Responsibilities: Scans `satellite_data/` for model vs. baseline/pixel deviations (`failure_analysis.py` → `failure_results.json` / `failure_report.html`), extracts/evaluates manual patch folders (`validation_suite.py`), and runs GPU forward/backward smoke checks (`smoke_test.py`).

## Architectural Constraints

- **Working Directory & Import Resolution:** All modules under `alpine_explorer/` use bare imports (`from config import ...`, `from core.tif_loader import ...`) and relative runtime paths (`"satellite_data"`, `"checkpoints/best_model.pt"`, `"outputs/evaluation_report.json"`, `"assets/logo.jpg"`). Always execute runtime/CLI entry points from `alpine_explorer/` or prepend `alpine_explorer/` to `sys.path`.
- **Hardware & Threading (Windows + 4 GB VRAM):** Target GPU is NVIDIA GeForce RTX 3050 Laptop (4.0 GB VRAM) on Windows 11. PyTorch `DataLoader` MUST use `num_workers=0` and `pin_memory=False` to prevent Windows multiprocessing pickling crashes with open `rasterio` handles and VRAM oversubscription. Set `GDAL_CACHEMAX=64`, use `torch.amp.autocast('cuda')`, and keep `torch.no_grad()` around frozen Swin stages (`alpine_explorer/core/terrain_classifier.py:290-325`).
- **Global / Mutable State:**
  - `TerrainClassifier._cached_model` and `_cached_processor` (`alpine_explorer/core/terrain_classifier.py:388-389`) are class-level singletons; mutating model weights or switching checkpoints requires clearing these attributes or restarting the process.
  - `alpine_explorer/config.py:98-103` mutates `HILL_STATIONS` in place at import time (popping `"default"` and expanding integer keys `1..12`).
  - `alpine_explorer/app.py:10-15` and `alpine_explorer/core/terrain_classifier.py:24-25` mutate global NumPy/PyTorch RNG and cuDNN determinism flags at import time.
- **Circular Imports:** None detected. Import graph is strictly acyclic: `config` & `pipeline_logger` (leaves) ← `tif_loader`, `terrain_classifier`, `ahp_engine`, `historical_engine`, `map_renderer`, `loss`, `evaluator` ← `satellite_data` (lazy-imports `TifLoader` inside `fetch_image`) ← `app.py` / trainers.
- **Offline / Hub Mode:** `SwinTerrainHead` and `AutoImageProcessor` load `microsoft/swin-tiny-patch4-window7-224` via HuggingFace `transformers`. Phase 6.4 scripts explicitly enforce `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` (`alpine_explorer/scratch/phase6_4/train_exp_b.py:3-4`) relying on local HF cache; production `TerrainClassifier` does not set offline flags and requires cached weights or internet access on first load.
- **Strict GeoTIFF Requirement in UI:** `app.py:284-286` aborts execution (`st.stop()`) if no matching `.tif` exists under `satellite_data/`; although `TifLoader` logs "Falling back to Demo Mode", no synthetic image generator is implemented.

## Anti-Patterns

### Manual Unrolling of `SwinTerrainHead.forward()` in Training Loops

**What happens:** `alpine_explorer/core/train.py:230-247, 276-293` and `alpine_explorer/smoke_test.py:62-74` manually invoke `model.backbone.embeddings`, `model.dem_encoder`, `model.temporal_embedding`, `model.backbone.encoder`, `model.norm`, `model.fc1`, `model.fc2` inline instead of calling `model(...)`.
**Why it's wrong:** Duplicates forward-pass logic across files, bypasses `backbone_trainable` memory guards, and silently drifts whenever `SwinTerrainHead` changes.
**Do this instead:** Call `logits, _ = model(pv, dem=dem, month=months, return_logits=True)` as implemented in `alpine_explorer/scratch/phase6_4/train_exp_b.py:201`.

### Passing Batched `month` Tensors Through `ElevationAwareGate`

**What happens:** `ElevationAwareGate.forward()` (`alpine_explorer/core/terrain_classifier.py:97-101`) extracts only `month[0].item()` when given a batched tensor and applies that single month's seasonal prior to every sample in the batch.
**Why it's wrong:** In mixed-month training/validation batches, samples from summer and winter receive the same snow/cloud logit offset (which `SwinTerrainHeadDirectionA` in `alpine_explorer/scratch/phase6_3/model_a.py:78-80` explicitly had to bypass).
**Do this instead:** Vectorize `SEASONAL_SNOW_PRIOR` lookup per sample in `ElevationAwareGate.forward()` using tensor indexing over `month`, or bypass `ElevationAwareGate` cleanly when `return_logits=True` during training.

### Inconsistent 8-Band PlanetScope RGB Channel Ordering

**What happens:** `alpine_explorer/validation_suite.py:100-102` reads bands `(1, 2, 3)` as `(R, G, B)` regardless of band count, whereas 8-band PlanetScope SuperDove true color is `(R=6, G=4, B=2)` (and 4-band is `(R=3, G=2, B=1)`).
**Why it's wrong:** Produces false-color coastal-blue/green/blue patches that violate the model's RGB training contract and corrupt manual labeling/evaluation.
**Do this instead:** Reuse the band-mapping contract from `alpine_explorer/core/tif_loader.py:160-166` (verified by `alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py`): bands `6, 4, 2` for 8-band rasters and `3, 2, 1` for 3/4-band rasters.

### Pure-Python Nested Pixel Loops on Raster Arrays

**What happens:** `TerrainClassifier.classify()` (`alpine_explorer/core/terrain_classifier.py:551-591`) loops over `for y in range(height): for x in range(width):` (`50,176` iterations per `224×224` tile) to tally cloud, forest, water, and snow pixels.
**Why it's wrong:** Adds avoidable CPU latency on every inference call and duplicates threshold logic already vectorized in `compute_cloud_mask()`.
**Do this instead:** Compute mutually exclusive boolean masks using vectorized NumPy operations on `cloud_mask_resized`, `ndvi_resized`, `brightness_resized`, and `snow_score_resized`.

### UI / Docstring Architecture Drift from Code

**What happens:** `alpine_explorer/app.py:229-240, 266-268` and `alpine_explorer/core/train.py:4-6` describe a "4-channel RGB + NDSI Early Fusion" and an in-network "Spectral Gate" with "Sobel ridge-line override", none of which exist in `SwinTerrainHead` (`alpine_explorer/core/terrain_classifier.py:203-343` takes 3-channel RGB + optional 1-channel DEM mid-fusion, and `SobelEdgeDetector` is never called by `SwinTerrainHead` or `TerrainClassifier`).
**Why it's wrong:** Misleads developers and evaluators into writing incompatible loaders or checkpoints.
**Do this instead:** Treat `alpine_explorer/core/terrain_classifier.py` and `alpine_explorer/config.py` as the authoritative architecture spec and keep UI explainer text synchronized when modifying model inputs or gates.

### Serving Unpromoted Checkpoints

**What happens:** `TerrainClassifier.__init__()` (`alpine_explorer/core/terrain_classifier.py:401`) hardcodes `"checkpoints/best_model.pt"` (322 MB Phase 6 checkpoint), while the audited Phase 6.4 winning model resides at `alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt` (113 MB) and requires the calibrated snow decision threshold ($\tau^* = 0.34$).
**Why it's wrong:** Production inference does not automatically benefit from validated Phase 6.4 improvements or threshold calibration.
**Do this instead:** Promote verified checkpoints explicitly into `alpine_explorer/checkpoints/` via a versioned manifest/config constant in `alpine_explorer/config.py` rather than hardcoding paths inside `TerrainClassifier`.

## Error Handling

**Strategy:** Defensive graceful degradation with structured trace logging in the UI runtime, paired with fail-fast assertions in Phase 6.4 contract verification scripts.

**Patterns:**
- **Graceful Degradation (Runtime):**
  - Missing or corrupt `.tif` returns a 6-tuple of `None` + fallback metadata (`alpine_explorer/core/tif_loader.py:135-138, 301-303`); `app.py:284-286` surfaces `st.error()` and calls `st.stop()`.
  - Missing DEM tile falls back to a uniform elevation plane from `HILL_STATIONS[city]["elevation"]` (`alpine_explorer/core/tif_loader.py:99-105`).
  - Missing or corrupt UDM2 mask logs a warning and continues using the spectral-only cloud mask (`alpine_explorer/core/tif_loader.py:264-267`).
  - Missing checkpoint or missing `transformers` disables neural inference (`self.model = None`), logs a warning, initializes uniform `raw_probs`, and relies entirely on deterministic spectral/geographic grounding (`alpine_explorer/core/terrain_classifier.py:419-424, 445-447`).
- **Cloud Coverage Gate:** `AHPEngine.compute_score()` short-circuits when `cloud_pct > 0.70`, returning `verdict = "DATA_INSUFFICIENT"` with zeroed sub-scores rather than misleading suitability ratings (`alpine_explorer/core/ahp_engine.py:32-47`).
- **Training Resilience:** `alpine_explorer/phase6_train.py` catches `KeyboardInterrupt` and CUDA OOM to save emergency checkpoints (`checkpoints/emergency_last_model.pt`); `alpine_explorer/scratch/phase6_4/train_exp_b.py` periodically runs `gc.collect()` and `torch.cuda.empty_cache()` every 200 steps.

## Cross-Cutting Concerns

**Logging:**
- Runtime pipeline events use `PipelineLogger` (`alpine_explorer/core/pipeline_logger.py`), which records `(stage, event, detail, timestamp, icon)` entries in memory and displays them as an HTML badge table in Tab 5 (`alpine_explorer/app.py:523-530`).
- Training, evaluation, and diagnostic CLIs print directly to `stdout` (often with `flush=True`) and write epoch metrics to CSV files (`training_log*.csv`) or JSON/Markdown reports (`outputs/evaluation_report.json`, `scratch/phase6_4/reports/`).

**Validation:**
- **Runtime domain validation:** Multispectral reflectance clamping (`[0, 1]` with out-of-range warning in `to_reflectance()`), AHP Consistency Ratio check (`CR < 0.10`), cloud fraction gating (`>70%`), and geographic/seasonal terrain probability grounding in `TerrainClassifier.classify()`.
- **Offline ML validation:** Automated contract scripts (`alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py`, `verify_model_loss_contract.py`), spatial train/val/test split leakage checks, validation-only threshold tuning, and single-shot locked test auditing.

**Authentication:** Not applicable — local single-user Streamlit dashboard and CLI tooling with no user accounts, API auth, or secrets management. Map tiles are fetched anonymously from public Google Satellite Hybrid and OpenTopoMap URLs (`alpine_explorer/core/map_renderer.py:109-119`), and base Swin weights are downloaded from public HuggingFace Hub.

---

*Architecture analysis: 2026-11-18*
