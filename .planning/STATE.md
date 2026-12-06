---
gsd_state_version: '1.0'
status: phase_12_completed
progress:
  total_phases: 14
  completed_phases: 13
  total_plans: 33
  completed_plans: 26
  percent: 79
---

# Project State

## Project Reference

See: `.planning/PROJECT.md` (updated 2026-11-19)

**Core value:** Deliver scientifically verified, georeferenced mountain terrain intelligence and explainable travel suitability assessments that strictly eliminate false snow/cloud hallucinations without over-claiming automated safety guarantees.  
**Current focus:** Phase 12 Completed — Ready for Phase 13: End-to-End Verification & Research Documentation

## Current Position

Phase: 13 of 13 (Phase 13: End-to-End Verification, Containerization & Research Documentation)  
Status: Phase 12 executed and verified (12-01, 12-02, 12-VERIFICATION.md). 25/25 Phase 11-12 tests passing; Next.js build passing.  
Last activity: 2026-12-06 — Executed Phase 12 (12-01 and 12-02) fulfilling NAV-01, NAV-02, AI-01, AI-02.  

Progress: [█████████████░] 79%

## Historical Context & Baseline

- **Phase 0 Audit**: Brownfield audit completed. All 17 legacy composites, 9 PlanetScope SuperDove strips, frozen reviews (`human_review_v2_frozen.csv`, SHA256 `F63E0BCB028D291B690A5D2B5CB8001312ECC4233C0F9298FBAFF899BCCA65BF`), and Phase 6.4 checkpoints reconciled.
- **Phase 1 Registry**: Canonical registry locked with 17 composites and 9 SuperDove strips in `alpine_explorer/data/registry/`. Duplicate isolation enforced for Manali April (`is_duplicate: true`, `exclude_from_splits: true`). Fast header inspection achieves 2.56 ms/asset (0.103 s total). Deep SHA256 audit completed with 0 mismatches across 35 rasters.
- **Phase 2 Geospatial Loader**: Out-of-core windowed 224×224 patch extraction implemented in `GeospatialPatchDataset`. Sensor-verified spectral routing for 4-band Dove Classic and 8-band SuperDove verified. Windows `spawn` multiprocessing with `WorkerHandleCache` bounded to max 4 handles per worker. Memory benchmark confirmed delta of 55.1 MB ($\ll 1.0\text{ GB}$). 11/11 Pytest tests passed.
- **Phase 3 UDM2 Processing**: Parsed 8-band UDM2 specifications with vectorized calculations. Created `patch_manifest_v2.json`, `patch_manifest_v2.csv`, and `quality_report_v2.json`. Classified 13,834 patches across 9 strips: 4,095 clear (29.6%), 5,334 snow candidates (38.6%), 55 cloud training pool (0.4%), 332 mixed uncertain (2.4%), 4,018 rejected (29.0%). 69 mixed snow/cloud patches flagged. 33/33 Pytest tests passed.
- **Phase 4 Ground Truth**: Ingested and harmonized all 562 annotations across 3 review campaigns (`snow_candidates`: 229, `human_review_v2_frozen`: 100, `gui_tasks_v2`: 233). Standardized 510 pure observations into canonical 6-class taxonomy (`forest`: 18, `snow_ice`: 334, `water`: 1, `urban`: 2, `barren`: 28, `cloud`: 127) and quarantined 52 ambiguous/nodata samples (`AMBIGUOUS_MIXED`: 10, `EXCLUDED_NODATA_OR_SKIPPED`: 42). Enforced strict evaluation reservations: 156 `LOCKED_TEST`, 55 `HISTORICAL_VALIDATION`, 102 `PENDING_SPATIAL_LEAKAGE_AUDIT`, 197 `TRAINING_CANDIDATE_PENDING_BUFFER`. Attached native UTM bounding boxes and CRS. Verified SHA256 stability of frozen sources. 60/60 tests passing across all suites.
- **Phase 5 Dataset Splitting**: Built `SpatialBufferEngine` with SciPy cKDTree and Haversine geodesics. Partitioned 562 ground-truth records (197 `supervised_train`, 157 `supervised_val`, 156 `locked_test`, 52 `excluded_ambiguous`) and 13,834 SuperDove patches (1,104 `ssl_train_pool`, 2,664 `unlabelled_val_pool`, 8,495 `buffer_quarantined`, 1,571 `rejected_pool`). Guaranteed minimum separation: 302.74 km (supervised train to locked test), 296.39 km (supervised train to val), 2,013.09 m (SSL train to locked test), and 2,006.47 m (SSL train to val). Enforced permanent quarantine of Manali March (0 patches in training). Emitted `dataset_splits_v2.json`, `spatial_leakage_audit_v2.json`, `spatial_leakage_audit_v2.md`, synchronized manifests. 78/78 tests passing across all suites.
- **Phase 6 Swin Transformer Architecture**: Implemented modular `MultispectralInputAdapter` mapping $C \in \{3, 4, 8\} \to 3$ with exact Step 0 identity ($x_{\text{adapted}} \equiv x[:, :3]$), replicate-padded `SobelEdgeDetector` eliminating boundary artifacts ($< 0.0001$ edge energy), and post-head `MorphologicalRidgeOverride`. Built unified `MultispectralSwinTerrainClassifier` with staged freezing (stages 0 & 1 frozen, stages 2 & 3 trainable, 94.6% trainable params, 620 MB FP16 peak VRAM), gradient checkpointing, DEM mid-fusion bypass degradation (`dem=None`), temporal bypass degradation (`month=None`), and strict raw logits contract outputting unnormalized logits `Tensor[B, 6]` (zero embedded softmax). Provided backward-compatible facade in `terrain_classifier.py`. 106/106 tests passing across all 8 project test suites.
- **Phase 7 GPU Training Infrastructure**: Implemented complete PyTorch AMP (FP16) training pipeline in `alpine_explorer/core/training_pipeline.py` with `configs/train_config.yaml` and CLI runner `scripts/train_model.py`. Enforced `LabelSufficiencyGate` halting full 6-class training with `InsufficientClassLabelsError` on the current 197-sample split (185 snow_ice, 12 barren). Built `MeasuredWarmupSizer` empirically profiling forward/backward/step cycles (Batch 16 peak VRAM = 642.6 MB $\ll 3.5\text{ GB}$ on RTX 3050). Implemented decoupled `CheckpointManager` atomically saving `best_macro_f1.pt`, `best_snow_f1.pt`, and `latest_checkpoint.pt`. Implemented unweighted uniform focal loss baseline ($\alpha_c = 1.0, \gamma = 2.0$) with zero leakage, RGB-only controlled mode, ridge override disabled by default, zero routine `empty_cache()` calls, and local telemetry (`metrics.jsonl`, `training_history.csv`, `training_curve.png`). 122/122 tests passing across all 9 repository test suites.
- **Phase 6.4 Comparison Baseline**:
  - Overall Accuracy: 34.62%
  - Macro-F1: 0.1326
  - Snow Recall: 90.00% (9 / 10 true snow patches detected)
  - Snow Precision: 10.59% (85 predicted as snow, 9 true snow, 74 cloud mispredictions)
  - Cloud Precision: 70.3%
  - Model Collapse: Solved (eliminated Direction A collapse to Urban by removing UDM2 from neural input)
  - Evaluation Target: Single-shot evaluation on locked 156-sample test set (`gui_tasks_v2.csv`) with optimal threshold $\tau^* = 0.34$.
- **Phase 5 Dataset Splitting**: Built `SpatialBufferEngine` with SciPy cKDTree and Haversine geodesics. Partitioned 562 ground-truth records (197 `supervised_train`, 157 `supervised_val`, 156 `locked_test`, 52 `excluded_ambiguous`) and 13,834 SuperDove patches (1,104 `ssl_train_pool`, 2,664 `unlabelled_val_pool`, 8,495 `buffer_quarantined`, 1,571 `rejected_pool`). Guaranteed minimum separation: 302.74 km (supervised train to locked test), 296.39 km (supervised train to val), 2,013.09 m (SSL train to locked test), and 2,006.47 m (SSL train to val). Enforced permanent quarantine of Manali March (0 patches in training). Emitted `dataset_splits_v2.json`, `spatial_leakage_audit_v2.json`, `spatial_leakage_audit_v2.md`, synchronized manifests. 78/78 tests passing across all suites.
- **Phase 6 Swin Transformer Architecture**: Implemented modular `MultispectralInputAdapter` mapping $C \in \{3, 4, 8\} \to 3$ with exact Step 0 identity ($x_{\text{adapted}} \equiv x[:, :3]$), replicate-padded `SobelEdgeDetector` eliminating boundary artifacts ($< 0.0001$ edge energy), and post-head `MorphologicalRidgeOverride`. Built unified `MultispectralSwinTerrainClassifier` with staged freezing (stages 0 & 1 frozen, stages 2 & 3 trainable, 94.6% trainable params, 620 MB FP16 peak VRAM), gradient checkpointing, DEM mid-fusion bypass degradation (`dem=None`), temporal bypass degradation (`month=None`), and strict raw logits contract outputting unnormalized logits `Tensor[B, 6]` (zero embedded softmax). Provided backward-compatible facade in `terrain_classifier.py`. 106/106 tests passing across all 8 project test suites.
- **Phase 6.4 Comparison Baseline**:
  - Overall Accuracy: 34.62%
  - Macro-F1: 0.1326
  - Snow Recall: 90.00% (9 / 10 true snow patches detected)
  - Snow Precision: 10.59% (85 predicted as snow, 9 true snow, 74 cloud mispredictions)
  - Cloud Precision: 70.3%
  - Model Collapse: Solved (eliminated Direction A collapse to Urban by removing UDM2 from neural input)
  - Evaluation Target: Single-shot evaluation on locked 156-sample test set (`gui_tasks_v2.csv`) with optimal threshold $\tau^* = 0.34$.
- **Phase 6.4 Comparison Baseline**:
  - Overall Accuracy: 34.62%
  - Macro-F1: 0.1326
  - Snow Recall: 90.00% (9 / 10 true snow patches detected)
  - Snow Precision: 10.59% (85 predicted as snow, 9 true snow, 74 cloud mispredictions)
  - Cloud Precision: 70.3%
  - Model Collapse: Solved (eliminated Direction A collapse to Urban by removing UDM2 from neural input)
  - Evaluation Target: Single-shot evaluation on locked 156-sample test set (`gui_tasks_v2.csv`) with optimal threshold $\tau^* = 0.34$.

## Decisions

- **DEC-001**: Preserve Phase 6.4 checkpoints (`scratch/phase6_4/checkpoints_b/best_model.pt`) and legacy `.gsd/` historical logs as immutable baseline references.
- **DEC-002**: Maintain `human_review_v2_frozen.csv` under cryptographic hash protection (`F63E0BCB028D291B690A5D2B5CB8001312ECC4233C0F9298FBAFF899BCCA65BF`).
- **DEC-003**: Require $\ge 2\text{ km}$ spatial buffering to prevent spatial autocorrelation leakage between training and evaluation sets.
- **DEC-004**: UDM2 is strictly restricted to atmospheric quality filtering and manifest curation; never fed directly as neural input.
- **DEC-005**: Offline GPS tracking will use browser IndexedDB and Web Workers with documented battery/background execution constraints.
- **DEC-006**: Agentic assistant operates strictly on verified API tool schemas with strict prohibition against overriding official mountain travel warnings.
- **DEC-007**: Duplicate raster content (`manali_apr26_composite.tif`) is quarantined via `exclude_from_splits: true` and pointed to `manali_mar26_composite.tif` to prevent data leakage in Phase 5.
- **DEC-008**: Portable path resolution via `ALPINE_DATA_DIR` automatically strips redundant `satellite_data/` prefixes to prevent path duplication across environments.
- **DEC-009**: Sensor-verified spectral routing in `get_band_indices()` strictly enforces band semantics (Dove Classic: `B3/B2/B1`, SuperDove: `B6/B4/B2`, and explicit `ValueError` when requesting multispectral on 4-band rasters).
- **DEC-010**: `WorkerHandleCache` bounds open Rasterio dataset readers to 4 per worker process with deterministic LRU eviction and cleanup, ensuring Windows `spawn` multiprocessing safety.
- **DEC-011**: UDM2 quality masks are isolated as auxiliary `ByteTensor(8, 224, 224)` and custom collated via `geospatial_collate_fn` to prevent pipeline failures on mixed/missing masks.
- **DEC-012**: UDM2 band mapping locked to PlanetScope 8-band specification (B1 Clear, B2 Snow, B3 Shadow, B4 Light Haze, B5 Heavy Haze, B6 Cloud, B7 Confidence, B8 Unusable Data).
- **DEC-013**: Atmospheric quality is decoupled from terrain ground truth: UDM2 snow is never treated as verified ground truth, zero UDM2 cloud does not prove cloud-free, and UDM2 is never input to neural backbones.
- **DEC-014**: Scenes lacking UDM2 output explicit `quality_status = "UNKNOWN_NO_UDM2"` (`has_udm2 = False`) with configurable fallback criteria.
- **DEC-015**: Multi-pool patch triage preserves `CLOUD_TRAINING_POOL` (`cloud_fraction >= 0.20`) to train cloud detection and suppress false snow predictions.
- **DEC-016**: Non-destructive versioning creates `patch_manifest_v2.json`/`.csv` and `quality_report_v2.json`, preserving `patch_manifest_v1.csv` and frozen human reviews.
- **DEC-017**: Canonical 6-class taxonomy (`forest`, `snow_ice`, `water`, `urban`, `barren`, `cloud`) enforced. Skipped/nodata mapped to `EXCLUDED_NODATA_OR_SKIPPED`, and mixed annotations (10 samples) quarantined under `AMBIGUOUS_MIXED`.
- **DEC-018**: 3-source harmonization unifies 229 legacy candidate reviews + 100 Phase 7 frozen reviews + 233 historical GUI review records into `GroundTruthRecord` with full provenance.
- **DEC-019**: Coordinate normalization resolves informal scene names against Phase 1 canonical registry and attaches native UTM bounding boxes and CRS.
- **DEC-020**: Evaluation reservations strictly lock 156 test samples (`LOCKED_TEST`) and 55 historical validation records (`HISTORICAL_VALIDATION`). Phase 7 Manali March annotations quarantined under `PENDING_SPATIAL_LEAKAGE_AUDIT` (never automatically marked training-eligible).
- **DEC-021**: Non-destructive gold-standard storage in `alpine_explorer/data/ground_truth/` preserving all source review CSVs under SHA256 cryptographic protection.
- **DEC-022**: Native UTM Euclidean metric enforces >= 2.0 km distance between training and evaluation centroids, with strict exclusion (`BUFFER_QUARANTINE_EXCLUDED`) for violating patches.
- **DEC-023**: Global multi-temporal footprint buffering enforces 2.0 km buffer across all acquisition dates and scenes over the same valley to prevent static terrain memorization.
- **DEC-024**: All 102 valid Manali March human reviews are permanently allocated to validation/evaluation pools (`HISTORICAL_VALIDATION_EXTENDED`), protecting Phase 6.4 baseline comparability.
- **DEC-025**: Entire `manali_mar26_composite.tif` scene locked at whole-scene level as evaluation-only asset with zero training patches.
- **DEC-026**: Multi-temporal composites partitioned into 4 seasonal regimes (Winter, Spring Transition, Monsoon/Summer, Autumn Clear), with SuperDove strips stratified at the whole-strip level.
- **DEC-027**: Two-tiered split schema (`dataset_splits_v2.json`) defining explicit indices for supervised ground truth and unsupervised strip quality pools, backed by `spatial_leakage_audit_v2.json`.
- **DEC-028 (Phase 6 D-01..D-04)**: Dedicated 1x1 Conv input adapter mapping C in {3, 4, 8} to 3 with identity RGB and zero-initialized auxiliary weights, gated residual alpha=-3.0, ensuring mathematical identity at step 0 without gradient shock.
- **DEC-029 (Phase 6 D-05..D-08)**: Morphological ridge override using replicate-padded Sobel edge filter (mean edge >= 0.15, brightness >= 0.35) with additive snow boost/cloud penalty; DEM mid-fusion with zero-bypass degradation; seasonal context dual injection.
- **DEC-030 (Phase 6 D-09..D-12)**: Staged freezing (frozen_stages=2) leaving stages 2, 3, LayerNorm, and head trainable (94.6% params), fitting < 1.0 GB VRAM; gradient checkpointing toggle; 3-tier loading with deterministic mock fallback.
- **DEC-031 (Phase 6 D-13..D-16)**: Strict raw logit contract in forward() with ZERO embedded softmax; explicit .predict_proba() and .predict() methods; comprehensive telemetry dictionary; programmatic binding to CanonicalClass enum.
- **DEC-032 (Phase 7 D-01..D-13)**: Decoupled multi-checkpoint storage (best_macro_f1.pt, best_snow_f1.pt, latest_checkpoint.pt); LabelSufficiencyGate enforcing pre-flight validation against incomplete splits; unweighted uniform focal loss baseline (alpha_c=1.0, gamma=2.0) with zero leakage; measured CUDA warmup with forward/backward/step sizing; no routine empty_cache() calls; RGB-only controlled baseline; ridge override disabled by default; strict preservation of 156 locked test and 157 validation samples.
- **DEC-033 (Phase 8 D-01..D-12)**: Validation-only threshold tuning (tau in [0.10, 0.90]) with explicit infeasibility flag; zero test-set snooping; post-hoc temperature scaling (scipy bounded scalar minimization on NLL); 15-bin ECE/MCE and multi-class Brier score; strict exact parity re-verification of historical Phase 6.4 baseline (34.62% acc, 0.1326 macro-F1, 10.59% snow prec, strict=False checkpoint loading); prohibition of evaluating phantom/nonexistent Phase 7 models; comparative reporting strictly conditional on real checkpoints on disk; two-stage CLI workflow; two-tier test data provenance disclosure; full preservation of all historical assets.
- **DEC-034 (Phase 9 D-01..D-16)**: Sliding-window inference with 50% overlap (stride 112 px) and 2D Hann cosine window blending; symmetric reflective margin padding (112 px) with unpadded native restoration; block-window GPU streaming (batch 16, peak VRAM < 1000 MB) with host float32 accumulator; calibrated probability blending (T*=2.3315); Priority Snow Threshold Rule (tau*=0.34); normalized Shannon entropy uncertainty raster; Cloud-Optimized GeoTIFF export with embedded GDAL color table matching TERRAIN_COLORS; exact native UTM CRS and Affine transform preservation (< 1e-6 px drift); scene-scoped directory layout with classification_manifest.json; static Web Mercator XYZ Slippy tiles (zooms 11-14) with transparent NoData (RGBA) for MapLibre basemap blending; vector GeoJSON polygon extraction with area filtering (> 100 m^2) and Shapely simplification.
- **DEC-035 (Phase 10 D-01..D-16)**: Decoupled 4-criteria AHP hierarchy; Pydantic v2 domain models; hierarchical fallback cascades with provenance flags; transparent diagnostic breakdowns; 3 pre-calibrated traveler archetypes (Tourist, Trekker, Emergency); exact dominant eigenvector solver with Saaty Consistency Ratio ($CR < 0.10$, $RI_4 = 0.90$); Saaty perturbation auto-repair; analytical sensitivity gradients; bounded multiplicative uncertainty & cloud attenuation ($S_{\text{att}} = S_{\text{raw}} \cdot (1 - 0.40 U) \cdot (1 - 0.50 C)$); Two-Tier threshold gating ($C > 0.50$ or $U > 0.70 \to 0.0$ `DATA_INSUFFICIENT`); 95th-percentile peak risk alert; non-overridable acute hazard safety clamps ($S \le 20.0$, `HAZARDOUS`); 10-year monthly regional climate baselines in JSON; $Z$-score anomaly detection; and seasonal norm penalization.
- **DEC-036 (Phase 11 D-01..D-16)**: Modular FastAPI backend under `/api/v1` with RFC 7807 problem details error envelopes; immutable Slippy tile caching (`Cache-Control: public, max-age=86400, immutable`) with 1x1 transparent PNG fallback; vector GeoJSON snow contours; Pydantic v2 suitability evaluation with hierarchical fallback cascade and provenance badges; Next.js 14+ App Router frontend with TypeScript and Dark Alpine Glassmorphism theme (`#0a0e27`, frosted cards, Orbitron + Inter); dynamic client-side `MapViewer.tsx` (`ssr: false`) with CartoDB dark basemap, live opacity slider (0–100%), and explicit `map.remove()` WebGL teardown; custom React SVG `AltimeterGauge.tsx` with spring needle physics; Recharts criteria radar chart with $\partial S / \partial w_i$ sensitivity gradient bars; Recharts composed climatology chart with $\mu \pm 1\sigma$ temperature band and anomaly badges; diagnostic waterfall deduction ledger; Zustand reactive store + React Query caching layer; and live connectivity pill.

## Blockers & Scientific Risks

- **RISK-01**: Sensor radiometric differences between PlanetScope Classic and SuperDove (addressed in Phase 1 & 2).
- **RISK-02**: High-altitude cloud vs snow misclassification in UDM2 itself (addressed in Phase 3 & 4).
- **RISK-03**: Spatial autocorrelation in remote sensing imagery (addressed in Phase 5 via >= 2.0 km buffer and whole-strip stratification).
- **RISK-04**: 4GB VRAM ceiling on RTX 3050 Laptop GPU (addressed in Phase 6 staged freezing and Phase 7 measured warmup sizing).

## Next Step

Phase 12 is complete and verified (`12-VERIFICATION.md`). Proceed to Phase 13 via:
`/gsd-discuss-phase 13`
