# Phase 5: Geographic and Temporal Leakage-Aware Dataset Splitting - Context

**Gathered:** 2026-11-20  
**Status:** Ready for planning

<domain>
## Phase Boundary

Phase 5 establishes a scientifically defensible, leak-free dataset partitioning system across all satellite assets in Alpine Explorer 2.0. Ingesting both the 562 human-reviewed ground-truth annotations (`gold_standard_labels.json`) and the 13,834 quality-audited PlanetScope SuperDove strip patches (`patch_manifest_v2.json`), it enforces strict $\ge 2.0\text{ km}$ spatial buffer zones between training and evaluation centroids, implements season-stratified multi-temporal holdout partitions, permanently quarantines prior validation scenes (Manali March), and outputs an immutable split manifest (`dataset_splits_v2.json`) backed by mathematical spatial leakage verification (`spatial_leakage_audit_v2.json`).

</domain>

<decisions>
## Implementation Decisions

### 1. Spatial Buffer & Exclusion Margin Enforcement
- **D-01 (Native UTM Coordinate Euclidean Metric):** Spatial distance calculations between patch centroids are computed in native projected UTM meters (`EPSG:32643`, `EPSG:32644`, `EPSG:32645`) for intra-region comparisons, with geodesic Haversine distance applied for cross-region pairs. Centroid distance must be strictly $\ge 2,000\text{ m}$ ($2.0\text{ km}$) between any training candidate and any evaluation patch (locked test or validation).
  — **Reversibility:** costly — Dictates distance matrix computation and coordinate schemas consumed by verification suites.
- **D-02 (Strict Buffer Quarantine):** Any candidate patch whose centroid is $< 2.0\text{ km}$ from any locked test (`LOCKED_TEST`) or validation (`HISTORICAL_VALIDATION` / `HISTORICAL_VALIDATION_EXTENDED`) patch is completely purged from training splits and quarantined under `BUFFER_QUARANTINE_EXCLUDED`. No soft weighting or discount loss is permitted; spatial isolation is absolute.
  — **Reversibility:** one-way — Core scientific guarantee preventing spatial autocorrelation leakage (Tobler's First Law).
- **D-03 (Global Multi-Temporal Footprint Buffering):** The $2.0\text{ km}$ buffer is enforced globally across all acquisition dates and scenes covering the same geographic valley. If a candidate patch in scene $S_2$ (e.g. Manali Jan) is $< 2.0\text{ km}$ from an evaluation patch in scene $S_1$ (e.g. Manali Aug locked test), the candidate is quarantined, completely preventing geographic terrain and texture memorization across multi-temporal datasets.
  — **Reversibility:** one-way — Prevents temporal cross-leakage of static mountain landmarks.

### 2. Prior-Validation Quarantine Resolution (Manali March)
- **D-04 (Permanent Validation Reservation - HISTORICAL_VALIDATION_EXTENDED):** All 102 valid Manali March human review annotations (74 from Phase 7 and 28 from legacy snow candidates, previously tagged `PENDING_SPATIAL_LEAKAGE_AUDIT`) are permanently allocated to validation/evaluation pools (`HISTORICAL_VALIDATION_EXTENDED`). They are strictly prohibited from entering training sets, preserving historical baseline comparability with Phase 6.4 and eliminating validation-to-train leakage.
  — **Reversibility:** one-way — Protects benchmark validity against historical baseline models.
- **D-05 (Complete Scene-Level Validation Lock):** The entire `manali_mar26_composite.tif` scene (which served as the 2,472-patch validation composite in Phase 6.4) is locked at the scene level as an evaluation-only asset. Zero patches (labelled or unlabelled) from Manali March enter training, and `manali_apr26_composite.tif` remains quarantined as `exclude_from_splits: true` (duplicate raster).
  — **Reversibility:** one-way — Ensures clean separation between training rasters and the primary validation composite.

### 3. Temporal Stratification & Seasonal Holdout Partitions
- **D-06 (Season-Stratified Scene Partitions):** Partition multi-temporal composite scenes into distinct seasonal blocks:
  - *Deep Winter Snowpack (Jan - Feb):* High snow cover area, low solar elevation. Munsyari Jan serves as primary winter training; Manali Jan/Feb partitioned.
  - *Spring Snowmelt Transition (Mar - May):* Mixed snow/rock thaw boundaries. Manali Mar locked to validation; Munsyari May held out as spring evaluation benchmark.
  - *Summer / Monsoon (Jun - Aug):* Heavy cloud cover, cloud fringes, minimal snow. Manali Aug reserved as the primary locked test benchmark (156 samples in `gui_tasks_v2.csv`).
  - *Autumn Clear (Sep - Dec):* Dry atmosphere, early snowfall dusting. Partitioned between train and validation.
  Evaluation splits explicitly test temporal generalization on unseen seasonal acquisition dates.
  — **Reversibility:** costly — Affects class balance and seasonal distribution in training.
- **D-07 (Whole-Strip Level Stratification for SuperDove):** Continuous PlanetScope SuperDove strips are partitioned strictly at the whole-strip level. Individual continuous acquisition strips are never split across train and evaluation, guaranteeing zero flight-line boundary leakage along orbital paths. 6 strips allocated to training/representation learning; 3 strips held out for validation/evaluation across regions.
  — **Reversibility:** costly — Determines unsupervised/semi-supervised strip pools for Phase 6–7.

### 4. Dual-Catalog Split Architecture & Leakage Verification
- **D-08 (Two-Tiered Split Schema in dataset_splits_v2.json):** The output split manifest defines explicit, non-overlapping index partitions:
  - *Tier 1: Supervised Ground-Truth Splits:* `supervised_train`, `supervised_val`, `locked_test` (156 records), `buffer_quarantined`.
  - *Tier 2: Quality-Manifest Strip Splits:* `ssl_train_pool` (clear/snow/cloud patches from training strips), `unlabelled_val_pool` (patches from holdout strips), `rejected_pool` (NoData margins and heavy shadow).
  Both `patch_manifest_v2` and `gold_standard_labels` have their `split` fields updated to match these canonical designations.
  — **Reversibility:** costly — Schema consumed by Swin-T dataset loaders in Phase 6 and training loops in Phase 7.
- **D-09 (Full Statistical & Spatial Leakage Audit):** The pipeline outputs `alpine_explorer/data/splits/spatial_leakage_audit_v2.json` and a comprehensive Markdown summary documenting:
  - Pairwise minimum Euclidean/geodesic distance matrix between `supervised_train` and evaluation centroids ($\min(d) \ge 2.0\text{ km}$).
  - Exact count and patch IDs of all `BUFFER_QUARANTINE_EXCLUDED` patches.
  - Verification of 0.0% patch ID or coordinate overlap between any splits.
  - Geographic bounding boxes (left, bottom, right, top) for all split partitions.
  - SHA256 cryptographic hashes of split files and manifests.
  — **Reversibility:** reversible — Audit and verification reporting.

### the agent's Discretion
- Downstream planner and researcher have discretion over:
  - Matrix acceleration method for pairwise distance computation (vectorized NumPy broadcasting vs SciPy cKDTree / spatial distance matrices).
  - Exact selection of which 6 SuperDove strips are assigned to training vs the 3 held out for validation (balancing geographical diversity across Manali, Munsyari, Darjeeling, and Ooty).
  - Formatting of CLI flags for `alpine_explorer/core/dataset_splitter.py`.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Ground-Truth & Atmospheric Quality Deliverables (Phases 1–4)
- `alpine_explorer/data/ground_truth/gold_standard_labels.json` — 562 verified ground-truth records with UTM bounds, CRS, and reservation tags.
- `alpine_explorer/data/ground_truth/gold_standard_labels.csv` — Tabular representation of the gold-standard ground truth.
- `alpine_explorer/data/ground_truth/ground_truth_audit.json` — Ground-truth audit breakdown (156 locked test, 55 validation, 102 Manali Mar, 197 Munsyari Jan).
- `alpine_explorer/data/manifests/patch_manifest_v2.json` — 13,834 patch quality records across SuperDove strips.
- `alpine_explorer/data/manifests/quality_report_v2.json` — Statistical atmospheric quality audit over all 9 SuperDove strips.
- `alpine_explorer/data/registry/scenes.json` — 17 verified composite scenes with sensor models, dimensions, CRS, bounds, and duplicate flags.
- `alpine_explorer/data/registry/strips.json` — 9 verified SuperDove strips with acquisition dates and spatial extents.

### Historical Models & Baseline Artifacts
- `alpine_explorer/scratch/phase6_4/reports/final_scientific_audit_report.md` — Phase 6.4 baseline evaluation report establishing optimal threshold $\tau^* = 0.34$ on `manali_mar26_composite.tif` and locked test set performance.
- `alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt` — Phase 6.4 baseline model checkpoint (113,121,306 bytes).
- `alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv` — Origin of the 156 locked test samples and 55 validation samples.

### Project Standards & Requirements
- `.planning/PROJECT.md` — Core value, hardware constraints (RTX 3050 Laptop 4GB VRAM), and brownfield preservation rules.
- `.planning/REQUIREMENTS.md` — Requirements SPLIT-01, SPLIT-02, and SPLIT-03.
- `.planning/ROADMAP.md` — Phase 5 scope, deliverables, and success criteria.

</canonical_refs>
