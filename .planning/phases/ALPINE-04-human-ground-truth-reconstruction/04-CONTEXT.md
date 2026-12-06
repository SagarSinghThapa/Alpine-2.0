# Phase 4: Human Ground-Truth Reconstruction - Context

**Gathered:** 2026-11-20  
**Status:** Ready for planning

<domain>
## Phase Boundary

Phase 4 harmonizes, normalizes, verifies, and cryptographically freezes a unified gold-standard ground-truth dataset across all legacy and brownfield human review campaigns in Alpine Explorer 2.0. Ingesting 229 legacy candidate reviews (`snow_candidates_human_review.csv`), 100 frozen Phase 7 reviews (`human_review_v2_frozen.csv`), and 233 historical test/validation review records (`gui_tasks_v2.csv`), it produces an immutable, georeferenced ground-truth catalog (`gold_standard_labels.json` and `.csv`) mapped to the canonical 6-class taxonomy. This phase resolves informal scene names against the Phase 1 canonical registry, binds native UTM coordinates, enforces strict evaluation reservations (156 locked test samples, 55 historical validation records, and quarantine of the 100 Phase 7 Manali March annotations), and preserves all historical source datasets completely untouched.

</domain>

<decisions>
## Implementation Decisions

### 1. Canonical 6-Class Taxonomy & Ambiguity Mapping
- **D-01 (Standardized 6-Class Taxonomy):** All annotations map strictly into the project's canonical 6-class remote sensing taxonomy:
  - `forest`: Dense conifer, broadleaf, or mixed alpine woodland.
  - `snow_ice`: Permanent snowpack, glacial ice, or seasonal snow accumulation.
  - `water`: Alpine glacial lakes, rivers, or streams.
  - `urban`: Settlements, roads, mountain infrastructure, or built structures.
  - `barren`: Exposed bedrock, scree, talus, or sparsely vegetated soil.
  - `cloud`: Opaque meteorological clouds, cirrus, or mountain cloud fringes.
- **Ambiguity & NoData Quarantine:**
  - Annotations labeled `skip` or `nodata` are mapped to `EXCLUDED_NODATA_OR_SKIPPED`.
  - Annotations labeled `mixed` (10 samples in Phase 7) are tagged `AMBIGUOUS_MIXED`.
  - Both excluded and mixed samples are strictly quarantined from single-label loss calculations and scientific test metrics, while being retained with full provenance for multi-label auditing.
  — **Reversibility:** one-way — Foundation for ground truth across training, validation, and locked test evaluation.

### 2. Comprehensive 3-Source Harmonization & Provenance Schema
- **D-02 (Unified Ground Truth Model & Provenance):** Ingests all 562 candidate annotations across the three brownfield review campaigns:
  1. 229 legacy snow candidate reviews (`alpine_explorer/scratch/snow_candidates_human_review.csv`)
  2. 100 Phase 7 frozen reviews (`alpine_explorer/scratch/phase7/human_review_v2_frozen.csv`)
  3. 233 historical GUI tasks (`alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv`)
- Each record is formalized into a Pydantic v2 model (`GroundTruthRecord`) tracking complete provenance:
  - `patch_id`: Canonical unique identifier (`{canonical_scene_id}_{x}_{y}`).
  - `source_file`: Original review CSV file path.
  - `original_scene`: Unnormalized scene identifier from source review.
  - `canonical_scene_id`: Resolved canonical scene ID from Phase 1 registry.
  - `original_label`: Exact string from source annotation.
  - `canonical_label`: Standardized 6-class label or exclusion tag.
  - `original_split`: Split designation from source file (`TEST`, `VALIDATION`, or `UNASSIGNED`).
  - `split_reservation`: Evaluation reservation status (see D-04).
  - Spatial coordinates: `x`, `y`, `width`, `height`, `crs`, `bounds`, `transform`.
  — **Reversibility:** costly — Dictates ground-truth schema consumed by Phase 5 and Phase 7.

### 3. Scene Coordinate Normalization & Geographic Bounding Boxes
- **D-03 (Registry Mapping & UTM Binding):** Informal scene names (e.g. `munsyari_jan26` $\to$ `munsyari_jan26_composite.tif`, `manali_mar26` $\to$ `manali_mar26_composite.tif`) are resolved against the Phase 1 canonical scene registry (`scenes.json`).
  - Patch coordinates are verified to fall strictly within valid image dimensions $(0 \le x \le W-224, 0 \le y \le H-224)$.
  - Extracted affine transforms and native UTM bounding boxes `(left, bottom, right, top)` in native CRS (`EPSG:32643` for Manali/Munsyari, `EPSG:32644` for Darjeeling/Ooty) are attached to each record.
  - Enables Phase 5 to compute pairwise Euclidean and geodesic distance matrices for spatial buffer enforcement.
  — **Reversibility:** reversible — Geometric coordinate binding.

### 4. Strict Evaluation Reservation & Leakage Safeguards
- **D-04 (Evaluation Reservation & Spatial Leakage Safeguards):**
  - **156 Locked Test Samples:** The 156 valid test annotations from `gui_tasks_v2.csv` (`split == 'TEST'` with `human_label != 'skip'`) are tagged `LOCKED_TEST`. They are strictly quarantined and prohibited from entering training or validation sets.
  - **55 Historical Validation Records:** The 55 validation annotations from `gui_tasks_v2.csv` (`split == 'VALIDATION'`) are tagged `HISTORICAL_VALIDATION`.
  - **Quarantine of Phase 7 Manali March Reviews:** The 100 Phase 7 reviews from `manali_mar26_composite.tif` must **NOT** be automatically marked training-eligible. Because Manali March was historically utilized for validation and model auditing in Phase 6.4, these annotations are tagged `PENDING_SPATIAL_LEAKAGE_AUDIT` / `RESERVED_EVALUATION`.
  - **Geographic Independence Principle:** Zero exact coordinate overlap between datasets does **not** prove geographic independence due to spatial autocorrelation. Phase 5 must execute rigorous spatial buffer ($\ge 2\text{ km}$) and temporal holdout checks before allocating any reviewed sample to training.
  — **Reversibility:** one-way — Prevents test set contamination and optimistic performance inflation.

### 5. Non-Destructive Storage Layout & Cryptographic Locking
- **D-05 (Versioned Gold-Standard Storage & Hash Locking):**
  - All source CSVs remain read-only and immutable:
    - `alpine_explorer/scratch/snow_candidates_human_review.csv`
    - `alpine_explorer/scratch/phase7/human_review_v2_frozen.csv` (SHA256: `F63E0BCB028D291B690A5D2B5CB8001312ECC4233C0F9298FBAFF899BCCA65BF`)
    - `alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv`
  - Unified outputs are emitted into `alpine_explorer/data/ground_truth/`:
    - `gold_standard_labels.json` — Full structured Pydantic records with provenance.
    - `gold_standard_labels.csv` — Flattened tabular representation.
    - `ground_truth_audit.json` — Statistical breakdown across classes, sources, and reservations.
  - CI test suite continuously verifies cryptographic SHA256 digests.
  — **Reversibility:** one-way — Data integrity and reproducible science guarantee.

### the agent's Discretion
- Downstream researcher and planner agents have discretion over:
  - Helper utility signatures for resolving legacy informal scene prefixes.
  - Exact JSON structure for `ground_truth_audit.json`.
  - Standalone CLI arguments for verifying ground-truth hashes and spatial extents.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Historical Ground-Truth & Review Files
- `alpine_explorer/scratch/snow_candidates_human_review.csv` — 229 legacy candidate reviews (213 snow_ice, 12 barren, 4 skip).
- `alpine_explorer/scratch/phase7/human_review_v2_frozen.csv` — 100 frozen Phase 7 reviews (SHA256: `F63E0BCB028D...`).
- `alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv` — 233 historical GUI tasks (156 locked test samples, 55 validation samples).
- `alpine_explorer/scratch/train_tasks_v2.csv` — Historical pseudo-labeled candidate task catalog.

### Registry & Atmospheric Quality Deliverables (Phases 1–3)
- `alpine_explorer/core/dataset_registry.py` — Canonical Pydantic schemas, path resolution, and header inspection utilities.
- `alpine_explorer/data/registry/scenes.json` — 17 verified composite scenes with sensor models, dimensions, CRS, bounds, and duplicate flags.
- `alpine_explorer/data/registry/strips.json` — 9 verified SuperDove strips with matching 8-band UDM2 usability masks.
- `alpine_explorer/core/udm2_processor.py` — Atmospheric quality processor and policy definitions.
- `alpine_explorer/data/manifests/patch_manifest_v2.json` — 13,834 patch quality records across SuperDove strips.

### Historical Models & Baseline Artifacts
- `alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt` — Phase 6.4 baseline model checkpoint (113,121,306 bytes).
- `alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py` — Baseline evaluation contract.

### Project Standards & Requirements
- `.planning/PROJECT.md` — Core value, hardware constraints (RTX 3050 Laptop 4GB VRAM), and brownfield preservation rules.
- `.planning/REQUIREMENTS.md` — Requirements GT-01, GT-02, and GT-03.
- `.planning/ROADMAP.md` — Major project roadmap and Phase 4 scope definition.

</canonical_refs>
