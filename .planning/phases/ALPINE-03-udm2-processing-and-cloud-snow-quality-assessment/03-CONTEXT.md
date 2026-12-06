# Phase 3: UDM2 Processing and Cloud/Snow Quality Assessment - Context

**Gathered:** 2026-11-20  
**Status:** Ready for planning

<domain>
## Phase Boundary

Phase 3 designs and implements a scientifically defensible atmospheric quality processing engine for Alpine Explorer 2.0. Ingesting the canonical scene and strip registries from Phase 1 and operating in alignment with the Phase 2 geospatial data loader, this phase extracts pixel-level quality flags from PlanetScope 8-band Usable Data Mask 2.0 (UDM2) rasters. It computes per-patch atmospheric metrics (valid, cloud, snow, shadow, haze, and NoData fractions), categorizes patches into functional data pools (clean terrain, snow candidates, cloudy training pool, mixed snow/cloud, and rejected artifacts), handles UDM2-lacking scenes via an explicit unknown-quality state, and outputs versioned quality reports and a new patch manifest (`patch_manifest_v2.json` / `patch_manifest_v2.csv`) while leaving legacy manifests and frozen human review records strictly untouched.

</domain>

<decisions>
## Implementation Decisions

### 1. UDM2 Band Semantics & Quality Mask Interpretation
- **D-01 (Verified PlanetScope UDM2 Band Mapping):** UDM2 rasters are 8-band byte images adhering strictly to PlanetScope SuperDove specifications:
  - Band 1: `clear` ($1 = \text{clear}, 0 = \text{not clear}$)
  - Band 2: `snow` ($1 = \text{snow/ice}, 0 = \text{no snow}$)
  - Band 3: `shadow` ($1 = \text{cloud shadow}, 0 = \text{no shadow}$)
  - Band 4: `light_haze` ($1 = \text{light haze}, 0 = \text{no light haze}$)
  - Band 5: `heavy_haze` ($1 = \text{heavy haze}, 0 = \text{no heavy haze}$)
  - Band 6: `cloud` ($1 = \text{cloud}, 0 = \text{no cloud}$)
  - Band 7: `confidence` ($0\text{--}100$ integer classification confidence score)
  - Band 8: `unusable_data` (UDM1 legacy bitmask / unusable data flag)
  - Values are interpreted as non-zero boolean flags. UDM1 legacy bitmask is preserved for auditing but secondary to UDM2 multispectral quality bands.
  — **Reversibility:** costly — Foundation for atmospheric QA parsing across all downstream pipelines.

### 2. Scientific Decoupling of QA Masks from Ground Truth
- **D-02 (Separation of Quality from Terrain Truth):** UDM2 represents observational conditions and atmospheric interference, NOT verified terrain ground truth.
  - UDM2 Band 2 (`snow`) is an algorithmic indicator of high visible/NIR surface reflectance; it must NEVER be treated as unverified terrain ground truth without validation suite consensus or human review.
  - UDM2 Band 6 (`cloud = 0`) does NOT prove that an observation is cloud-free (e.g. thin cirrus or sub-pixel cloud fringes).
  - Raw UDM2 bands must never be fed directly into terrain classification neural network input layers (empirically proven in Phase 6.4 to cause catastrophic collapse when masks are unavailable).
  — **Reversibility:** one-way — Core scientific safeguard preventing circular evaluation and model collapse.

### 3. Explicit Missing Quality State for UDM2-Absent Scenes
- **D-03 (Explicit UNKNOWN / Missing UDM2 Handling):** 12 of the 17 legacy composite scenes lack UDM2 rasters.
  - The processor explicitly outputs `quality_status = "UNKNOWN_NO_UDM2"`, sets `has_udm2 = False`, and assigns `NaN` or `None` to atmospheric fractions (`cloud_fraction`, `snow_fraction`, `shadow_fraction`, `haze_fraction`).
  - Missing masks are never assumed to be "clear" or "all-valid".
  - Configurable fallback criteria (e.g. GDAL dataset validity mask, valid pixel ratio $\ge 0.95$) govern ingestion of non-UDM2 scenes without silent failure.
  — **Reversibility:** costly — Affects downstream split partitioning and training manifest generation.

### 4. Comprehensive Patch Atmospheric Metrics & Fractions
- **D-04 (Per-Patch Quality Metric Specification):** For every $224 \times 224$ patch window, the quality processor computes:
  - `valid_fraction`: $\text{mean}(\text{image\_valid} \land (\text{clear} \lor \text{snow}) \land \neg(\text{cloud} \lor \text{shadow} \lor \text{haze} \lor \text{black\_rgb}))$.
  - `cloud_fraction`: $\text{mean}(\text{cloud} \land \text{image\_valid})$.
  - `snow_fraction`: $\text{mean}(\text{snow} \land \text{image\_valid})$.
  - `shadow_fraction`: $\text{mean}(\text{shadow} \land \text{image\_valid})$.
  - `haze_fraction`: $\text{mean}((\text{light\_haze} \lor \text{heavy\_haze}) \land \text{image\_valid})$.
  - `nodata_fraction`: $\text{mean}(\neg\text{image\_valid} \lor \text{black\_rgb})$.
  - `mean_confidence`: average score of Band 7 over valid image pixels.
  — **Reversibility:** reversible — Standard metric calculation contract.

### 5. Multi-Pool Triage & Preservation of Cloudy Patches
- **D-05 (Multi-Pool Classification & Cloud Pool Preservation):** Rather than binary accept/reject, patches are partitioned into distinct operational pools:
  - `ACCEPTED_CLEAR`: High valid fraction ($\ge 0.95$), minimal atmospheric degradation (`cloud <= 0.05`, `haze <= 0.10`, `shadow <= 0.05`).
  - `ACCEPTED_SNOW_CANDIDATE`: High valid fraction ($\ge 0.95$) with substantial snow indication (`snow_fraction >= 0.50`, `cloud <= 0.05`).
  - `CLOUD_TRAINING_POOL`: Patches with significant cloud cover (`cloud_fraction >= 0.20`). Preserved specifically to train the neural network's cloud-detection head and suppress cloud-to-snow false positives.
  - `MIXED_UNCERTAIN_POOL`: Patches with moderate haze, ambiguous cloud, or conflicting spectral signals, prioritized for human review (Phase 4).
  - `REJECTED_NODATA_OR_SHADOW`: Patches dominated by raster borders, NoData fill ($> 0.05$), or heavy cloud shadows.
  — **Reversibility:** costly — Dictates dataset routing across training, validation, and human review pools.

### 6. Mixed Snow / Cloud Ambiguity Handling
- **D-06 (Mixed Snow/Cloud Disambiguation Protocol):** High-altitude mountain terrain exhibits severe co-occurring snow and cloud ambiguity.
  - Compute a `snow_cloud_ratio` and explicitly flag patches where both `snow_fraction > 0.10` and `cloud_fraction > 0.10` as `MIXED_SNOW_CLOUD`.
  - These patches are marked with an ambiguity flag and quarantined from pure single-class loss sets until validated in Phase 4.
  — **Reversibility:** costly — Protects loss function and evaluation from corrupted ground truth.

### 7. Configurable Quality Thresholds via Pydantic Policy Model
- **D-07 (Policy-Driven Quality Criteria):** Thresholds are encapsulated in a Pydantic configuration model (`UDM2QualityPolicy`) rather than hardcoded:
  - `min_valid_fraction`: float (default `0.95`)
  - `max_cloud_fraction`: float (default `0.05`)
  - `max_shadow_fraction`: float (default `0.05`)
  - `max_haze_fraction`: float (default `0.10`)
  - `min_snow_fraction_for_candidate`: float (default `0.50`)
  - `min_cloud_fraction_for_cloud_pool`: float (default `0.20`)
  - Allows generating specialized manifest views (strict clear, snow-heavy, cloud-audit) without re-running raw GeoTIFF IO.
  — **Reversibility:** reversible — Clean configuration interface.

### 8. Provenance Preservation & Non-Destructive Manifest Versioning
- **D-08 (Versioned Artifacts & Non-Destructive Storage):**
  - Legacy `alpine_explorer/scratch/phase7/patch_manifest_v1.csv` is preserved as an immutable reference.
  - Phase 3 will produce `alpine_explorer/data/manifests/patch_manifest_v2.json` and `.csv`, along with a structured quality report `alpine_explorer/data/manifests/quality_report_v2.json`.
  - Frozen human reviews (`human_review_v2_frozen.csv`), Phase 6.4 checkpoints (`best_model.pt`), and raw GeoTIFFs remain completely untouched.
  — **Reversibility:** one-way — Strict data engineering provenance standard.

### 9. Seamless Integration with Phase 2 Geospatial Loader Contract
- **D-09 (Loader Contract Alignment):**
  - The quality processor accepts patch coordinate dictionaries matching the Phase 2 contract (scene ID, patch ID, UTM bounds, transform).
  - Can read UDM2 masks directly using `WorkerHandleCache` or via `GeospatialPatchDataset` item dictionaries.
  - Quality metrics attach to patch metadata dictionaries so downstream DataLoaders can filter on-the-fly or load pre-filtered manifests.
  — **Reversibility:** reversible — Adheres to Phase 2 data model.

### 10. Phase 2 DataLoader Performance Follow-Up
- **D-10 (Non-Blocking Multiprocessing Profiling Note):**
  - Record non-blocking performance observation: single-process DataLoader (`num_workers=0`) delivered 44.1 patches/sec, while multiprocessing (`num_workers=2`) delivered 4.5 patches/sec on Windows `spawn`.
  - Root cause: Inter-process communication (IPC) serialization of PyTorch tensors across Windows `spawn` boundaries and worker initialization cost over a short 256-patch run.
  - Action: Does not block Phase 3 (correctness is 100% verified with 11/11 tests). Future benchmark suite (Phase 7 / Phase 13) will profile steady-state streaming over larger batch runs with worker warm-up and combined parent/child RSS memory tracking.
  — **Reversibility:** reversible — Performance profiling guideline.

### the agent's Discretion
- Downstream researcher and planner agents have discretion over:
  - Exact JSON schema layout for `quality_report_v2.json` (e.g. per-strip breakdown vs global summary tables).
  - Internal vectorized NumPy implementation details for computing simultaneous band masks.
  - CLI arguments and reporting formatting for standalone quality audits.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Dataset Registry & Provenance (Phase 1 Deliverables)
- `alpine_explorer/core/dataset_registry.py` — Canonical Pydantic schemas, path resolution, and header inspection utilities.
- `alpine_explorer/data/registry/scenes.json` — 17 verified composite scenes with sensor models, dimensions, CRS, bounds, and duplicate flags.
- `alpine_explorer/data/registry/strips.json` — 9 verified SuperDove strips with matching 8-band UDM2 usability masks.

### Geospatial Loader (Phase 2 Deliverables)
- `alpine_explorer/core/geospatial_loader.py` — `GeospatialPatchDataset`, `WorkerHandleCache`, `SpectralMode`, and `geospatial_collate_fn`.
- `benchmarks/benchmark_dataloader.py` — Memory profiling harness and throughput benchmark.
- `tests/test_geospatial_loader.py` — Automated verification suite covering spectral routing, windowed reads, and multiprocessing.

### Historical Quality Scripts & Patch Manifests
- `alpine_explorer/core/udm2_processor.py` — Legacy UDM2 reading logic with clear/snow/shadow/haze/cloud boolean masks.
- `alpine_explorer/scratch/phase7/build_patch_manifest.py` — Legacy patch manifest generation script (13,834 patches).
- `alpine_explorer/scratch/phase7/patch_manifest_v1.csv` — Prototype patch manifest (9,645 accepted, 4,189 rejected, 4,590 snow candidates).
- `alpine_explorer/audit_cloud_snow_confusion.py` — Historical audit script detecting cloud-to-snow label disagreements.

### Project Standards & Requirements
- `.planning/PROJECT.md` — Core value, hardware constraints (RTX 3050 Laptop 4GB VRAM), and brownfield rules.
- `.planning/REQUIREMENTS.md` — Requirements UDM-01, UDM-02, and UDM-03.
- `.planning/ROADMAP.md` — Major project roadmap and Phase 3 scope definition.

</canonical_refs>
