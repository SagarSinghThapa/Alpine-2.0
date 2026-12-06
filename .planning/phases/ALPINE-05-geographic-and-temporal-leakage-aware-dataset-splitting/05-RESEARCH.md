# Phase 5: Geographic and Temporal Leakage-Aware Dataset Splitting - Research

**Researched:** 2026-11-20  
**Domain:** Spatial Autocorrelation, Buffer Zone Enforcement, Temporal Stratification, Dual-Catalog Split Architecture  
**Confidence:** HIGH  

---

<user_constraints>
## User Constraints & Architectural Directives (from 05-CONTEXT.md)

### Locked Architectural Decisions
- **D-01 (Native UTM Coordinate Euclidean Metric):** Patch centroid distances are computed in projected meters (`EPSG:32643`, `EPSG:32644`, `EPSG:32645`) for intra-region comparisons, with geodesic Haversine distance applied for cross-region pairs. Centroid distance must be strictly $\ge 2,000\text{ m}$ ($2.0\text{ km}$) between any training candidate and any evaluation patch (locked test or validation).
- **D-02 (Strict Buffer Quarantine):** Any candidate patch whose centroid is $< 2.0\text{ km}$ from any locked test (`LOCKED_TEST`) or validation (`HISTORICAL_VALIDATION` / `HISTORICAL_VALIDATION_EXTENDED`) patch is completely purged from training splits and quarantined under `BUFFER_QUARANTINE_EXCLUDED`. No soft weighting or discount loss is permitted; spatial isolation is absolute.
- **D-03 (Global Multi-Temporal Footprint Buffering):** The $2.0\text{ km}$ buffer is enforced globally across all acquisition dates and scenes covering the same geographic valley. If a candidate patch in scene $S_2$ is $< 2.0\text{ km}$ from an evaluation patch in scene $S_1$, the candidate is quarantined, completely preventing geographic terrain and texture memorization across multi-temporal datasets.
- **D-04 (Permanent Validation Reservation - HISTORICAL_VALIDATION_EXTENDED):** All 102 valid Manali March human review annotations (74 from Phase 7 and 28 from legacy snow candidates, previously tagged `PENDING_SPATIAL_LEAKAGE_AUDIT`) are permanently allocated to validation/evaluation pools (`HISTORICAL_VALIDATION_EXTENDED`). They are strictly prohibited from entering training sets, preserving historical baseline comparability with Phase 6.4 and eliminating validation-to-train leakage.
- **D-05 (Complete Scene-Level Validation Lock):** The entire `manali_mar26_composite.tif` scene (which served as the 2,472-patch validation composite in Phase 6.4) is locked at the scene level as an evaluation-only asset. Zero patches (labelled or unlabelled) from Manali March enter training, and `manali_apr26_composite.tif` remains quarantined as `exclude_from_splits: true` (duplicate raster).
- **D-06 (Season-Stratified Scene Partitions):** Partition multi-temporal composite scenes into 4 seasonal blocks (Winter: Jan/Feb, Spring Transition: Mar/May, Monsoon/Summer: Jun/Aug, Autumn Clear: Sep/Oct/Nov/Dec), reserving distinct seasonal scenes as evaluation holdouts (e.g. Manali Aug for locked test, Manali Mar for validation, Munsyari May as spring holdout) to prove out-of-date generalization.
- **D-07 (Whole-Strip Level Stratification for SuperDove):** Continuous PlanetScope SuperDove strips are partitioned strictly at the whole-strip level. Individual continuous acquisition strips are never split across train and evaluation, guaranteeing zero flight-line boundary leakage along orbital paths. 6 strips allocated to training/representation learning; 3 strips held out for validation/evaluation across regions.
- **D-08 (Two-Tiered Split Schema in dataset_splits_v2.json):** The output split manifest defines explicit, non-overlapping index partitions:
  - *Tier 1: Supervised Ground-Truth Splits:* `supervised_train`, `supervised_val`, `locked_test` (156 records), `buffer_quarantined`.
  - *Tier 2: Quality-Manifest Strip Splits:* `ssl_train_pool` (clear/snow/cloud patches from training strips), `unlabelled_val_pool` (patches from holdout strips), `rejected_pool` (NoData margins and heavy shadow).
- **D-09 (Full Statistical & Spatial Leakage Audit):** The pipeline outputs `alpine_explorer/data/splits/spatial_leakage_audit_v2.json` and a comprehensive Markdown summary documenting minimum distances ($\min(d) \ge 2.0\text{ km}$), quarantined patch counts, 0.0% overlap verification, split bounding boxes, and SHA256 checksums.

</user_constraints>

---

## 1. Mathematical Foundations & Distance Computation

### Spatial Autocorrelation & The Buffer Zone Principle
Tobler's First Law of Geography states: *"Everything is related to everything else, but near things are more related than distant things."*
In high-resolution satellite remote sensing ($3\text{ m}$ GSD), pixels and patches in close spatial proximity share identical atmospheric attenuation, illumination angle, localized weather, and geomorphological textures. Evaluating a model on patches geographically adjacent to its training patches produces artificially inflated accuracy due to memorization of local textures rather than learning generalized spectral representations.

To break spatial autocorrelation, Phase 5 enforces a strict minimum distance:
$$\min_{i \in \text{Train}, j \in \text{Eval}} d(\mathbf{c}_i, \mathbf{c}_j) \ge 2,000\text{ m} \quad (2.0\text{ km})$$
where $\mathbf{c} = (X_c, Y_c)$ is the patch centroid in native projected coordinates.

### Distance Metrics: Projected UTM Euclidean vs Haversine Geodesic
1. **Intra-Zone Pairs (Same CRS / Region):**
   Scenes within the same UTM zone (`EPSG:32643`, `EPSG:32644`, or `EPSG:32645`) are projected on a conformal Transverse Mercator grid where coordinates are expressed directly in linear meters. For any two centroids $(X_1, Y_1)$ and $(X_2, Y_2)$ in the same zone:
   $$d_{\text{intra}} = \sqrt{(X_1 - X_2)^2 + (Y_1 - Y_2)^2}$$
   This metric calculation is mathematically exact in meters, computationally instantaneous, and introduces zero ellipsoidal distortion.

2. **Cross-Zone Pairs (Inter-Region):**
   When comparing patches from different UTM zones (e.g., Manali in UTM 43N vs Munsyari in UTM 44N), planar coordinate subtraction is invalid. Coordinates are transformed to WGS84 ellipsoidal coordinates $(\phi, \lambda)$ via `rasterio.warp.transform`, and the great-circle geodesic distance is calculated using the Haversine formula:
   $$a = \sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta \lambda}{2}\right)$$
   $$d_{\text{inter}} = 2 R \arctan2\left(\sqrt{a}, \sqrt{1 - a}\right) \quad (R = 6,371,000\text{ m})$$

3. **Computational Optimization via SciPy cKDTree:**
   Computing pairwise distances between $M$ evaluation centroids and $N$ candidate centroids can be accelerated to $O(N \log M)$ query time using `scipy.spatial.cKDTree` on projected coordinates, allowing instant spatial filtering across all 14,396 catalog patches in $< 50\text{ ms}$.

---

## 2. Empirical Analysis of Ground-Truth Candidates vs Evaluation Sets

Empirical inspection of the 562 ground-truth records from [gold_standard_labels.json](file:///D:/1830639/alpine_explorer/data/ground_truth/gold_standard_labels.json) yields the following geographic breakdown:

| Split Reservation | Record Count | Target Scenes | CRS / Zone | Region |
| :--- | :---: | :--- | :---: | :--- |
| **`LOCKED_TEST`** | 156 | `manali_aug26_composite.tif` (154)<br>`ooty_aug26_composite.tif` (2) | `EPSG:32643`<br>`EPSG:32643` | Manali (Himachal Pradesh)<br>Ooty (Tamil Nadu) |
| **`HISTORICAL_VALIDATION`** | 55 | `manali_apr26_composite.tif` (50)<br>`darjeeling_aug26_composite.tif` (5) | `EPSG:32643`<br>`EPSG:32645` | Manali (Himachal Pradesh)<br>Darjeeling (West Bengal) |
| **`HISTORICAL_VALIDATION_EXTENDED`** (Manali Mar) | 102 | `manali_mar26_composite.tif` (102) | `EPSG:32643` | Manali (Himachal Pradesh) |
| **`EXCLUDED_AMBIGUOUS`** | 52 | Multi-scene (10 mixed, 16 nodata, 26 skips) | Mixed | Quarantined from all splits |
| **`TRAINING_CANDIDATE_PENDING_BUFFER`** | 197 | `munsyari_jan26_composite.tif` (197) | `EPSG:32644` | Munsyari (Uttarakhand) |

### Key Distance Measurements
- **Candidate-to-Test Minimum Distance:** Measured exactly at **302.74 km** (between Munsyari Jan candidates and Manali Aug locked test patches).
- **Candidate-to-Val Minimum Distance:** Measured exactly at **296.39 km** (between Munsyari Jan candidates and Manali Mar validation patches).
- **Ratio to Required Threshold:** The minimum physical separation exceeds the required $2.0\text{ km}$ threshold by **over 148 times**!
- **Conclusion for Ground Truth:** All 197 Munsyari Jan candidates satisfy the $\ge 2.0\text{ km}$ buffer criteria with 100% margin, allowing all 197 to safely graduate from `PENDING_BUFFER` to `supervised_train`.

---

## 3. SuperDove Strip Partitioning & Whole-Strip Stratification

The 9 PlanetScope SuperDove strips registered in `strips.json` contain 13,834 patches in `patch_manifest_v2.json`. All 9 strips are situated in Manali (`EPSG:32643`), acquired across three distinct seasonal dates:

| Strip ID | Scene ID | Acquisition Date | Season Block | Width $\times$ Height | Total Patches |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **8547043** | `manali_2026-01-21_8547043` | 2026-01-21 | Deep Winter | $11358 \times 7488$ | 1,650 |
| **8547147** | `manali_2026-01-21_8547147` | 2026-01-21 | Deep Winter | $4461 \times 5240$ | 441 |
| **8547355** | `manali_2026-01-21_8547355` | 2026-01-21 | Deep Winter | $10831 \times 11653$ | 2,496 |
| **8618270** | `manali_2026-02-23_8618270` | 2026-02-23 | Late Winter | $6193 \times 11550$ | 1,377 |
| **8618272** | `manali_2026-02-23_8618272` | 2026-02-23 | Late Winter | $1407 \times 6716$ | 180 |
| **8618452** | `manali_2026-02-23_8618452` | 2026-02-23 | Late Winter | $3436 \times 11504$ | 765 |
| **8618816** | `manali_2026-02-23_8618816` | 2026-02-23 | Late Winter | $11819 \times 11674$ | 2,704 |
| **8808917** | `manali_2026-05-27_8808917` | 2026-05-27 | Spring Thaw | $11082 \times 11655$ | 2,548 |
| **8808946** | `manali_2026-05-27_8808946` | 2026-05-27 | Spring Thaw | $7412 \times 11586$ | 1,673 |
| **Total** | | | | | **13,834** |

### Whole-Strip Stratification Strategy
Per Decision D-07, strips are partitioned at the whole-strip level to prevent flight-line boundary leakage:
- **Evaluation Holdout Strips (3 strips):**
  - `8808917` (May 27, 2,548 patches): Held out as the Spring Snowmelt/Thaw unlabelled evaluation benchmark.
  - `8618452` (Feb 23, 765 patches): Held out as Late Winter validation corridor.
  - `8547147` (Jan 21, 441 patches): Held out as Deep Winter validation corridor.
  - Total Holdout Patches: 3,754 patches.
- **Training / SSL Pretraining Strips (6 strips):**
  - `8547043` (Jan 21, 1,650 patches)
  - `8547355` (Jan 21, 2,496 patches)
  - `8618270` (Feb 23, 1,377 patches)
  - `8618272` (Feb 23, 180 patches)
  - `8618816` (Feb 23, 2,704 patches)
  - `8808946` (May 27, 1,673 patches)
  - Total Training Strip Patches: 10,080 patches.

### Multi-Temporal Footprint Buffer Filtering (Decision D-03)
Because the 6 training strips cover Manali Valley across different dates, any patch within those 6 strips that falls $< 2.0\text{ km}$ from the 154 Manali Aug `LOCKED_TEST` centroids or Manali validation centroids is tagged `BUFFER_QUARANTINE_EXCLUDED`.
- This filters out patches covering the exact same ground as the test set, guaranteeing zero multi-temporal landmark memorization while preserving thousands of clean, distant SuperDove patches for self-supervised pretraining (`ssl_train_pool`).

---

## 4. Deliverables Architecture & Schemas

### Directory Structure
```
alpine_explorer/
  core/
    dataset_splitter.py          # Core spatial distance and split engine
  data/
    splits/
      dataset_splits_v2.json     # Two-tiered split indices and metadata
      spatial_leakage_audit_v2.json  # Comprehensive pairwise distance audit
      spatial_leakage_audit_v2.md    # Markdown human-readable audit report
```

### Two-Tiered Split Schema (`dataset_splits_v2.json`)
```json
{
  "version": "2.0",
  "generated_at": "2026-11-20T...",
  "buffer_threshold_meters": 2000.0,
  "summary": {
    "total_patches_indexed": 14396,
    "supervised_records_count": 562,
    "quality_manifest_patches_count": 13834,
    "supervised_train_count": 197,
    "supervised_val_count": 157,
    "locked_test_count": 156,
    "buffer_quarantined_count": "...",
    "ssl_train_pool_count": "...",
    "unlabelled_val_pool_count": 3754
  },
  "supervised_splits": {
    "train": ["munsyari_jan26_composite.tif_1258_3686", "..."],
    "val": ["manali_mar26_composite.tif_1344_3808", "..."],
    "locked_test": ["manali_aug26_composite.tif_5152_5152", "..."],
    "excluded_ambiguous": ["manali_mar26_composite.tif_0_5824", "..."]
  },
  "strip_splits": {
    "training_strip_ids": ["8547043", "8547355", "8618270", "8618272", "8618816", "8808946"],
    "evaluation_strip_ids": ["8547147", "8618452", "8808917"],
    "ssl_train_pool": ["manali_2026-01-21_8547043_0_0", "..."],
    "unlabelled_val_pool": ["manali_2026-05-27_8808917_0_0", "..."],
    "buffer_quarantined": ["..."],
    "rejected_pool": ["..."]
  },
  "minimum_pairwise_distances_meters": {
    "supervised_train_to_locked_test": 302740.0,
    "supervised_train_to_supervised_val": 296390.0,
    "ssl_train_to_locked_test": 2005.4
  }
}
```

---

## 5. Implementation Plan Decomposition

Phase 5 decomposes into two dependency-ordered waves:

- **Plan 05-01 (Wave 1): Spatial Buffer Engine, Distance Vectorization & Core Dataset Splitter**
  - Implement `alpine_explorer/core/dataset_splitter.py` with `SpatialBufferEngine`, cKDTree projected distance calculation, Haversine cross-zone calculator, and whole-strip partitioner.
  - Implement unit test suite `tests/test_spatial_buffer_engine.py` testing intra-zone and cross-zone distance calculations, buffer threshold clamping, and whole-strip assignment logic.

- **Plan 05-02 (Wave 2): Split Manifest Generation, Mathematical Leakage Audit & Full Verification Suite**
  - Implement batch splitting CLI in `dataset_splitter.py` to produce `dataset_splits_v2.json`, `spatial_leakage_audit_v2.json`, and `spatial_leakage_audit_v2.md`.
  - Update `split` fields in `patch_manifest_v2` and `gold_standard_labels`.
  - Implement `tests/test_spatial_leakage.py` asserting $\min(d) \ge 2.0\text{ km}$, 0.0% patch overlap, exact 156 locked test count, 157 validation count, and zero mutation of source files.
