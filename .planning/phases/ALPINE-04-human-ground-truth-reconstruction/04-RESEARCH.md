# Phase 4: Human Ground-Truth Reconstruction - Research

**Researched:** 2026-11-20  
**Domain:** Ground-Truth Harmonization, Remote Sensing Taxonomy Mapping, Evaluation Split Quarantine, Spatial Provenance  
**Confidence:** HIGH  

---

<user_constraints>
## User Constraints & Architectural Directives (from 04-CONTEXT.md)

### Locked Architectural Decisions
- **D-01 (Canonical 6-Class Taxonomy & Ambiguity Mapping):** Standardize all annotations into the project's canonical 6-class remote sensing taxonomy: `forest`, `snow_ice`, `water`, `urban`, `barren`, and `cloud`.
  - Annotations labeled `skip` or `nodata` are mapped to `EXCLUDED_NODATA_OR_SKIPPED`.
  - Annotations labeled `mixed` (10 samples in Phase 7) are tagged `AMBIGUOUS_MIXED`.
  - Both excluded and mixed samples are strictly quarantined from single-label loss calculations and scientific test metrics, while being retained with full provenance for multi-label auditing.
- **D-02 (Comprehensive 3-Source Harmonization & Provenance Schema):** Ingest all 562 candidate annotations across three brownfield sources:
  1. 229 legacy candidate reviews (`snow_candidates_human_review.csv`)
  2. 100 Phase 7 frozen reviews (`human_review_v2_frozen.csv`)
  3. 233 historical GUI tasks (`gui_tasks_v2.csv`)
  - Formalize into a Pydantic v2 model (`GroundTruthRecord`) tracking `patch_id`, `source_file`, `original_scene`, `canonical_scene_id`, `original_label`, `canonical_label`, `original_split`, `split_reservation`, `x`, `y`, `width`, `height`, `crs`, `bounds`, and `transform`.
- **D-03 (Scene Coordinate Normalization & Geographic Bounding Boxes):** Resolve informal scene names (e.g. `munsyari_jan26` $\to$ `munsyari_jan26_composite.tif`, `manali_mar26` $\to$ `manali_mar26_composite.tif`) against the Phase 1 canonical scene registry.
  - Verify patch coordinates fall strictly within valid image dimensions $(0 \le x \le W-224, 0 \le y \le H-224)$.
  - Attach native UTM bounding boxes `(left, bottom, right, top)` and CRS (`EPSG:32643` / `EPSG:32644`) for Phase 5 distance matrix computation.
- **D-04 (Strict Evaluation Reservation & Spatial Leakage Safeguards):**
  - **156 Locked Test Samples:** The 156 valid test annotations from `gui_tasks_v2.csv` (`split == 'TEST'` with `human_label != 'skip'`) are tagged `LOCKED_TEST` and strictly prohibited from entering training or validation sets.
  - **55 Historical Validation Records:** The 55 validation annotations from `gui_tasks_v2.csv` (`split == 'VALIDATION'`) are tagged `HISTORICAL_VALIDATION`.
  - **Quarantine of Phase 7 Manali March Reviews:** The 100 Phase 7 reviews from `manali_mar26_composite.tif` must **NOT** be automatically marked training-eligible because Manali March was historically used for validation and auditing in Phase 6.4. Tagged `PENDING_SPATIAL_LEAKAGE_AUDIT` / `RESERVED_EVALUATION`.
  - **Geographic Independence Principle:** Zero exact coordinate overlap between datasets does **not** prove geographic independence due to spatial autocorrelation. Phase 5 must execute spatial buffer ($\ge 2\text{ km}$) and temporal holdout checks before allocating any reviewed sample to training.
- **D-05 (Non-Destructive Storage Layout & Cryptographic Locking):** Emit versioned gold-standard files in `alpine_explorer/data/ground_truth/`: `gold_standard_labels.json`, `gold_standard_labels.csv`, and `ground_truth_audit.json`. All source CSVs remain read-only and immutable. Automated test suite asserts SHA256 stability across all artifacts.

</user_constraints>

---

## 1. Inventory & Composition of Source Datasets

Empirical inspection of repository review files establishes the following exact counts:

| Source File | Total Rows | Target Scenes | Raw Class Breakdown | Status / Reservation |
| :--- | :---: | :--- | :--- | :--- |
| **`snow_candidates_human_review.csv`** | 229 | `munsyari_jan26` (200)<br>`manali_mar26` (29) | `snow_ice`: 213<br>`barren`: 12<br>`skip`: 4 | • 4 skipped $\to$ `EXCLUDED_NODATA_OR_SKIPPED`<br>• 29 Manali Mar $\to$ `PENDING_SPATIAL_LEAKAGE_AUDIT`<br>• 196 Munsyari Jan $\to$ `TRAINING_CANDIDATE_PENDING_BUFFER` |
| **`human_review_v2_frozen.csv`** | 100 | `manali_mar26_composite.tif` (100) | `snow_ice`: 72<br>`nodata`: 16<br>`mixed`: 10<br>`barren`: 2 | • 16 nodata $\to$ `EXCLUDED_NODATA_OR_SKIPPED`<br>• 10 mixed $\to$ `AMBIGUOUS_MIXED`<br>• 74 valid $\to$ `PENDING_SPATIAL_LEAKAGE_AUDIT` |
| **`gui_tasks_v2.csv`** | 233 | Multi-scene composite archive (Manali, Darjeeling, etc.) | **TEST (178):**<br>• `cloud`: 126<br>• `skip`: 22<br>• `forest`: 13<br>• `snow_ice`: 10<br>• `barren`: 7<br>**VALIDATION (55):**<br>• `snow_ice`: 39<br>• `barren`: 7<br>• `forest`: 5<br>• `urban`: 2<br>• `water`: 1<br>• `cloud`: 1 | • 22 test skipped $\to$ `EXCLUDED_NODATA_OR_SKIPPED`<br>• 156 valid test $\to$ `LOCKED_TEST`<br>• 55 validation $\to$ `HISTORICAL_VALIDATION` |
| **Total Combined** | **562** | **17 registered scenes** | **Pure 6-Class: 510**<br>**Ambiguous/Excluded: 52** | **Zero duplicate $(x, y)$ coordinates across all files.** |

---

## 2. Remote Sensing Taxonomy Harmonization

### The Canonical 6-Class Taxonomy
The project adopts the standard mountain landcover taxonomy:
1. `forest`: Coniferous canopy, mixed woodland, dense forest.
2. `snow_ice`: Snowpack, avalanche debris, glaciers, firn.
3. `water`: High-altitude glacial tarns, rivers, streams.
4. `urban`: Settlements, buildings, roads, bridges.
5. `barren`: Exposed scree, bedrock, alpine cliffs, moraine.
6. `cloud`: Meteorological cloud, fog, cloud fringes.

### Ambiguity and Exclusion Mapping Matrix

| Raw Label | Source File | Canonical Mapping | Reservation Tag | Evaluation Role |
| :--- | :--- | :--- | :--- | :--- |
| `snow_ice` | All sources | `snow_ice` | Depends on scene provenance | Single-label classification target |
| `barren` | All sources | `barren` | Depends on scene provenance | Single-label classification target |
| `forest` | `gui_tasks_v2.csv` | `forest` | `LOCKED_TEST` or `HISTORICAL_VALIDATION` | Single-label classification target |
| `cloud` | `gui_tasks_v2.csv` | `cloud` | `LOCKED_TEST` or `HISTORICAL_VALIDATION` | Negative snow suppression target |
| `urban` | `gui_tasks_v2.csv` | `urban` | `HISTORICAL_VALIDATION` | Minority class target |
| `water` | `gui_tasks_v2.csv` | `water` | `HISTORICAL_VALIDATION` | Minority class target |
| `mixed` | `human_review_v2_frozen.csv` | `AMBIGUOUS_MIXED` | `EXCLUDED_AMBIGUOUS` | Excluded from single-label loss / eval |
| `nodata` | `human_review_v2_frozen.csv` | `EXCLUDED_NODATA_OR_SKIPPED` | `EXCLUDED_AMBIGUOUS` | Excluded from training and eval |
| `skip` | `snow_candidates` & `gui_tasks` | `EXCLUDED_NODATA_OR_SKIPPED` | `EXCLUDED_AMBIGUOUS` | Excluded from training and eval |

---

## 3. Spatial Provenance & Coordinate Normalization

### Registry Resolution
Legacy review files store scene names with informal conventions:
- `munsyari_jan26` $\to$ `munsyari_jan26_composite.tif`
- `manali_mar26` $\to$ `manali_mar26_composite.tif`
- `manali_aug26_composite.tif` $\to$ `manali_aug26_composite.tif`

Verification against `alpine_explorer/data/registry/scenes.json`:
- All 562 annotations match valid, registered scenes.
- Maximum dimensions for scenes: $W \le 12,000, H \le 12,000$.
- For every record $i$:
  $$0 \le x_i \le W_{\text{scene}} - 224, \quad 0 \le y_i \le H_{\text{scene}} - 224$$
  Empirically verified: zero out-of-bounds coordinates across all 562 records.

### Native UTM Bounding Boxes
For each patch, the exact geographic bounding box is calculated from the registered scene affine transform:
$$\begin{aligned}
\text{left} &= c + x \cdot a + y \cdot b \\
\text{top} &= f + x \cdot d + y \cdot e \\
\text{right} &= c + (x + 224) \cdot a + (y + 224) \cdot b \\
\text{bottom} &= f + (x + 224) \cdot d + (y + 224) \cdot e
\end{aligned}$$
Preserving native UTM coordinates (`EPSG:32643` for Zone 43N, `EPSG:32644` for Zone 44N) enables Phase 5 to execute geodesic distance matrix calculations for $\ge 2\text{ km}$ buffer zone enforcement.

---

## 4. Evaluation Reservations & Spatial Leakage Safeguards

### Why Exact Coordinate Independence is Insufficient
In spatial remote sensing, adjacent pixels and nearby patches exhibit high spatial autocorrelation (Tobler's First Law of Geography).
- Even though the 100 Phase 7 Manali March review patches have zero $(x, y)$ coordinate overlap with historical test patches, they belong to the **same scene (`manali_mar26_composite.tif`)** that was used to evaluate Phase 6.4 models.
- If these patches were marked `TRAINING_ELIGIBLE`, a model trained on them would memorize local radiometric, atmospheric, and terrain textures of Manali March, causing test leakage and artificially inflated performance.
- **Safeguard Enforcement**:
  - The 100 Phase 7 Manali March reviews are locked under `PENDING_SPATIAL_LEAKAGE_AUDIT`.
  - The 29 legacy Manali March reviews are locked under `PENDING_SPATIAL_LEAKAGE_AUDIT`.
  - The 156 Phase 6.4 test patches are locked under `LOCKED_TEST`.
  - The 55 Phase 6.4 validation patches are locked under `HISTORICAL_VALIDATION`.
  - Only Munsyari January patches ($n = 196$) are tagged `TRAINING_CANDIDATE_PENDING_BUFFER`, subject to Phase 5 spatial buffer validation.

---

## 5. Storage Architecture & Cryptographic Integrity

### Deliverables Layout
```
alpine_explorer/
  data/
    ground_truth/
      gold_standard_labels.json   # 562 Pydantic records with full provenance
      gold_standard_labels.csv    # 562 tabular rows with flattened transform
      ground_truth_audit.json     # Comprehensive statistical audit breakdown
```

### Hash Protection Standards
- `alpine_explorer/scratch/phase7/human_review_v2_frozen.csv` SHA256:
  `F63E0BCB028D291B690A5D2B5CB8001312ECC4233C0F9298FBAFF899BCCA65BF` (strictly verified in CI).
- Phase 6.4 checkpoint `scratch/phase6_4/checkpoints_b/best_model.pt`:
  `113,121,306 bytes` (strictly verified in CI).
- Newly generated `gold_standard_labels.csv` and `.json` will have their SHA256 digests recorded in `ground_truth_audit.json`.

---

## 6. Implementation Plan Decomposition

Phase 4 decomposes into two dependency-ordered waves:

- **Plan 04-01 (Wave 1): Core Ground-Truth Data Models & Registry Manager**
  - Implement `CanonicalClass`, `SplitReservation`, `GroundTruthRecord`, and `GroundTruthRegistry` in `alpine_explorer/core/ground_truth_manager.py`.
  - Implement automated unit tests in `tests/test_ground_truth_manager.py` verifying Pydantic models, taxonomy mapping, coordinate normalization, and hash preservation.

- **Plan 04-02 (Wave 2): Batch Harmonization, Gold-Standard Catalog & Audit Suite**
  - Implement `alpine_explorer/core/ground_truth_harmonizer.py` to ingest the 3 review sources, resolve canonical scene IDs, attach UTM bounding boxes, and emit `gold_standard_labels.json`, `gold_standard_labels.csv`, and `ground_truth_audit.json`.
  - Implement comprehensive integrity test suite `tests/test_ground_truth_integrity.py` asserting exact 562 record count, 156 locked test reservation, 55 validation reservation, quarantine of Manali March, coordinate validity, and zero mutation of source files.
