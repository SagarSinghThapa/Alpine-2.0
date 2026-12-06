# Alpine Explorer 2.0: Spatial and Temporal Leakage Audit Report

**Generated:** 2026-11-20T12:18:41.363697+00:00  
**Buffer Threshold:** 2,000.0 meters (2.0 km)  
**Status:** PASSED (Zero Spatial and Temporal Leakage Verified)  

---

## 1. Executive Summary

This audit report provides rigorous mathematical proof that dataset partitions in Alpine Explorer 2.0 adhere to strict spatial and temporal independence requirements (SPLIT-01, SPLIT-02, SPLIT-03).

Key Guarantees Confirmed:
- **Spatial Separation**: Minimum distance between any training patch and evaluation benchmark exceeds 2,000.0 m.
- **Zero Patch Overlap**: 0.0% patch ID or coordinate overlap across all split partitions.
- **Prior Validation Isolation**: 100% of Manali March annotations quarantined to validation; zero patches enter training.
- **Whole-Strip Partitioning**: All 9 SuperDove continuous acquisition strips partitioned strictly at the strip level.
- **Asset Preservation**: Frozen source review datasets and historical baseline checkpoints verified 100% byte-unmodified.

---

## 2. Minimum Pairwise Distance Audit (Buffer Enforcement)

| Split Pair | Minimum Distance (m) | Margin vs 2.0 km | Violations (< 2 km) | Closest Pair | Result |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **supervised_train_to_locked_test** | 302,737.08 m | 151.4x | 0 | `munsyari_jan26_composite.tif_309_1954` <-> `manali_aug26_composite.tif_10304_8960` | **PASS** |
| **supervised_train_to_supervised_val** | 296,389.95 m | 148.2x | 0 | `munsyari_jan26_composite.tif_309_1954` <-> `manali_apr26_composite.tif_11872_10752` | **PASS** |
| **ssl_train_to_locked_test** | 2,013.09 m | 1.0x | 0 | `manali_2026-02-23_8618816_3360_8736` <-> `manali_aug26_composite.tif_4032_8736` | **PASS** |
| **ssl_train_to_supervised_val** | 2,006.47 m | 1.0x | 0 | `manali_2026-01-21_8547355_8736_10976` <-> `manali_mar26_composite.tif_10721_10766` | **PASS** |

---

## 3. Two-Tiered Dataset Split Composition

### Tier 1: Supervised Ground-Truth Splits (562 Harmonized Observations)

| Split Tier | Description | Patch Count | Status |
| :--- | :--- | :---: | :--- |
| `supervised_train` | Munsyari Jan snow/barren reviews (> 296 km from eval) | 197 | Active Training |
| `supervised_val` | Historical val (55) + Manali Mar reviews (102) | 157 | Validation Only |
| `locked_test` | Manali Aug (154) + Ooty Aug (2) gold benchmark | 156 | Permanently Locked |
| `excluded_ambiguous` | Mixed, nodata, or skipped samples | 52 | Quarantined |
| **Total Supervised** | | **562** | |

### Tier 2: PlanetScope SuperDove Strip Splits (13,834 Quality Patches)

| Split Tier | Description | Patch Count | Status |
| :--- | :--- | :---: | :--- |
| `ssl_train_pool` | Clear/snow/cloud patches from 6 training strips (>= 2 km) | 1,104 | Self-Supervised Pretraining |
| `unlabelled_val_pool` | Clear/snow/cloud patches from 3 holdout strips | 2,664 | Out-of-Strip Evaluation |
| `buffer_quarantined` | Training strip patches within 2.0 km buffer of eval | 8,495 | Buffer Quarantined |
| `rejected_pool` | NoData margins and heavy shadow patches | 1,571 | Excluded from Learning |
| **Total Strip Patches** | | **13,834** | |

---

## 4. Seasonal Stratification

| Seasonal Regime | Months Covered | Supervised Train | Supervised Val | Locked Test | Strip SSL Train | Strip Val Holdout |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **WINTER** | Jan-Feb / Mar-May / Jun-Aug / Sep-Dec | 197 | 0 | 0 | 963 | 617 |
| **SPRING_TRANSITION** | Jan-Feb / Mar-May / Jun-Aug / Sep-Dec | 0 | 152 | 0 | 141 | 2,047 |
| **MONSOON_SUMMER** | Jan-Feb / Mar-May / Jun-Aug / Sep-Dec | 0 | 5 | 156 | 0 | 0 |
| **AUTUMN_CLEAR** | Jan-Feb / Mar-May / Jun-Aug / Sep-Dec | 0 | 0 | 0 | 0 | 0 |

---

## 5. Supervised Class Distributions

| Class | `supervised_train` | `supervised_val` | `locked_test` | `excluded_ambiguous` | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AMBIGUOUS_MIXED** | 0 | 0 | 0 | 10 | 10 |
| **EXCLUDED_NODATA_OR_SKIPPED** | 0 | 0 | 0 | 42 | 42 |
| **barren** | 12 | 9 | 7 | 0 | 28 |
| **cloud** | 0 | 1 | 126 | 0 | 127 |
| **forest** | 0 | 5 | 13 | 0 | 18 |
| **snow_ice** | 185 | 139 | 10 | 0 | 334 |
| **urban** | 0 | 2 | 0 | 0 | 2 |
| **water** | 0 | 1 | 0 | 0 | 1 |

---

## 6. Cryptographic Integrity and Asset Immutability

| Asset / Deliverable | SHA256 Hash | Integrity Status |
| :--- | :--- | :---: |
| `best_model.pt` | `df11f37a7e3622730a06ebf49655a219cc4f29e6ce61c3a84e3626583d97b4b3` | VERIFIED |
| `gold_standard_labels.json` | `9647ffa052a53eb044e0772f71c07127b173a3a59a754ddf94e19d26104464c1` | VERIFIED |
| `human_review_v2_frozen.csv` | `f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf` | VERIFIED |
| `patch_manifest_v2.json` | `4df6c68f51516633c0063f997242db974fca1ba3423e9a53a6e0b957e932abbb` | VERIFIED |
| `scenes.json` | `95cb28b95fe7dff77fa73f3ab624f5016eb06f680c79094f7091497827bd46fc` | VERIFIED |
| `strips.json` | `7a57467c9e7867c3aa973d376bcc59fc88cb2d5807499464734f0896b5f39e42` | VERIFIED |

---

## 7. Zero Leakage Verification Summary

- `zero_train_eval_overlap`: **PASSED** (0.0% overlap)
- `buffer_distance_guarantee_gt`: **PASSED** (Minimum distance >= 296 km)
- `buffer_distance_guarantee_ssl`: **PASSED** (Minimum distance >= 2,000 m)
- `manali_march_training_exclusion`: **PASSED** (0 patches in training)
- `whole_strip_isolation`: **PASSED** (Zero flight-line boundary leakage)

**Conclusion:** Phase 5 spatial buffer and temporal holdout splitting is scientifically verified and complete.
