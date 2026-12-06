# Phase 5: Geographic and Temporal Leakage-Aware Dataset Splitting - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-20  
**Phase:** 05-geographic-and-temporal-leakage-aware-dataset-splitting  
**Areas discussed:** Spatial Buffer & Exclusion Margin Enforcement, Prior-Validation Quarantine Resolution (Manali March), Temporal Stratification & Seasonal Holdout Partitions, Dual-Catalog Split Architecture

---

## 1. Spatial Buffer & Exclusion Margin Enforcement

| Option | Description | Selected |
|--------|-------------|:--------:|
| **Native UTM Coordinate Euclidean Metric** | Compute distance in projected meters (EPSG:32643/32644/32645) for intra-region pairs, with geodesic Haversine distance for cross-region pairs; fast, exact, and avoids re-projection distortion. | ✓ |
| Global WGS84 Geodesic Metric (Haversine/Vincenty) | Reproject all patch centroids from native UTM to WGS84 (EPSG:4326) and compute geodesic surface distance across all pairs. | |
| Bounding Box Margin Metric | Compute Euclidean distance between polygon bounding box boundaries rather than centroids to ensure edge-to-edge separation >= 2.0 km. | |

**User's choice:** Native UTM Coordinate Euclidean Metric  
**Notes:** Native UTM coordinates provide metric precision in meters without ellipsoid re-projection distortions.

| Option | Description | Selected |
|--------|-------------|:--------:|
| **Strict Buffer Quarantine (BUFFER_QUARANTINE_EXCLUDED)** | Any candidate patch whose centroid is < 2.0 km from any locked test or validation patch is completely excluded from training, preserving zero spatial leakage. | ✓ |
| Self-Supervised Unlabelled Pool | Allow buffer-violating patches to be used only for self-supervised representation learning, but strictly exclude from supervised loss. | |
| Dynamic Radial Exclusion | Allow patches at >= 1.5 km if no mountain ridge line separates them, otherwise enforce 2.0 km. | |

**User's choice:** Strict Buffer Quarantine (BUFFER_QUARANTINE_EXCLUDED)  
**Notes:** Preserves zero leakage without compromise. Any patch inside the 2 km buffer zone is discarded from training.

| Option | Description | Selected |
|--------|-------------|:--------:|
| **Global Multi-Temporal Footprint Buffer** | Enforce the 2.0 km buffer across all acquisition dates and scenes; if patch B in scene 2 is < 2.0 km from test patch A in scene 1, patch B is quarantined to prevent geographic terrain memorization. | ✓ |
| Intra-Scene Only Buffer | Enforce the 2.0 km buffer only within the same acquisition scene, permitting same-location patches from different seasons to enter training. | |
| Elevation-Gated Temporal Buffer | Enforce buffer across scenes only if elevation difference is < 300 meters. | |

**User's choice:** Global Multi-Temporal Footprint Buffer  
**Notes:** Critical spatial autocorrelation defense. Prevents the neural network from memorizing landmark topography (peaks, ridges, roads) across multi-temporal visits.

---

## 2. Prior-Validation Quarantine Resolution (Manali March)

| Option | Description | Selected |
|--------|-------------|:--------:|
| **Permanent Validation/Audit Reservation (HISTORICAL_VALIDATION_EXTENDED)** | Assign all 102 valid Manali March reviews strictly to validation/evaluation pools, completely excluding them from training to protect baseline comparability with Phase 6.4 and eliminate leakage. | ✓ |
| Dedicated Holdout Diagnostic Set (DIAGNOSTIC_HOLDOUT) | Keep all Manali March reviews as a dedicated out-of-loop diagnostic benchmark used solely for post-hoc threshold calibration and ablation auditing. | |
| Spatial Quadrant Sub-Splitting | Cluster Manali March into northern (val) and southern (train) quadrants separated by a >= 2.0 km exclusion corridor. | |

**User's choice:** Permanent Validation/Audit Reservation (HISTORICAL_VALIDATION_EXTENDED)  
**Notes:** In Phase 6.4, Manali March was the validation composite where threshold $\tau^* = 0.34$ was tuned. Locking all Manali March reviews into validation ensures unbroken scientific continuity with historical baselines.

| Option | Description | Selected |
|--------|-------------|:--------:|
| **Complete Scene-Level Validation Lock** | Designate the entire manali_mar26_composite.tif scene as an evaluation-only scene; zero patches (labelled or unlabelled) from Manali March enter training, while manali_apr26 remains quarantined as a duplicate. | ✓ |
| Patch-Level Lock with Buffer Within Scene | Allow unlabelled patches from manali_mar26 that are >= 2.0 km away from any validation review to enter training. | |
| Exclude Whole Scene from Alpine 2.0 Splits | Omit manali_mar26 entirely from the new split manifests, reserving it solely as a legacy baseline verification asset. | |

**User's choice:** Complete Scene-Level Validation Lock  
**Notes:** Scene-level lock guarantees zero leakage between the primary validation scene and training rasters.

---

## 3. Temporal Stratification & Seasonal Holdout Partitions

| Option | Description | Selected |
|--------|-------------|:--------:|
| **Season-Stratified Scene Partitions** | Partition whole acquisition dates by season (Winter: Jan/Feb, Spring: Mar/May, Monsoon/Summer: Jun/Aug, Autumn: Sep/Oct/Nov/Dec), reserving distinct seasonal scenes as evaluation holdouts (e.g. Manali Aug for locked test, Manali Mar for validation, Munsyari May as spring holdout) to prove out-of-date generalization. | ✓ |
| Per-Region Seasonal Rotation | Ensure every geographic region (Manali, Munsyari, Darjeeling, Ooty) has at least one full seasonal acquisition completely held out from training. | |
| Acquisition Timestamp Chronological Split | Train on acquisitions prior to July 2026, validate on July-September, and test on October-December 2026 (strict future-forecasting holdout). | |

**User's choice:** Season-Stratified Scene Partitions  
**Notes:** Rigorously evaluates whether the model can generalize to different seasonal snow and cloud dynamics on unseen dates.

| Option | Description | Selected |
|--------|-------------|:--------:|
| **Whole-Strip Level Stratification** | Assign each entire SuperDove strip to either train or validation/test; never split a continuous strip across train and eval, guaranteeing zero flight-line boundary leakage. | ✓ |
| Spatial Segment Buffering Within Strips | Split strips along flight-lines into alternating train/val blocks separated by >= 2.0 km buffer gaps to maximize regional representation in training. | |
| Random Patch Sampling With Buffer Enforcement | Sample patches across all strips and apply the 2.0 km buffer filter globally, dropping buffer-violating patches. | |

**User's choice:** Whole-Strip Level Stratification  
**Notes:** Prevents adjacent along-track pixel leakage across strip boundaries.

---

## 4. Dual-Catalog Split Architecture & Leakage Verification

| Option | Description | Selected |
|--------|-------------|:--------:|
| **Two-Tiered Split Schema (Supervised vs Quality-Pool)** | dataset_splits_v2.json defines explicit index sets for supervised ground-truth splits (supervised_train, supervised_val, locked_test, buffer_quarantined) and quality-manifest strip splits (ssl_train_pool, unlabelled_val_pool, rejected_pool), with patch_manifest_v2 and gold_standard_labels updated with matching split tags. | ✓ |
| Unified Flat Split Catalog | Merge all patches into a single unified catalog where every patch receives a single global split tag. | |
| Separate JSON Split Files | Output separate split manifests: supervised_splits_v2.json and strip_splits_v2.json. | |

**User's choice:** Two-Tiered Split Schema (Supervised vs Quality-Pool)  
**Notes:** Clean separation between supervised fine-tuning labels and large-scale unlabelled/pseudo-labelled SuperDove patches.

| Option | Description | Selected |
|--------|-------------|:--------:|
| **Full Statistical & Spatial Leakage Audit (spatial_leakage_audit_v2.json + Markdown Report)** | Rigorously logs minimum pairwise distances (asserting min(d) >= 2.0 km), counts quarantined patches, validates zero patch overlap, records per-split class distributions, and exports split bounding boxes for GIS inspection. | ✓ |
| Minimal Hash & Overlap Verification | Only verify and log that patch IDs are disjoint (0% overlap) and record SHA256 hashes of the split manifest. | |
| Spatial Leakage Audit with Interactive HTML Map | Full statistical JSON report plus a standalone HTML/MapLibre visualization plotting train/val/test centroids and buffer circles. | |

**User's choice:** Full Statistical & Spatial Leakage Audit (spatial_leakage_audit_v2.json + Markdown Report)  
**Notes:** Provides auditable proof of zero data leakage for major project defense and research publications.

---

## the agent's Discretion

- Choice of distance matrix vectorization (e.g. `scipy.spatial.distance.cdist` or `cKDTree` for sub-second pairwise matrix computation).
- Balancing regional distribution among the 6 training strips vs 3 validation/evaluation strips.
- Exact CLI flags for `alpine_explorer/core/dataset_splitter.py`.

## Deferred Ideas
None. All topics discussed fall strictly within Phase 5 scope.
