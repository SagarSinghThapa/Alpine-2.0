# Phase 4: Human Ground-Truth Reconstruction - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.  
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-20  
**Phase:** 4-human-ground-truth-reconstruction  
**Areas discussed:** Taxonomy Standardization & Ambiguity Handling, Harmonization Scope & Provenance, Coordinate Normalization & Geographic Binding, Evaluation Reservation & Leakage Safeguards, Storage Layout & Cryptographic Integrity

---

## 1. Taxonomy Standardization & Ambiguity Handling

| Option | Description | Selected |
|--------|-------------|:--------:|
| Strict 6-Class Taxonomy + Ambiguity Quarantine | Map all valid annotations into canonical classes (`forest`, `snow_ice`, `water`, `urban`, `barren`, `cloud`). Quarantine `nodata` and `skip` into `EXCLUDED_NODATA_OR_SKIPPED`, and tag `mixed` as `AMBIGUOUS_MIXED`, excluding both from single-label metrics while retaining them for multi-label auditing | ✓ |
| Heuristic Majority Class Mapping | Force-map `mixed` to `snow_ice` or `barren` based on spectral brightness and NDVI thresholds | |
| Discard Ambiguous Records Completely | Drop all `skip`, `nodata`, and `mixed` rows from the unified dataset | |

**User's choice:** Strict 6-Class Taxonomy + Ambiguity Quarantine (Option 1A)  
**Notes:** Prevents corrupted ground truth and label noise from degrading scientific evaluation.

---

## 2. Harmonization Scope & Unified Ground Truth Schema

| Option | Description | Selected |
|--------|-------------|:--------:|
| Comprehensive 3-Source Harmonization | Unify all 229 legacy candidate reviews + 100 Phase 7 frozen reviews + 233 historical GUI review records (total 562 candidate annotations) into a structured `GroundTruthRecord` with complete provenance fields | ✓ |
| Two-Source Review Harmonization | Unify only the 229 legacy and 100 Phase 7 reviews (329 records), keeping `gui_tasks_v2.csv` separate | |
| Independent Per-Campaign Catalogs | Maintain separate CSV catalogs for each review campaign without unification | |

**User's choice:** Comprehensive 3-Source Harmonization (Option 2A)  
**Notes:** Delivers end-to-end traceability across all human annotations produced during the project.

---

## 3. Scene Coordinate Normalization & Geographic Bounding Boxes

| Option | Description | Selected |
|--------|-------------|:--------:|
| Canonical Registry Mapping + UTM Coordinate Binding | Resolve informal scene names (e.g. `munsyari_jan26` $\to$ `munsyari_jan26_composite.tif`) against Phase 1 canonical scene registry, verify boundary clamping within raster extents, and attach native UTM bounding boxes and CRS | ✓ |
| Pixel Coordinates Only | Retain raw $(x, y)$ pixel coordinates without resolving canonical filenames or geographic coordinates | |
| Global Lat/Lon WGS84 Reprojection | Reproject all coordinates into geographic WGS84 decimal degrees | |

**User's choice:** Canonical Registry Mapping + UTM Coordinate Binding (Option 3A)  
**Notes:** Essential for Phase 5 spatial distance matrix calculations ($\ge 2\text{ km}$ buffer enforcement).

---

## 4. Evaluation Reservation & Leakage Safeguards

| Option | Description | Selected |
|--------|-------------|:--------:|
| Explicit Evaluation Reservation + Manali March Quarantine (Modified Option 4A) | Preserve 156 locked test samples under `LOCKED_TEST`. Preserve 55 historical validation records under `HISTORICAL_VALIDATION`. Explicitly quarantine the 100 Phase 7 Manali March reviews under `PENDING_SPATIAL_LEAKAGE_AUDIT` (do NOT automatically mark them training-eligible). Preserve original split provenance of every annotation. Require Phase 5 spatial/temporal checks before any reviewed sample enters training | ✓ |
| Automated Training Eligibility for Completed Reviews | Automatically mark all completed non-test annotations as training-eligible | |
| Defer All Reservations to Phase 5 | Store annotations without reservation tags and let Phase 5 determine splits from scratch | |

**User's choice:** Modified Option 4A  
**Notes:** User emphasized that zero exact coordinate overlap does not prove geographic independence (due to spatial autocorrelation), and Manali March was historically used for validation. Strict reservations protect scientific integrity.

---

## 5. Storage Layout & Cryptographic Integrity

| Option | Description | Selected |
|--------|-------------|:--------:|
| Non-Destructive Versioned Storage (`data/ground_truth/`) | Emit `gold_standard_labels.json` and `.csv` in `alpine_explorer/data/ground_truth/`, accompanied by `ground_truth_audit.json`. Retain all source CSVs as read-only, with automated SHA256 regression assertions in CI | ✓ |
| Overwrite Historical CSV Files | Consolidate and overwrite legacy CSV files directly in `scratch/` | |
| Ephemeral Ground Truth Database | Load review CSVs into a local SQLite database during runtime without dedicated data artifacts | |

**User's choice:** Non-Destructive Versioned Storage (Option 5A)  
**Notes:** Guarantees reproducibility and maintains historical baseline audit trails.

---

## Downstream Discretion

- Downstream researcher and planner agents decide:
  - Exact helper function signatures for string normalization.
  - JSON schema formatting in `ground_truth_audit.json`.
  - Additional diagnostic plotting helpers in CLI tools.

## Deferred Ideas

- Active learning human-in-the-loop annotation UI — deferred to Phase 11 dashboard / Phase 12.
- Multi-annotator inter-rater reliability scoring (Cohen's Kappa) — deferred to academic thesis report (Phase 13).
