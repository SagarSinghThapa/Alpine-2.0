# Phase 3: UDM2 Processing and Cloud/Snow Quality Assessment - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.  
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-20  
**Phase:** 3-udm2-processing-and-cloud-snow-quality-assessment  
**Areas discussed:** UDM2 Band Mapping & Quality Semantics, Quality vs Ground-Truth Decoupling, Missing UDM2 Policy, Patch Triage & Multi-Pool Partitioning, Configurable Quality Policy, Manifest Versioning & Storage

---

## 1. UDM2 Band Semantics & Bit Interpretation

| Option | Description | Selected |
|--------|-------------|:--------:|
| Verified PlanetScope 8-Band Specification | Interpret UDM2 as 8 distinct byte bands (B1 Clear, B2 Snow, B3 Shadow, B4 Light Haze, B5 Heavy Haze, B6 Cloud, B7 Confidence, B8 Unusable Data) with non-zero boolean masking | ✓ |
| Legacy Bitmask Decoding (UDM1 Only) | Decode Band 8 legacy bitmask without leveraging multispectral UDM2 quality layers | |
| Binary Usability Mask Only | Collapse all UDM2 bands into a single binary clear/not-clear mask on read | |

**User's choice:** Verified PlanetScope 8-Band Specification  
**Notes:** Directly maps to Planet's official SuperDove specifications and enables fine-grained atmospheric triage.

---

## 2. Decoupling Atmospheric QA from Ground Truth

| Option | Description | Selected |
|--------|-------------|:--------:|
| Strict Decoupling (QA for Triage, Never for Direct Truth or Inputs) | UDM2 snow is treated as an atmospheric/spectral indicator, NOT ground truth. Never fed into model input layers. Never assumed 100% free of thin clouds | ✓ |
| Weak Decoupling (UDM2 as Pseudo Ground Truth) | Automatically assign pseudo-labels based on UDM2 snow and cloud masks | |
| Direct Neural Input (Stack UDM2 into Model Tensors) | Pass UDM2 bands alongside spectral bands directly into Swin-T | |

**User's choice:** Strict Decoupling  
**Notes:** Phase 6.4 proved that direct UDM2 input causes catastrophic model collapse to Urban when masks are absent at test time, and automated pseudo-labels cause severe cloud-to-snow confusion.

---

## 3. Policy for Scenes Lacking UDM2 Rasters

| Option | Description | Selected |
|--------|-------------|:--------:|
| Explicit UNKNOWN_NO_UDM2 Quality State | Return explicit missing quality status (`has_udm2 = False`, fractions as `NaN`/`None`) and apply configurable fallback criteria (e.g. raster data mask) | ✓ |
| Assume Clear / Pass All | Treat missing UDM2 as completely cloud-free observation | |
| Hard Drop / Reject All | Exclude all 12 non-UDM2 scenes from ever being processed | |

**User's choice:** Explicit UNKNOWN_NO_UDM2 Quality State  
**Notes:** Prevents false confidence while preserving 12 legacy composites for downstream evaluation or controlled training.

---

## 4. Multi-Pool Triage & Cloud Pool Preservation

| Option | Description | Selected |
|--------|-------------|:--------:|
| Multi-Pool Routing (Clear, Snow, Cloud-Training, Mixed, Rejected) | Partition patches into specialized functional pools. Crucially preserve cloud-rich patches (`cloud_fraction >= 0.20`) to train cloud detection and suppress false snow predictions | ✓ |
| Binary Filter (Accept Clear / Drop All Clouds) | Drop all patches containing cloud or haze | |
| Unfiltered Ingestion | Feed all patches into training regardless of atmospheric conditions | |

**User's choice:** Multi-Pool Routing  
**Notes:** Preserving cloud patches is scientifically vital so the terrain classifier learns true cloud spectral signatures instead of misclassifying bright pixels as snow.

---

## 5. Quality Policy Architecture

| Option | Description | Selected |
|--------|-------------|:--------:|
| Configurable Pydantic Policy (`UDM2QualityPolicy`) | Thresholds (`min_valid`, `max_cloud`, `max_shadow`, `max_haze`, `snow_candidate_threshold`) encapsulated in a typed, serializable configuration model | ✓ |
| Hardcoded Constant Thresholds | Embed static `0.95` and `0.05` thresholds directly into processing functions | |
| Dynamic Per-Scene Histogram Otsu Thresholding | Dynamically compute acceptance thresholds per scene using reflectance distributions | |

**User's choice:** Configurable Pydantic Policy  
**Notes:** Allows programmatic sensitivity analysis and specialized manifest views without changing code.

---

## 6. Manifest Versioning & Storage Strategy

| Option | Description | Selected |
|--------|-------------|:--------:|
| Non-Destructive Versioning (`patch_manifest_v2.json` / `.csv`) | Store new outputs in `alpine_explorer/data/manifests/` alongside `quality_report_v2.json`, keeping `patch_manifest_v1.csv` intact | ✓ |
| In-Place Overwrite | Overwrite `alpine_explorer/scratch/phase7/patch_manifest_v1.csv` directly | |
| Ephemeral Manifests | Generate patch manifests on-the-fly in memory during dataset loading | |

**User's choice:** Non-Destructive Versioning  
**Notes:** Guarantees reproducibility and maintains historical baseline audit trails.

---

## Downstream Discretion

- Downstream researcher and planner agents decide:
  - Exact JSON breakdown in `quality_report_v2.json` (per-scene summary vs global metrics).
  - Implementation details for vectorized NumPy mask calculations.
  - CLI utility flag structure for standalone quality reporting.

## Deferred Ideas

- Deep-learning atmospheric correction (e.g. 6S model atmospheric radiative transfer) — deferred to academic thesis discussion (Phase 13).
- Automated cloud shadow geometry projection using solar azimuth and elevation — deferred to future post-graduate research.
