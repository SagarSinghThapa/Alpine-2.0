# Phase 1: Satellite Registry and Acquisition Provenance - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.  
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-20  
**Phase:** 1-satellite-registry-and-acquisition-provenance  
**Areas discussed:** Registry Architecture & Persistence, Duplicate Scene Policy, Data Path Portability, Integrity Verification Workflow

---

## Registry Architecture & Persistence

| Option | Description | Selected |
|--------|-------------|:--------:|
| Pydantic v2 Models + Versioned JSON & CSV Export | Strongly-typed validation, immutable models, and human-readable JSON/CSV files in data/registry/ for direct ingestion by downstream PyTorch and Pandas pipelines | ✓ |
| Python dataclasses + JSON Only | Standard library dataclasses with manual dictionary serialization and a single scenes.json file | |
| SQLite Relational Database | Store scene records in a local SQLite file with spatial bounding box indexing and SQL query interface | |

**User's choice:** Pydantic v2 Models + Versioned JSON & CSV Export  
**Notes:** Provides schema validation and serialization compatibility for downstream data loader and split phases.

---

## Duplicate Scene Policy

| Option | Description | Selected |
|--------|-------------|:--------:|
| Distinct Registry Entries with Duplicate Flags | Register both March and April files for auditability, but mark April as `is_duplicate: true`, `duplicate_of: 'manali_mar26_composite.tif'`, and flag it as excluded from downstream training/validation patch extraction | ✓ |
| Single Canonical Entry with Aliasing | Register only March as the canonical scene record and store April as an alias pointer (`aliases: ['manali_apr26_composite.tif']`), ensuring downstream loaders never see duplicate scene IDs | |
| Prune and Exclude Completely | Drop the duplicate April file from the registry entirely and record it in an exclusion blacklist with rationale | |

**User's choice:** Distinct Registry Entries with Duplicate Flags  
**Notes:** Complete auditability preserved while preventing duplicate data leakage in patch extraction.

---

## Data Path Portability

| Option | Description | Selected |
|--------|-------------|:--------:|
| Configurable Base Path + Relative Storage | Store normalized relative paths (e.g. `satellite_data/manali/...`) in the registry, resolved at runtime via a configurable `ALPINE_DATA_DIR` environment variable defaulting to `alpine_explorer/satellite_data` | ✓ |
| Strict Repo-Relative Paths | Hardcode paths relative to the project root directory (`alpine_explorer/satellite_data/...`), requiring all datasets to remain strictly within the workspace tree | |
| Dual Mode (Local Workspace + External Archive Mapping) | Store both repo-relative active path and optional external archive provenance URI (e.g. `D:\satellite data\Manali_10...zip`) for original raw source tracing | |

**User's choice:** Configurable Base Path + Relative Storage  
**Notes:** Enables seamless switching between local workspace and external storage mounts.

---

## Integrity Verification Workflow

| Option | Description | Selected |
|--------|-------------|:--------:|
| Fast Header Check on Load + Standalone Deep Hash Verification CLI | Check file existence, CRS, dimensions, and band count rapidly on import via Rasterio headers (<0.1s), while providing a dedicated CLI flag (`--verify-hashes`) and automated pytest suite for thorough cryptographic SHA256 verification | ✓ |
| Strict Full Hash Verification on Every Load | Compute and verify SHA256 hashes of all multi-GB GeoTIFFs every time the registry module is loaded, guaranteeing zero silent tampering at the cost of 15–30s startup latency | |
| Precomputed Verification Report | Verify all files once during phase delivery and store a signed `hash_audit.json` report, disabling runtime checks during standard execution | |

**User's choice:** Fast Header Check on Load + Standalone Deep Hash Verification CLI  
**Notes:** Fast import latency (<0.1s) for standard runs paired with rigorous SHA256 cryptographic regression tests in CI.

---

## Downstream Discretion

- Downstream researcher and planner agents decide internal bounding box calculation helper signatures and log formatting.

## Deferred Ideas

- None.
