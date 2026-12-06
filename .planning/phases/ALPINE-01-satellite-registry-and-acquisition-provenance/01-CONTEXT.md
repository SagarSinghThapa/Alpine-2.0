# Phase 1: Satellite Registry and Acquisition Provenance - Context

**Gathered:** 2026-11-20  
**Status:** Ready for planning

<domain>
## Phase Boundary

Phase 1 establishes the canonical metadata registry and provenance tracking subsystem for all multispectral satellite imagery in Alpine Explorer 2.0. This includes 17 historical GeoTIFF composites (4-band and 8-band across Manali, Munsyari, Darjeeling, and Ooty) and 9 PlanetScope 8-band SuperDove strips with matching UDM2 usability masks (Jan, Feb, May 2026). It delivers strongly-typed Pydantic schemas, cryptographic SHA256 integrity audits, explicit duplicate scene tracking (Manali March vs April), and an automated verification test suite.

</domain>

<decisions>
## Implementation Decisions

### Registry Architecture & Persistence
- **D-01:** Implement registry models using Pydantic v2 data models with immutable properties (`frozen=True`) to represent individual scene and strip assets. Serialize and persist the registry to versioned human-readable files in `alpine_explorer/data/registry/scenes.json` and `alpine_explorer/data/registry/strips.json` (with corresponding CSV mirrors) for direct ingestion by downstream PyTorch and Pandas pipelines. — **Reversibility:** costly — Downstream data loaders (Phase 2), UDM2 processors (Phase 3), and split managers (Phase 5) will directly couple to these schema definitions.

### Duplicate Scene Policy
- **D-02:** Register both `manali_mar26_composite.tif` and `manali_apr26_composite.tif` as distinct scene entries in the registry for complete auditability, but explicitly set `is_duplicate: true` and `duplicate_of: "manali_mar26_composite.tif"` on the April record. The registry schema must enforce that duplicate-flagged scenes are automatically excluded by default from downstream patch extraction and training/evaluation datasets to eliminate data leakage. — **Reversibility:** costly — Changes the patch candidate population and downstream training manifests.

### Data Path Portability
- **D-03:** Store normalized relative paths (e.g. `satellite_data/manali/2026/03_mar/manali_mar26_composite.tif`) within the persistent JSON/CSV registries. Provide a path resolver utility in `core/dataset_registry.py` that dynamically resolves absolute paths using an `ALPINE_DATA_DIR` environment variable (defaulting to the local repository directory `alpine_explorer/satellite_data`). This ensures full portability across local workstations, external high-capacity drives (e.g. `D:\satellite data`), and containerized cloud environments. — **Reversibility:** reversible — Standard path resolution pattern.

### Integrity Verification Workflow
- **D-04:** Implement a two-tiered verification strategy:
  1. **Runtime Lightweight Header Verification:** Upon module import or registry query, verify file existence, band count (4 or 8), pixel dimensions, affine transform, and CRS using fast Rasterio header inspection (<0.1s total overhead).
  2. **Standalone Deep Cryptographic Verification CLI:** Provide a dedicated CLI command (`python -m alpine_explorer.core.dataset_registry --verify-hashes`) and an automated pytest test suite (`tests/test_dataset_registry.py`) that computes and compares full SHA256 hashes against canonical fingerprints. — **Reversibility:** reversible — Balances high developer iteration speed with strict cryptographic CI guarantees.

### Downstream Agent Discretion
- Downstream researcher and planner agents have discretion regarding the internal helper method signatures for bounding box coordinate calculations (UTM to Lat/Lon bounds) and the exact formatting of logging outputs.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Historical Provenance & Prototype Registries
- `alpine_explorer/scratch/phase7/scene_registry.csv` — Initial prototype scene catalog for 17 legacy composites with SHA256 hashes and coordinates.
- `alpine_explorer/scratch/phase7/strip_registry.csv` — Prototype strip catalog for the 9 SuperDove strips (8547043, 8547147, 8547355, 8618270, 8618272, 8618452, 8618816, 8808917, 8808946).
- `alpine_explorer/scratch/phase7/audit_planet_archives.py` — Archive inspection script establishing the extraction provenance from original PlanetScope zip archives.

### Project Architecture & Requirements
- `.planning/PROJECT.md` — Core value, brownfield preservation constraints, and technical stack specifications.
- `.planning/REQUIREMENTS.md` — Requirements REG-01, REG-02, and REG-03 defining acceptance boundaries for Phase 1.
- `.planning/ROADMAP.md` — Complete 14-phase roadmap and Phase 1 objectives.

</canonical_refs>
