# Phase 2: Multi-Scene 4-Band/8-Band Geospatial Data Loader - Context

**Gathered:** 2026-11-20  
**Status:** Ready for planning

<domain>
## Phase Boundary

Phase 2 designs and implements a memory-efficient, reproducible, out-of-core geospatial data-loading subsystem for Alpine Explorer 2.0. Ingesting the canonical scene and strip registries established in Phase 1 (`scenes.json` and `strips.json`), it delivers a PyTorch-compatible `Dataset` and `DataLoader` pipeline supporting both 4-band Dove Classic and 8-band SuperDove PlanetScope imagery. The subsystem reads 224×224 patch windows directly from multi-gigabyte GeoTIFFs via Rasterio without loading full rasters into RAM, applies sensor-verified spectral routing (RGB, RGB+NIR, 8-band multispectral), isolates auxiliary UDM2 quality masks, and maintains strict Windows multiprocessing and 4GB GPU VRAM stability.

</domain>

<decisions>
## Implementation Decisions

### 1. Data Loading & Windows Multiprocessing Safety
- **D-01 (Handle Lifecycle & Multiprocessing):** Implement a worker-local LRU handle cache within the PyTorch Dataset. Rather than opening file handles in `__init__` (which triggers unpicklable handle crashes or Win32 file-locking deadlocks under Windows `spawn` multiprocessing), file handles are lazily instantiated inside worker processes on first read and cached (up to 4 handles per worker process).
- **D-02 (Out-of-Core Windowed Reads):** All patch extractions use `rasterio.windows.Window(col_off, row_off, width=224, height=224)` directly against disk files. Loading full rasters into system memory is strictly forbidden.

### 2. Spectral Compatibility & Channel Routing
- **D-03 (Sensor-Explicit Channel Mapping):** Support three configurable input representation modes (`"rgb"`, `"rgb_nir"`, `"multispectral"`) governed by explicit sensor metadata from Phase 1 (`SceneRecord.sensor_model` and `StripRecord`):
  - **Dove Classic (4-band):** RGB mapped to `(B3, B2, B1)` (Red, Green, Blue); NIR mapped to `B4`. Mode `"multispectral"` is rejected or raises a clear exception if requested on 4-band rasters.
  - **SuperDove (8-band):** RGB mapped to `(B6, B4, B2)` (Red, Green II, Blue); NIR mapped to `B8`; `"multispectral"` maps all 8 channels `(B1..B8)`.
  - Sensor identity is never inferred solely from band counts; it must match registered provenance.
- **D-04 (Reflectance Normalization):** Raw 16-bit digital number (DN) surface reflectance is scaled to float32 in $[0.0, 1.0]$ via $x_{\text{norm}} = \text{clip}(x, 0, 10000) / 10000.0$. Preserves native spectral ratios without lossy byte truncation.

### 3. Patch Extraction & Manifest Clamping
- **D-05 (Strict Boundary Clamping):** Patch coordinate windows must reside fully within valid raster extents $(0 \le x \le W-224, 0 \le y \le H-224)$. Patches extending outside raster margins are clamped or filtered at manifest definition time rather than introducing synthetic reflection or edge-padding artifacts.
- **D-06 (Structured Item Contract):** `__getitem__` returns a standardized dictionary:
  ```python
  {
      "pixel_values": torch.FloatTensor(C, 224, 224),  # C in {3, 4, 8}
      "udm2": Optional[torch.ByteTensor(8, 224, 224)],  # None if missing
      "metadata": {
          "patch_id": str,
          "scene_id": str,
          "city": str,
          "acquisition_date": Optional[str],
          "crs": str,
          "bounds": Tuple[float, float, float, float],  # (left, bottom, right, top)
          "transform": Tuple[float, float, float, float, float, float],
          "valid_pixel_ratio": float,
          "sensor_model": str,
      }
  }
  ```

### 4. UDM2 Usability & Quality Isolation
- **D-07 (Strict Quality Isolation):** UDM2 masks are loaded as auxiliary metadata tensors only (`udm2` field in output dictionary). Under no circumstances are raw UDM2 channels concatenated into model `pixel_values`.
- **D-08 (Alignment Verification & Missing Mask Support):** UDM2 reading is guarded by geometric alignment checks against the scene raster. If a composite scene lacks UDM2 (e.g. 12 of the 17 legacy composites), the loader cleanly outputs `udm2: None` without failing.

### 5. Memory Management & Hardware Constraints
- **D-09 (4GB VRAM & RAM Bounding):** The data loader defaults to `num_workers=2` (or 0 for synchronous debugging) with `prefetch_factor=2` and `pin_memory=True` (when CUDA is available). Bounded memory throughput must be verified via automated memory profiling benchmarks ($< 1.0\text{ GB}$ system RAM overhead during continuous batch streaming).

### 6. Scientific Integrity & Asset Preservation
- **D-10 (Read-Only Brownfield Protection):** Phase 6.4 model checkpoints (`scratch/phase6_4/checkpoints_b/best_model.pt`), frozen human review labels (`human_review_v2_frozen.csv`, SHA256 `F63E0BCB028D291B690A5D2B5CB8001312ECC4233C0F9298FBAFF899BCCA65BF`), and original GeoTIFFs remain read-only and unmodified. No dataset splits are assigned, and no model training is performed during Phase 2.

### Downstream Agent Discretion
- Downstream researcher and planner agents have discretion regarding the specific internal caching data structure (e.g. `collections.OrderedDict` vs standard dictionary with LRU eviction) and the exact batch collation helper implementation (`collate_fn`).

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Dataset Registry & Provenance (Phase 1 Deliverables)
- `alpine_explorer/core/dataset_registry.py` — Canonical Pydantic schemas, path resolution, and header inspection utilities.
- `alpine_explorer/data/registry/scenes.json` — 17 verified composite scenes with sensor models, dimensions, CRS, bounds, and duplicate flags.
- `alpine_explorer/data/registry/strips.json` — 9 verified SuperDove strips with matching 8-band UDM2 usability masks.

### Historical Prototypes & Brownfield Loaders
- `alpine_explorer/core/tif_loader.py` — Legacy Rasterio loader with windowed reading and spectral indices logic.
- `alpine_explorer/core/satellite_data.py` — Brownfield data pipeline interface.
- `alpine_explorer/scratch/phase7/patch_manifest_v1.csv` — Prototype patch manifest (13,834 patches) defining coordinates, candidate types, and quality flags.

### Project Standards & Requirements
- `.planning/PROJECT.md` — Core value, hardware constraints (RTX 3050 Laptop 4GB VRAM), and brownfield rules.
- `.planning/REQUIREMENTS.md` — Requirements LOAD-01, LOAD-02, and LOAD-03.
- `.planning/ROADMAP.md` — Major project roadmap and Phase 2 scope definition.

</canonical_refs>
