# Phase 2: Multi-Scene 4-Band/8-Band Geospatial Data Loader - Discussion Log

**Date:** 2026-11-20  
**Participants:** Lead AI/ML Geospatial Engineer (User), Antigravity (Assistant)

---

## Areas Discussed & Decisions Captured

### 1. Data Loading & Windows Multiprocessing Safety
- **Question:** How should Rasterio file handles and worker lifecycles be managed under Windows PyTorch DataLoader multiprocessing?
- **Options Considered:**
  1. *(Selected)* Worker-local LRU handle cache: lazily open and cache up to 4 `rasterio` handles per DataLoader worker process in `worker_init_fn` / `__getitem__`, eliminating pickling errors and minimizing repeated open/close latency.
  2. Strict context manager per read: call `with rasterio.open(...)` on every patch read, guaranteeing zero dangling handles at the cost of slight Windows I/O latency.
  3. Pre-opened single-process loader: restrict DataLoader to `num_workers=0` on Windows by default.
- **Decision:** Locked **Option 1 (Worker-local LRU handle cache)**.
- **Rationale:** Windows PyTorch multiprocessing uses `spawn`, causing crash on pickled C-extension handles if opened in the main process. Worker-local caching eliminates this while preventing file I/O thrashing.
- **Reversibility:** Costly — Governs dataset worker initialization and handle management.

### 2. Dataset Item Output Contract
- **Question:** What should be the exact item contract returned by `__getitem__` from the `GeospatialPatchDataset`?
- **Options Considered:**
  1. *(Selected)* Structured dictionary contract: return `{'pixel_values': Tensor(C, 224, 224), 'udm2': Optional[Tensor(8, 224, 224)], 'metadata': dict(scene_id, patch_id, coords, crs, transform, date, valid_ratio)}`.
  2. Tuple contract with auxiliary dict: return `(pixel_values, udm2_or_none, metadata_dict)`.
  3. Channel-stacked contract: return a single tensor with all available channels.
- **Decision:** Locked **Option 1 (Structured dictionary contract)**.
- **Rationale:** Strongly isolates neural input tensor `pixel_values` from auxiliary quality masks `udm2` and metadata. Prevents accidental UDM2 leakage into model backbones.
- **Reversibility:** Reversible — Cleanly unpackable in PyTorch training and evaluation loops.

### 3. Out-of-Bounds & Margin Clamping
- **Question:** How should out-of-bounds raster margins and NoData pixels be handled during windowed patch reads?
- **Options Considered:**
  1. *(Selected)* Strict manifest boundary clamping: patch windows must reside fully within raster extents, and any partial border or NoData patches provide a `valid_pixel_ratio` in metadata without synthetic padding artifacts.
  2. Zero-padding with explicit valid mask: pad out-of-boundary patches with 0s and supply an explicit `(224, 224)` boolean validity mask.
  3. Reflection/edge padding: mirror marginal pixels to fill incomplete 224x224 windows.
- **Decision:** Locked **Option 1 (Strict manifest boundary clamping)**.
- **Rationale:** Prevents artificial spectral edge discontinuities and reflection artifacts from corrupting remote sensing classification.
- **Reversibility:** Costly — Determines valid patch space in manifest generators.

### 4. Sensor-Explicit Spectral Channel Routing
- **Question:** How should the dataset handle sensor-verified spectral channel routing between 4-band Dove Classic and 8-band SuperDove?
- **Options Considered:**
  1. *(Selected)* Sensor-explicit routing enum: require a `Mode` parameter (`'rgb'`, `'rgb_nir'`, `'multispectral'`) with strict sensor-aware channel mapping (Dove Classic 4-band: B3,B2,B1 for RGB, B4 for NIR; SuperDove 8-band: B6,B4,B2 for RGB, B8 for NIR).
  2. Auto-adaptive channel slicing: inspect band count and automatically map the first 3 bands to RGB.
  3. Dual-tensor output: always extract all available raw sensor bands and provide a runtime transform callable.
- **Decision:** Locked **Option 1 (Sensor-explicit routing enum)**.
- **Rationale:** PlanetScope sensor generations have different spectral band orders (B1 in 4-band is Blue, while B1 in 8-band is Coastal Blue). Explicit mapping prevents wrong-band channel confusion.
- **Reversibility:** Costly — Deeply couples dataset outputs to Swin Transformer input stages.

---

## Deferred Ideas (Out of Scope for Phase 2)
- Multi-scale patch pyramid generation (e.g. 112×112, 448×448) — deferred to Phase 6 model experimentation.
- Automated spatial buffer graph partitioning — deferred to Phase 5.
- Online data augmentations (flips, rotations, color jitter) — deferred to Phase 7 GPU training.
