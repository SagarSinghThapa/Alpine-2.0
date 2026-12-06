# Phase 2: Multi-Scene 4-Band/8-Band Geospatial Data Loader - Research

**Researched:** 2026-11-20  
**Domain:** Remote Sensing Data Engineering, Out-of-Core Windowed IO, PyTorch Dataset Architecture, Windows Multiprocessing Safety  
**Confidence:** HIGH  

---

<user_constraints>
## User Constraints & Architectural Directives (from 02-CONTEXT.md)

### Locked Architectural Decisions (02-CONTEXT.md)
- **D-01 (Handle Lifecycle & Multiprocessing):** Worker-local LRU handle cache within PyTorch Dataset. Lazily open and cache up to 4 `rasterio` handles per worker process, avoiding pickling errors and Windows `spawn` file-locking deadlocks.
- **D-02 (Out-of-Core Windowed Reads):** Patch extractions use `rasterio.windows.Window(col_off, row_off, 224, 224)` directly against disk files. Loading full rasters into system memory is strictly forbidden.
- **D-03 (Sensor-Explicit Channel Mapping):** Three configurable input representation modes (`"rgb"`, `"rgb_nir"`, `"multispectral"`) routed by verified sensor metadata from Phase 1 (`SceneRecord.sensor_model` and `StripRecord`):
  - **Dove Classic (4-band):** RGB mapped to `(B3, B2, B1)` (Red, Green, Blue); NIR to `B4`. Mode `"multispectral"` is rejected on 4-band rasters.
  - **SuperDove (8-band):** RGB mapped to `(B6, B4, B2)` (Red, Green II, Blue); NIR to `B8`; `"multispectral"` maps all 8 channels `(B1..B8)`.
  - Sensor identity is never inferred solely from band counts; it must match registered provenance.
- **D-04 (Reflectance Normalization):** Raw 16-bit DN surface reflectance scaled to float32 in $[0.0, 1.0]$ via $x_{\text{norm}} = \text{clip}(x, 0, 10000) / 10000.0$. Preserves native spectral ratios without lossy byte truncation.
- **D-05 (Strict Boundary Clamping):** Patch windows must reside fully within valid raster extents $(0 \le x \le W-224, 0 \le y \le H-224)$. No synthetic reflection or edge padding artifacts. Marginal patches provide `valid_pixel_ratio` in metadata.
- **D-06 (Structured Item Contract):** `__getitem__` returns a standardized dictionary:
  `{"pixel_values": Tensor(C, 224, 224), "udm2": Optional[Tensor(8, 224, 224)], "metadata": dict(...)}`.
- **D-07 (Strict Quality Isolation):** UDM2 masks are auxiliary metadata tensors only; never fed directly into neural model inputs.
- **D-08 (Alignment Verification & Missing Mask Support):** UDM2 reading is guarded by geometric alignment checks against the scene raster. If absent, outputs `udm2: None` cleanly.
- **D-09 (4GB VRAM & RAM Bounding):** Default `num_workers=2` (or 0 for synchronous debugging), `prefetch_factor=2`, and `pin_memory=True` with automated profiling verifying $< 1.0\text{ GB}$ system RAM overhead during continuous batch streaming.
- **D-10 (Read-Only Brownfield Protection):** Checkpoints, frozen labels, and original GeoTIFFs remain untouched. No automated splits or training in this phase.

</user_constraints>

---

## 1. Sensor Spectral Architecture & Band Indexing

### PlanetScope Sensor Comparison

| Sensor Generation | Registered Scenes | Count | Raw Bands | RGB Band Index (1-based) | NIR Band Index (1-based) | Multispectral Mode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Dove Classic (PS2 / PS2.SD)** | Manali Jan, Jun, Sep, Oct, Nov, Dec 2026 | 6 | 4 | **B3, B2, B1** (Red, Green, Blue) | **B4** | ❌ Raises `ValueError` |
| **SuperDove (PSB.SD)** | Darjeeling (2), Manali Feb, Mar, Apr, Aug (4), Munsyari (3), Ooty (2), Strips (9) | 20 | 8 | **B6, B4, B2** (Red, Green II, Blue) | **B8** | ✅ **B1..B8** |

### Detailed SuperDove 8-Band Specification

1. **Band 1 (Coastal Blue):** 431 – 452 nm (atmospheric correction, coastal/aerosol studies)
2. **Band 2 (Blue):** 465 – 515 nm (standard blue reflectance)
3. **Band 3 (Green I):** 513 – 549 nm (chlorophyll absorption onset)
4. **Band 4 (Green II):** 547 – 583 nm (standard visual green peak, used for true-color RGB)
5. **Band 5 (Yellow):** 600 – 620 nm (vegetation stress and iron oxides)
6. **Band 6 (Red):** 650 – 680 nm (standard chlorophyll absorption red peak)
7. **Band 7 (RedEdge):** 697 – 713 nm (steep vegetation reflectance slope)
8. **Band 8 (NIR):** 845 – 885 nm (near-infrared plateau, snow/water differentiation)

### Critical Engineering Safeguard:
In Rasterio, band indexes are **1-based**:
- Dove Classic RGB: `src.read(indexes=[3, 2, 1], window=w)`
- SuperDove RGB: `src.read(indexes=[6, 4, 2], window=w)`
- SuperDove RGB+NIR: `src.read(indexes=[6, 4, 2, 8], window=w)`
- SuperDove 8-band: `src.read(indexes=list(range(1, 9)), window=w)`

---

## 2. Windowed Patch Extraction & Coordinate Geospatial Mathematics

### Window Definition & Clamping

Given top-left corner coordinates $(x, y)$ in pixel space:
$$\text{col\_off} = x, \quad \text{row\_off} = y, \quad \text{width} = 224, \quad \text{height} = 224$$

To strictly prevent out-of-bounds reads and padding artifacts:
$$\text{assert } 0 \le x \le W - 224, \quad 0 \le y \le H - 224$$

### Georeferenced Coordinates Derivation

For each extracted window, the exact spatial bounds and affine transform in the native UTM CRS are computed without floating-point drift:
```python
patch_transform = rasterio.windows.transform(window, src.transform)
patch_bounds = rasterio.windows.bounds(window, src.transform)
# patch_bounds returns (left, bottom, right, top) in native CRS coordinates
```

### Valid Pixel Ratio

Surface Reflectance assets use `0` as the unharvested/NoData value.
The valid pixel ratio is computed as:
$$\text{valid\_pixel\_ratio} = \frac{\sum_{i=1}^{H}\sum_{j=1}^{W} \mathbb{I}(\text{pixel}_{i,j} > 0)}{H \times W}$$
This allows downstream filtering (Phase 3 & 5) to discard marginal black borders without needing artificial padding.

---

## 3. Windows Multiprocessing & LRU Handle Cache Architecture

### The Windows `spawn` Problem
On Linux/macOS, `fork` duplicates process memory including C-extension descriptors.
On Windows, PyTorch `DataLoader` with `num_workers > 0` must use `spawn`, which pickles the `Dataset` instance.
- **Problem:** `rasterio._io.DatasetReaderBase` objects **cannot be pickled**. Attempting to store an open `rasterio.open()` handle in `__init__` causes `TypeError: cannot pickle 'rasterio._io.DatasetReaderBase' object`.
- **Secondary Problem:** Opening and closing `rasterio.open()` on every 224×224 patch incurs ~10–15 ms per patch in Windows filesystem overhead, collapsing loading throughput to <50 patches/sec.
- **Third Problem:** Child processes re-import `__main__`. Datasets tested in `python -c` fail with `AttributeError`. The `Dataset` class must reside in an importable module.

### Solution: Worker-Local LRU Handle Cache
1. In `Dataset.__init__`, store only serializable primitives: strings, integers, and paths. Do **not** create any rasterio handles.
2. Maintain an internal `_handles: Optional[collections.OrderedDict]` attribute initialized to `None`.
3. In `Dataset.__getitem__`, if `self._handles is None`, initialize it as a fresh `OrderedDict()`.
4. When accessing a scene raster:
   - If path is in `self._handles`, move it to the end (LRU hit).
   - If path is not in `self._handles`, check if `len(self._handles) >= max_handles` (default 4). If full, pop the oldest item and call `old_handle.close()`.
   - Open new handle with `rasterio.open(path)` and cache it.
5. Provide a deterministic `close()` method and `__del__` that iterates through all open handles and closes them cleanly, preventing Python 3.13 Windows `sys.excepthook` shutdown warnings.

---

## 4. Custom Batch Collation & Missing Mask Handling

### The Collate Problem
In standard PyTorch, `default_collate` expects every sample in a batch to have matching tensor shapes and types.
When batching across scenes:
- Strips and some scenes (Manali Mar/Apr, Oct, Munsyari Jan/May) have an 8-band UDM2 mask (`torch.ByteTensor(8, 224, 224)`).
- Other scenes (e.g. Darjeeling, Ooty, Manali Jan) have **no UDM2 mask** (`udm2 is None`).
- Passing `None` to `default_collate` raises `TypeError: batch must contain tensors, numbers, dicts or lists; found NoneType`.

### Solution: `geospatial_collate_fn`
The custom collator unpacks the structured dictionary:
1. `pixel_values`: Stacked into `(B, C, 224, 224)` float32 tensor.
2. `udm2`:
   - If **all** items in batch have UDM2: Stacked into `(B, 8, 224, 224)` uint8 tensor.
   - If **none** have UDM2: Returns `None`.
   - If **some** have UDM2 (mixed batch): Creates a zero-filled `(B, 8, 224, 224)` uint8 tensor, populates valid slices, and provides a boolean mask `has_udm2: torch.BoolTensor(B)`.
3. `metadata`: Collated as a dictionary of lists:
   `{"patch_id": list[str], "scene_id": list[str], "city": list[str], "bounds": list[tuple], ...}`.

---

## 5. Hardware Constraints & Memory Profiling

### Target System Specs
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM)
- RAM: 16 GB shared system RAM
- OS: Windows 11 64-bit

### Memory Footprint Analysis
- Single 224×224 patch (8 bands float32): $8 \times 224 \times 224 \times 4\text{ bytes} \approx 1.6\text{ MB}$.
- Single UDM2 mask (8 bands uint8): $8 \times 224 \times 224 \times 1\text{ byte} \approx 0.4\text{ MB}$.
- Batch of 16 patches: $\approx 32\text{ MB}$.
- Worker process memory: ~75 MB base Python process + ~20 MB GDAL cache (with 4 open handles).
- With `num_workers=2`, total background worker memory $\approx 190\text{ MB}$.
- Total memory overhead during continuous batch streaming is comfortably $\mathbf{< 350\text{ MB}}$, well below the 1.0 GB ceiling.

---

## 6. Implementation Architecture Plan

Phase 2 implementation splits cleanly into two dependency-ordered execution waves:

### Wave 1: Core Dataset & Multi-Band Loader (`02-01-PLAN.md`)
- `alpine_explorer/core/geospatial_loader.py`:
  - `SpectralMode` Enum (`RGB`, `RGB_NIR`, `MULTISPECTRAL`).
  - `WorkerHandleCache`: LRU cache holding up to 4 open `rasterio.DatasetReader` handles with explicit eviction and closure.
  - `GeospatialPatchDataset(torch.utils.data.Dataset)`:
    - Loads canonical registry from Phase 1.
    - Resolves band mappings strictly by sensor model.
    - Performs windowed reads with `rasterio.windows.Window`.
    - Normalizes reflectance $[0..10000] \to [0.0..1.0]$.
    - Extracts georeferenced coordinates and affine transforms.
    - Extracts optional UDM2 mask with alignment verification.
  - `geospatial_collate_fn`: Custom collation handling mixed/missing UDM2 masks.

### Wave 2: Multiprocessing Validation, Benchmarking & Tests (`02-02-PLAN.md`)
- `benchmarks/benchmark_dataloader.py`:
  - Profiles memory RSS over 1,000 patch reads.
  - Measures throughput in patches/sec under `num_workers=0` and `num_workers=2`.
  - Asserts $< 1.0\text{ GB}$ memory consumption.
- `tests/test_geospatial_loader.py`:
  - Test 4-band vs 8-band spectral routing.
  - Test reflectance scaling and NoData calculation.
  - Test coordinate preservation against GeoTIFF transform.
  - Test UDM2 alignment and missing-mask behavior.
  - Test Windows `DataLoader` multiprocessing with `num_workers=2`.
  - Test LRU handle cache eviction and deterministic cleanup.
  - Test preservation of Phase 6.4 checkpoints and frozen human labels.
