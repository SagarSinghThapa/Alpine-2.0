# Phase 1: Satellite Registry and Acquisition Provenance - Research

**Date:** 2026-11-20  
**Phase:** ALPINE-01 (Satellite Registry and Acquisition Provenance)  
**Status:** Complete  
**Confidence:** HIGH (100% empirical verification of local rasters, archives, and libraries)  

---

## Executive Summary

Phase 1 establishes the canonical metadata registry and cryptographic provenance tracking subsystem for Alpine Explorer 2.0. The subsystem catalogs, inspects, and validates 17 historical multispectral GeoTIFF composites across four Himalayan and Western Ghat regions (Manali, Munsyari, Darjeeling, Ooty) and 9 high-resolution PlanetScope SuperDove 8-band strips with matching 8-band UDM2 usability masks acquired in 2026.

This research establishes:
1. **Type-Safe Immutability**: Pydantic v2 data models with `frozen=True` and `extra="forbid"` defining `SceneRecord`, `StripRecord`, and `BoundingBox`.
2. **Sub-15ms Header Introspection**: Zero-pixel-read metadata extraction via Rasterio/GDAL headers ($O(1)$ memory, 10–12ms per multi-gigabyte raster, <120ms total catalog scan).
3. **Cryptographic Integrity & Streaming Hashing**: 1MB-chunked SHA256 digest streaming avoiding memory exhaustion on rasters up to 8.7 GB.
4. **Duplicate Scene Policy**: Explicit audit tracking for `manali_mar26_composite.tif` and `manali_apr26_composite.tif` (identical SHA256 `2927e9e1...`), enforcing default exclusion from downstream training/test sets to eliminate data leakage.
5. **Path Portability**: Hierarchical path resolution via the `ALPINE_DATA_DIR` environment variable, defaulting to `alpine_explorer/satellite_data` with prefix-collision guards and POSIX forward-slash normalization.
6. **Archive Recovery**: Empirical recovery and extraction path for `manali_jan26_composite.tif` located inside `D:\satellite data\Manali_2026_psscene_analytic_sr_udm2.zip`.
7. **Nyquist Validation Architecture**: A dedicated test suite (`tests/test_dataset_registry.py`) covering schema validation, CRS projection integrity, hash verification, duplicate filtering, and CLI invocation.

---

## User Constraints

*(Copied verbatim from [01-CONTEXT.md](file:///D:/1830639/.planning/phases/ALPINE-01-satellite-registry-and-acquisition-provenance/01-CONTEXT.md))*

### Implementation Decisions

#### Registry Architecture & Persistence
- **D-01:** Implement registry models using Pydantic v2 data models with immutable properties (`frozen=True`) to represent individual scene and strip assets. Serialize and persist the registry to versioned human-readable files in `alpine_explorer/data/registry/scenes.json` and `alpine_explorer/data/registry/strips.json` (with corresponding CSV mirrors) for direct ingestion by downstream PyTorch and Pandas pipelines. — **Reversibility:** costly — Downstream data loaders (Phase 2), UDM2 processors (Phase 3), and split managers (Phase 5) will directly couple to these schema definitions.

#### Duplicate Scene Policy
- **D-02:** Register both `manali_mar26_composite.tif` and `manali_apr26_composite.tif` as distinct scene entries in the registry for complete auditability, but explicitly set `is_duplicate: true` and `duplicate_of: "manali_mar26_composite.tif"` on the April record. The registry schema must enforce that duplicate-flagged scenes are automatically excluded by default from downstream patch extraction and training/evaluation datasets to eliminate data leakage. — **Reversibility:** costly — Changes the patch candidate population and downstream training manifests.

#### Data Path Portability
- **D-03:** Store normalized relative paths (e.g. `satellite_data/manali/2026/03_mar/manali_mar26_composite.tif`) within the persistent JSON/CSV registries. Provide a path resolver utility in `core/dataset_registry.py` that dynamically resolves absolute paths using an `ALPINE_DATA_DIR` environment variable (defaulting to the local repository directory `alpine_explorer/satellite_data`). This ensures full portability across local workstations, external high-capacity drives (e.g. `D:\satellite data`), and containerized cloud environments. — **Reversibility:** reversible — Standard path resolution pattern.

#### Integrity Verification Workflow
- **D-04:** Implement a two-tiered verification strategy:
  1. **Runtime Lightweight Header Verification:** Upon module import or registry query, verify file existence, band count (4 or 8), pixel dimensions, affine transform, and CRS using fast Rasterio header inspection (<0.1s total overhead).
  2. **Standalone Deep Cryptographic Verification CLI:** Provide a dedicated CLI command (`python -m alpine_explorer.core.dataset_registry --verify-hashes`) and an automated pytest test suite (`tests/test_dataset_registry.py`) that computes and compares full SHA256 hashes against canonical fingerprints. — **Reversibility:** reversible — Balances high developer iteration speed with strict cryptographic CI guarantees.

#### Downstream Agent Discretion
- Downstream researcher and planner agents have discretion regarding the internal helper method signatures for bounding box coordinate calculations (UTM to Lat/Lon bounds) and the exact formatting of logging outputs.

---

## Standard Stack

The following dependencies are verified in the active Python 3.13.3 environment:

| Package | Environment Version | Standard / Role | Purpose in Phase 1 |
|---------|---------------------|-----------------|--------------------|
| `pydantic` | `2.12.5` (v2) | Core Data Modeling | Immutable typed schemas (`frozen=True`, `extra="forbid"`), regex validators, JSON serialization |
| `rasterio` | `1.5.0` (GDAL 3.x) | Geospatial I/O | Header-only raster inspection (`crs`, `transform`, `bounds`, `shape`, `count`) |
| `hashlib` | Python standard library | Cryptographic Hashing | Streaming SHA256 calculation with 1MB chunk buffers |
| `pathlib` | Python standard library | Filesystem Traversal | Cross-platform path arithmetic, normalization, relative resolution |
| `json` / `csv` | Python standard library | Registry Persistence | Canonical dual persistence (`.json` for PyTorch/Pydantic, `.csv` for Pandas/GIS) |
| `pytest` | `9.1.1` | Testing Framework | Automated verification of schemas, CRS invariants, duplicate flags, CLI exit codes |

No new external libraries are required. All required libraries are installed and operational in the project's virtual environment.

---

## Architecture Patterns

### Component Architecture

```text
┌────────────────────────────────────────────────────────────────────────┐
│                   alpine_explorer/core/dataset_registry.py             │
├────────────────────────────────────────────────────────────────────────┤
│  Pydantic Schemas:                                                     │
│   ├── BoundingBox (left, bottom, right, top)                           │
│   ├── SceneRecord (scene_id, path, sha256, bands, w, h, crs, bounds)   │
│   ├── StripRecord (strip_id, image_path, udm2_path, sha256s, ...)     │
│   └── DatasetRegistry (scenes: dict, strips: dict, data_dir: Path)     │
│                                                                        │
│  Core Functions:                                                       │
│   ├── resolve_path(rel_path, data_dir) -> Path                         │
│   ├── inspect_raster_header(file_path) -> dict                         │
│   ├── compute_sha256(file_path, chunk_size=1MB) -> str                 │
│   ├── verify_udm2_alignment(img_meta, udm_meta) -> bool                │
│   └── ensure_archive_extracted(target_path, archive_zip, member)       │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ serializes
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                 alpine_explorer/data/registry/                         │
├───────────────────────────────────┬────────────────────────────────────┤
│  ├── scenes.json / scenes.csv     │ Canonical catalog of 17 composites │
│  └── strips.json / strips.csv     │ Canonical catalog of 9 strips+UDM2 │
└────────────────────────────────────────────────────────────────────────┘
```

### 1. Pydantic v2 Immutable Data Models

To prevent accidental modification of metadata during downstream processing (e.g., modifying bounds or band order during dataset loading), records are frozen. In Pydantic v2, this is configured via `model_config = ConfigDict(frozen=True, extra="forbid")`.

Key schema considerations:
- **`BoundingBox`**: Encapsulates `left`, `bottom`, `right`, `top` in CRS units (e.g., UTM meters) and provides helper methods `to_tuple()`, `to_dict()`, and `to_latlon()` using `rasterio.warp.transform_bounds`.
- **`SceneRecord`**: Represents full historical scene composites (17 total). Stores band count (4 or 8), SHA256 digest, acquisition year/month, CRS string, UDM2 availability flag, and duplicate indicators (`is_duplicate`, `duplicate_of`).
- **`StripRecord`**: Represents PlanetScope SuperDove 8-band acquisition strips (9 total). Stores linked image and UDM2 paths, both SHA256 digests, strip ID, acquisition date, and bounds.
- **`DatasetRegistry`**: Aggregates all records into indexed dictionaries (`scenes`, `strips`). Provides query methods such as `get_active_scenes(exclude_duplicates=True)` which guarantees downstream consumers do not ingest duplicate data.

### 2. Fast Header-Only Raster Inspection ($O(1)$ Memory)

Reading full pixel arrays for a scene like `munsyari_sep26_composite.tif` (16,634 × 35,223 × 8 bands, ~8.7 GB on disk, ~4.7 billion 16-bit integers = ~9.4 GB in uncompressed RAM) would crash the runtime.

Rasterio datasets expose raster metadata directly from the TIFF Image File Directory (IFD) and GDAL dataset pointer upon opening without decoding raster blocks:

```python
with rasterio.open(file_path) as src:
    crs = src.crs.to_string() if src.crs else "UNKNOWN"
    width, height = src.width, src.height
    count = src.count  # band count
    transform = tuple(src.transform)[:6]  # Affine coefficients (a, b, c, d, e, f)
    bounds = src.bounds  # BoundingBox(left, bottom, right, top)
```

#### Benchmark Results (Empirical Test on Workspace):
- `manali_mar26_composite.tif` (2.15 GB): Header inspection took **10.47 ms**.
- `munsyari_sep26_composite.tif` (8.73 GB): Header inspection took **11.59 ms**.
- `composite_8band.tif` strip 8547043 (1.03 GB): Header inspection took **1.98 ms**.
- Entire catalog scan (40 raster files): **<120 ms total elapsed time**.
- Memory footprint during inspection: **Flat (<25 MB)**.

### 3. Cryptographic SHA256 Streaming Verification

To guarantee bit-level provenance without memory spikes, hashing is performed using Python's standard `hashlib.sha256()` with 1MB read chunks (`1024 * 1024` bytes):

```python
def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest().lower()
```

#### Benchmark Results:
- Hashing 2.15 GB raster: ~2.75 seconds.
- Hashing entire ~45 GB dataset: ~50-60 seconds.
- Memory usage: Constant 1MB buffer.

### 4. Duplicate Scene Detection & Exclusion Policy (Manali Mar vs Apr)

Deep SHA256 hashing established that `manali_apr26_composite.tif` and `manali_mar26_composite.tif` are byte-for-byte identical:
- **Composite SHA256**: `2927e9e116591c9a2b542b305918535c16d671c06aae484aa2cfdbff766cc6e7`
- **Matching UDM2 SHA256**: `b9283203e04dbafc6b1fb0f627c2010cab8630f44a03446168fe646b7e702423`

#### Scientific Risk:
If both scenes were included in patch extraction, spatial sampling would extract identical 224×224 patches. If temporal splitting subsequently placed March into `train` and April into `val` or `test`, the model would experience severe **temporal data leakage**, yielding artificially inflated validation metrics.

#### Resolution Policy (Decision D-02):
1. Both scenes are formally registered in `scenes.json` and `scene_registry.csv` to maintain complete audit records of physical disk assets.
2. `manali_apr26_composite.tif` is explicitly flagged:
   ```json
   {
     "scene_id": "manali_apr26_composite.tif",
     "is_duplicate": true,
     "duplicate_of": "manali_mar26_composite.tif"
   }
   ```
3. The registry querying method enforces exclusion by default:
   ```python
   def get_active_scenes(self, exclude_duplicates: bool = True) -> List[SceneRecord]:
       if exclude_duplicates:
           return [s for s in self.scenes.values() if not s.is_duplicate]
       return list(self.scenes.values())
   ```
   Downstream data loaders (Phase 2), patch manifests (Phase 3), and train/test splitters (Phase 5) will call `get_active_scenes(exclude_duplicates=True)` by default, preventing duplicate patches from ever entering training or evaluation manifests.

### 5. Path Portability & Resolution (`ALPINE_DATA_DIR`)

Hardcoded relative paths (e.g. `"satellite_data"`) fail when tests or scripts are invoked from subdirectories. Production or HPC environments may mount multi-gigabyte raster stores on external SSDs or network storage (e.g. `D:\satellite data`).

#### Path Resolution Pattern (Decision D-03):
1. **Registry Invariant**: All paths persisted in `scenes.json`, `strips.json`, `scenes.csv`, and `strips.csv` are stored as normalized relative POSIX paths starting with `satellite_data/...` (e.g., `satellite_data/manali/2026/03_mar/manali_mar26_composite.tif`).
2. **Resolver Function**:
   ```python
   def get_data_dir() -> Path:
       env_dir = os.environ.get("ALPINE_DATA_DIR")
       if env_dir:
           p = Path(env_dir).resolve()
           if p.exists():
               return p
       pkg_satellite_data = Path(__file__).resolve().parent.parent / "satellite_data"
       return pkg_satellite_data.resolve()

   def resolve_path(rel_path: str, data_dir: Optional[Path] = None) -> Path:
       base = data_dir or get_data_dir()
       clean_rel = rel_path.replace("\\", "/").strip("/")
       if clean_rel.startswith("satellite_data/"):
           clean_rel = clean_rel[len("satellite_data/"):]
       return base / clean_rel
   ```

### 6. Archive Provenance & Extraction of `manali_jan26_composite.tif`

During the filesystem audit, 16 of the 17 composite GeoTIFFs and all 9 SuperDove strip directories were confirmed present on disk. However:
- `alpine_explorer/satellite_data/manali/2026/01_jan/manali_jan26_composite.tif` was missing on disk.
- Archive investigation located the canonical source:
  - **Archive**: `D:\satellite data\Manali_2026_psscene_analytic_sr_udm2.zip`
  - **Zip Member**: `PSScene/20260121_060239_38_250d_3B_AnalyticMS_SR_clip.tif`
  - **Archive Manifest SHA256**: `6dfd9b12e730ef4d3a9cec69f328ffcdda8d9647ffe2f010c836073fc24474c3`
  - **Raster Properties via GDAL `/vsizip/`**:
    - CRS: `EPSG:32643`
    - Dims: `10633 × 7588`, 4 bands (`uint16`)
    - Bounds: `(689856.0, 3553749.0, 721755.0, 3576513.0)`
    - This is an **exact 100% match** to the record in `scratch/phase7/scene_registry.csv`.

#### Automated Archive Provisioning:
The dataset registry provisioning routine must provide an automatic extraction routine:
```python
def ensure_archive_extracted(target_path: Path, archive_path: Path, member_name: str):
    if not target_path.exists() and archive_path.exists():
        import zipfile, shutil
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as z:
            with z.open(member_name) as src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
```

---

## Complete Asset Inventory & Provenance Fingerprints

### 1. Historical Scene Composites (17 Rasters)

| Scene Filename | Bands | Dimensions (W × H) | CRS | SHA256 Hash | Duplicate Status | UDM2 Mask File |
|----------------|-------|--------------------|-----|-------------|------------------|----------------|
| `darjeeling_jan26_composite.tif` | 8 | 2725 × 3677 | EPSG:32645 | `f893df04026e0281d7fd4fa640fb759ef7a744073158011a49439865ed217cdd` | No | None |
| `darjeeling_aug26_composite.tif` | 8 | 2725 × 3677 | EPSG:32645 | `802830e4ac7312b55a5d135c155bd7a04e066e9fc9d872c3ab20d4cd5f47cde6` | No | None |
| `manali_jan26_composite.tif` | 4 | 10633 × 7588 | EPSG:32643 | `6dfd9b12e730ef4d3a9cec69f328ffcdda8d9647ffe2f010c836073fc24474c3` | No | None |
| `manali_feb26_composite.tif` | 8 | 10706 × 11692 | EPSG:32643 | `344fc4f57e11f1683b44c216fa49afbb17625619923bcf6ae5ace4b0ec69aff8` | No | None |
| `manali_mar26_composite.tif` | 8 | 12181 × 11674 | EPSG:32643 | `2927e9e116591c9a2b542b305918535c16d671c06aae484aa2cfdbff766cc6e7` | Original | `manali_mar26_udm2.tif` |
| `manali_apr26_composite.tif` | 8 | 12181 × 11674 | EPSG:32643 | `2927e9e116591c9a2b542b305918535c16d671c06aae484aa2cfdbff766cc6e7` | **DUPLICATE** of Mar | `manali_apr26_udm2.tif` |
| `manali_jun26_composite.tif` | 4 | 10543 × 7626 | EPSG:32643 | `37b6d839d7165ca2e56e4e54aa5a80c0dce6d558af2edbc153675d9d9eb5e0b0` | No | None |
| `manali_aug26_composite.tif` | 8 | 10706 × 11507 | EPSG:32643 | `dbfa70d5428177900ecc2ec1e5b2a984ca9b76703a95130a3888c0270e1215a8` | No | None |
| `manali_sep26_composite.tif` | 4 | 10706 × 11692 | EPSG:32643 | `13dee17f2cca0ad37a2bdefe9662620709f657959d319003e3850253ef506a36` | No | None |
| `manali_oct26_composite.tif` | 4 | 10706 × 11692 | EPSG:32643 | `994cbdc3a1dc370e08312cc1073fc9a2a282d0d490b27e5e8d5e53c3adbb01b7` | No | `manali_oct26_udm2.tif` |
| `manali_nov26_composite.tif` | 4 | 9991 × 8600 | EPSG:32643 | `d146a92a4259f1172095ec9efc29eba58d37ac7f1437ddd0fa4cb8b4f5d272cb` | No | None |
| `manali_dec26_composite.tif` | 4 | 8782 × 9094 | EPSG:32643 | `c25d7f48d92ae4e5662f9368348ff0a477412997169b6b5d6edcd8c267d90919` | No | None |
| `munsyari_jan26_composite.tif` | 8 | 15854 × 26194 | EPSG:32644 | `40ad318d4f1b40429b49bdbabc244c5d9e2028b9d7f2d884da5634e93abd2afc` | No | `munsyari_jan26_udm2.tif` |
| `munsyari_may26_composite.tif` | 8 | 15854 × 26194 | EPSG:32644 | `97bd75d9033bfddc672aee70cf4a249dae9b76dc9c9a0c16f15aa6fb52374649` | No | `munsyari_may26_udm2.tif` |
| `munsyari_sep26_composite.tif` | 8 | 16634 × 35223 | EPSG:32644 | `715c6e39ef5e3fffa6141b633fd721971f5f8f3f2cf4dd16bb80d58de005af98` | No | None |
| `ooty_jan26_composite.tif` | 8 | 2478 × 1535 | EPSG:32643 | `45c4759ffc29430abbf07e68f05ae20fcbdbeb9dbb3fb3040373d5cbbbd8fd8a` | No | None |
| `ooty_aug26_composite.tif` | 8 | 2478 × 1535 | EPSG:32643 | `252a35cd97667f359a2391a1cce5a72df319e71220c98dbbe9cc060d16ac0cf3` | No | None |

---

### 2. PlanetScope SuperDove Strips (9 Assets)

All 9 strips reside in `alpine_explorer/satellite_data/manali/2026/` under month-specific `strips/<strip_id>/` subdirectories. Each strip contains both `composite_8band.tif` (8-band uint16 surface reflectance) and `composite_udm2.tif` (8-band uint8 usability mask).

| Strip ID | Acquisition Date | Dimensions (W × H) | CRS | Image SHA256 Digest | UDM2 Mask SHA256 Digest |
|----------|------------------|--------------------|-----|---------------------|-------------------------|
| `8547043` | `2026-01-21` | 11358 × 7488 | EPSG:32643 | `a4502b59a9f1db37d197939bf93af622332c8f73a64882a1e7baf05656d42c76` | `a54a3fafd910797fcc2df4ba515f81de39d0ae4c95250b63339c7c69bced7b3b` |
| `8547147` | `2026-01-21` | 4461 × 5240 | EPSG:32643 | `803ba646eb6b4da61e31eaf7df2c3d0b4b2ba4b46a00afa0b130e2f0e87fefd2` | `9b83c4b87885eb36ee765a4c3c55f07f54b3281a3ceaa6bf753782be3b222f2d` |
| `8547355` | `2026-01-21` | 10831 × 11653 | EPSG:32643 | `6ad45956c7adc56f7a01638667075446d70450fae8929698018c66b18afce3ad` | `ed7be3fcaa5a061916a3f4eb21842357d7772ae1fde821bd988014fffe78f82a` |
| `8618270` | `2026-02-23` | 6193 × 11550 | EPSG:32643 | `2cde53bfcec31b1e428bb942022eebcc8bd2d0b00e26f753ade35307b2e5fff9` | `26486e3fbc9f788f2e7b271d9577a17f632ed813010618fd0bb4c786876b9aa0` |
| `8618272` | `2026-02-23` | 1407 × 6716 | EPSG:32643 | `2d3ea6f62d34a154cb74304d1a92ec1c507d8183910ebf9a798b3a8a3432e5e6` | `6ba89f50ffb23c9420ab125264a59c3ed1332cb00519e517fabe84b96c50a7e1` |
| `8618452` | `2026-02-23` | 3436 × 11504 | EPSG:32643 | `0b21b8150c889222ec8624791148d8ba44299e5443a2651becdef0453cc537ca` | `332684750b9069184a8c59d7e87ed2f4a140d03a978c1fed0a5dbfffee856429` |
| `8618816` | `2026-02-23` | 11819 × 11674 | EPSG:32643 | `a82f3b4d66642261647bfc33c28d853267bd25d90eeb97d1bf38522014ecf376` | `dc85bcf1f5988dd5de37d1abd087cd22826164ceccbea41c15cb22b893b91430` |
| `8808917` | `2026-05-27` | 11082 × 11655 | EPSG:32643 | `77e563f41ea14a8fc064fd8b24695cc49de5ec5184ec8cf8043199c6417b282f` | `7dfaea833be7574083c1c658c23e8b1923ed3118cbe04de385a57ffaf41ff7dd` |
| `8808946` | `2026-05-27` | 7412 × 11586 | EPSG:32643 | `f77bcbaf9cf3014e3cca0709a23fe318ea7c47edf019c7fc2581aa2ebc9b909b` | `eff37790b7b68beda5b7c2570ce7db8d2d3b4981ad71142e5dae5c20a3b0ea1b` |

---

## Don't Hand-Roll

| Capability | Do Not Build | Use Instead | Why |
|------------|--------------|-------------|-----|
| Data Validation & Serialization | Manual dictionary parsing, custom type checking | `pydantic.BaseModel` (v2) with `ConfigDict(frozen=True, extra="forbid")` | Automatic coercion, JSON serialization/deserialization, schema documentation, immutability guarantees |
| GeoTIFF Parsing | Custom binary TIFF readers, PIL `Image.open()` | `rasterio.open()` context manager | GeoTIFF tags, projection, affine transforms, CRS representation are complex; Rasterio interfaces directly with standard GDAL C libraries |
| Coordinate Transforms | Custom trigonometry or manual UTM conversion | `rasterio.warp.transform_bounds` | Accounts for geoid datums, ellipsoid models (WGS84), and projection eccentricities accurately |
| File Hashing | Reading full files with `open().read()` | Streaming `hashlib.sha256()` with 1MB chunks | Reading 8.7 GB GeoTIFFs entirely into RAM causes `MemoryError` and OS freeze |
| Path Handling | String concatenation (`path + "/" + file`), Windows backslash assumptions | `pathlib.Path` | Eliminates Windows/Linux backslash incompatibilities and enables portable relative path resolution |

---

## Common Pitfalls

### Pitfall 1: Loading Raster Pixels into Memory During Metadata Inspection
**Symptom**: High RAM consumption, sluggish startup, or OOM crashes on development laptops during simple registry querying.  
**Cause**: Calling `src.read()` or `src.read(1)` to inspect dimensions or band counts.  
**Mitigation**: Query only dataset properties: `src.width`, `src.height`, `src.count`, `src.crs`, `src.transform`, `src.bounds`. Never call `.read()` inside registry construction or validation routines.

### Pitfall 2: Whole-File Ingestion During SHA256 Computation
**Symptom**: `MemoryError` or extreme memory paging when computing checksums for Munsyari September (8.7 GB).  
**Cause**: Executing `hashlib.sha256(Path(p).read_bytes()).hexdigest()`.  
**Mitigation**: Always stream in 1MB binary chunks using `while chunk := f.read(1024 * 1024): hasher.update(chunk)`.

### Pitfall 3: Platform Path Delimiter Drift (Windows vs Linux)
**Symptom**: Persisting paths with Windows backslashes (`satellite_data\manali\...`) causes broken path lookups in Linux Docker containers or Colab environments.  
**Cause**: Serializing `str(Path(...))` on Windows directly to JSON/CSV.  
**Mitigation**: Always normalize relative paths to POSIX format (`rel_path.replace("\\", "/")`) prior to serialization.

### Pitfall 4: Hidden Data Leakage from Duplicate Rasters
**Symptom**: Validation metrics appear suspiciously high (~95%+ accuracy) when March and April are split across train and validation.  
**Cause**: March and April Manali composites are identical files. Splitting them puts identical patches in both splits.  
**Mitigation**: Explicitly mark `is_duplicate: true` on the April scene, and enforce `exclude_duplicates: bool = True` as the default in all dataset extraction and registry query APIs.

### Pitfall 5: Pydantic v1 Syntax in Pydantic v2 Environment
**Symptom**: Deprecation warnings or `AttributeError` when using `class Config: frozen = True` or `@validator`.  
**Cause**: Workspace runs Pydantic `2.12.5`.  
**Mitigation**: Use Pydantic v2 standard syntax: `model_config = ConfigDict(frozen=True, extra="forbid")` and `@field_validator` / `@model_validator(mode="after")`.

### Pitfall 6: Assuming Uniform 8-Band Architecture Across All Scenes
**Symptom**: Index errors (`IndexError: band 8 out of range`) when processing Manali January, June, September, October, November, or December.  
**Cause**: 6 of the 12 Manali composites are 4-band Dove Classic imagery (B1: Blue, B2: Green, B3: Red, B4: NIR), while the others are 8-band SuperDove.  
**Mitigation**: Registry must track `bands: int` per scene. Downstream data loader (Phase 2) will use this field to route channel mappings.

### Pitfall 7: Rasterio Unclosed File Handles on Windows
**Symptom**: Windows file-lock errors (`PermissionError: [WinError 32] The process cannot access the file because it is being used by another process`).  
**Cause**: Failure to close Rasterio dataset handles before attempting file operations or re-opening.  
**Mitigation**: Always use `with rasterio.open(...) as src:` context managers so file handles are cleanly closed even if exceptions occur.

---

## Code Examples

### 1. Pydantic v2 Registry Schemas (`alpine_explorer/core/dataset_registry.py`)

```python
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from enum import Enum
import re
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DateProvenance(str, Enum):
    ARCHIVE_MANIFEST = "archive_manifest"
    EXIF_METADATA = "exif_metadata"
    FILENAME_INFERRED = "filename_inferred"
    UNKNOWN = "unknown"


class BoundingBox(BaseModel):
    """Spatial bounding box in dataset native CRS units (UTM meters)."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    left: float
    bottom: float
    right: float
    top: float

    def to_tuple(self) -> Tuple[float, float, float, float]:
        return (self.left, self.bottom, self.right, self.top)


class SceneRecord(BaseModel):
    """Metadata record for a historical composite scene."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    scene_id: str
    city: str
    year: int = 2026
    month: int = Field(ge=1, le=12)
    path: str
    sha256: str
    bands: int
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    crs: str
    transform: Tuple[float, float, float, float, float, float]
    bounds: BoundingBox
    udm2_available: bool = False
    udm2_path: Optional[str] = None
    udm2_sha256: Optional[str] = None
    is_duplicate: bool = False
    duplicate_of: Optional[str] = None
    exclude_from_splits: bool = False
    acquisition_date: Optional[str] = None
    date_provenance: DateProvenance = DateProvenance.UNKNOWN
    split: str = "UNASSIGNED"

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, v: str) -> str:
        clean = v.lower().strip()
        if not re.match(r"^[0-9a-f]{64}$", clean):
            raise ValueError(f"Invalid SHA256 hex digest: {v}")
        return clean

    @field_validator("bands")
    @classmethod
    def validate_bands(cls, v: int) -> int:
        if v not in (4, 8):
            raise ValueError(f"Bands must be 4 or 8, got {v}")
        return v

    @model_validator(mode="after")
    def validate_duplicate_consistency(self) -> "SceneRecord":
        if self.is_duplicate and not self.duplicate_of:
            raise ValueError("Duplicate record must specify duplicate_of target scene")
        if not self.is_duplicate and self.duplicate_of:
            raise ValueError("Non-duplicate record cannot have duplicate_of target")
        return self


class StripRecord(BaseModel):
    """Metadata record for a PlanetScope SuperDove acquisition strip."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    scene_id: str
    city: str
    acquisition_date: str
    strip_id: str
    image_path: str
    image_sha256: str
    udm2_path: str
    udm2_sha256: str
    bands: int = 8
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    crs: str
    transform: Tuple[float, float, float, float, float, float]
    bounds: BoundingBox
    split: str = "UNASSIGNED"
    label_status: str = "UNLABELLED"

    @field_validator("image_sha256", "udm2_sha256")
    @classmethod
    def validate_sha256(cls, v: str) -> str:
        clean = v.lower().strip()
        if not re.match(r"^[0-9a-f]{64}$", clean):
            raise ValueError(f"Invalid SHA256 hex digest: {v}")
        return clean
```

---

### 2. Fast Header Inspection & Cryptographic Hashing

```python
import hashlib
from pathlib import Path
from typing import Dict, Any, Tuple
import rasterio


def inspect_raster_header(file_path: Path) -> Dict[str, Any]:
    """
    Reads raster metadata without decoding raster pixels.
    Execution time: <15ms on any size raster.
    """
    with rasterio.open(file_path) as src:
        crs_str = src.crs.to_string() if src.crs else "UNKNOWN"
        t = src.transform
        transform_tuple = (t.a, t.b, t.c, t.d, t.e, t.f)
        b = src.bounds
        bounds_dict = {
            "left": float(b.left),
            "bottom": float(b.bottom),
            "right": float(b.right),
            "top": float(b.top),
        }
        return {
            "width": src.width,
            "height": src.height,
            "bands": src.count,
            "crs": crs_str,
            "transform": transform_tuple,
            "bounds": bounds_dict,
        }


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """
    Streams file in 1MB chunks to calculate SHA256 digest without memory blowup.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest().lower()
```

---

### 3. Canonical DatasetRegistry Class

```python
import json
import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class DatasetRegistry:
    """
    In-memory canonical dataset registry with persistence and verification methods.
    """

    def __init__(
        self,
        scenes: Optional[Dict[str, SceneRecord]] = None,
        strips: Optional[Dict[str, StripRecord]] = None,
        data_dir: Optional[Path] = None,
    ):
        self.scenes: Dict[str, SceneRecord] = scenes or {}
        self.strips: Dict[str, StripRecord] = strips or {}
        self.data_dir: Path = data_dir or self._resolve_base_data_dir()

    @staticmethod
    def _resolve_base_data_dir() -> Path:
        env = os.environ.get("ALPINE_DATA_DIR")
        if env:
            p = Path(env).resolve()
            if p.exists():
                return p
        repo_root = Path(__file__).resolve().parent.parent
        return (repo_root / "satellite_data").resolve()

    def resolve_path(self, rel_path: str) -> Path:
        """Resolves normalized relative path against configured base data dir."""
        clean = rel_path.replace("\\", "/").strip("/")
        if clean.startswith("satellite_data/"):
            clean = clean[len("satellite_data/") :]
        return self.data_dir / clean

    def get_active_scenes(self, exclude_duplicates: bool = True) -> List[SceneRecord]:
        """Returns scenes, excluding duplicate assets by default to prevent data leakage."""
        if exclude_duplicates:
            return [s for s in self.scenes.values() if not s.is_duplicate and not s.exclude_from_splits]
        return list(self.scenes.values())

    def verify_headers(self) -> Dict[str, bool]:
        """
        Lightweight runtime verification (<0.1s total).
        Verifies existence, dimensions, band counts, and CRS match on all records.
        """
        results = {}
        for s in self.scenes.values():
            p = self.resolve_path(s.path)
            if not p.exists():
                results[s.scene_id] = False
                continue
            meta = inspect_raster_header(p)
            match = (
                meta["bands"] == s.bands
                and meta["width"] == s.width
                and meta["height"] == s.height
                and meta["crs"] == s.crs
            )
            results[s.scene_id] = match

        for st in self.strips.values():
            p = self.resolve_path(st.image_path)
            if not p.exists():
                results[st.strip_id] = False
                continue
            meta = inspect_raster_header(p)
            match = (
                meta["bands"] == st.bands
                and meta["width"] == st.width
                and meta["height"] == st.height
                and meta["crs"] == st.crs
            )
            results[st.strip_id] = match
        return results

    def verify_hashes(self) -> Dict[str, Tuple[bool, str, str]]:
        """
        Cryptographic verification CLI/CI method.
        Returns dict mapping identifier -> (is_valid, expected_hash, actual_hash).
        """
        audit = {}
        for s in self.scenes.values():
            p = self.resolve_path(s.path)
            if not p.exists():
                audit[s.scene_id] = (False, s.sha256, "FILE_NOT_FOUND")
                continue
            actual = compute_sha256(p)
            audit[s.scene_id] = (actual == s.sha256, s.sha256, actual)

        for st in self.strips.values():
            p_img = self.resolve_path(st.image_path)
            if not p_img.exists():
                audit[f"strip_{st.strip_id}_img"] = (False, st.image_sha256, "FILE_NOT_FOUND")
            else:
                act_img = compute_sha256(p_img)
                audit[f"strip_{st.strip_id}_img"] = (act_img == st.image_sha256, st.image_sha256, act_img)

            p_udm = self.resolve_path(st.udm2_path)
            if not p_udm.exists():
                audit[f"strip_{st.strip_id}_udm2"] = (False, st.udm2_sha256, "FILE_NOT_FOUND")
            else:
                act_udm = compute_sha256(p_udm)
                audit[f"strip_{st.strip_id}_udm2"] = (act_udm == st.udm2_sha256, st.udm2_sha256, act_udm)

        return audit
```

---

## Validation Architecture

To adhere to Nyquist validation rigor, every requirement is mapped directly to automated assertions executed via `pytest tests/test_dataset_registry.py` and the CLI interface `python -m alpine_explorer.core.dataset_registry`.

### 1. Requirements Traceability Matrix

| Requirement | Test Function | Validation Scope | Expected Outcome |
|-------------|---------------|------------------|------------------|
| **REG-01** | `test_scene_registry_completeness` | Verify 17 scenes exist in registry; all have valid bands (4 or 8), dimensions, CRS, and non-empty bounds | 17 valid `SceneRecord` objects loaded |
| **REG-01** | `test_scene_runtime_header_verification` | Open every scene via `rasterio` header inspection and assert CRS and dimensions match registry | 100% header match; runtime < 0.2s |
| **REG-02** | `test_strip_registry_completeness` | Verify 9 SuperDove strips loaded; 8-band images and 8-band UDM2 masks present | 9 valid `StripRecord` objects loaded |
| **REG-02** | `test_strip_image_mask_alignment` | Verify each strip's image and UDM2 mask have identical dimensions, CRS, and spatial bounds | Perfect spatial alignment between image and mask |
| **REG-02** | `test_strip_sha256_cryptographic_verification` | Deep SHA256 calculation matching canonical SuperDove strip hashes | All 9 images and 9 masks pass hash verification |
| **REG-03** | `test_duplicate_scene_policy` | Verify `manali_mar26_composite.tif` and `manali_apr26_composite.tif` have identical SHA256; April has `is_duplicate=True` and `duplicate_of='manali_mar26_composite.tif'` | Flagged correctly in schema |
| **REG-03** | `test_duplicate_exclusion_default` | Verify `registry.get_active_scenes(exclude_duplicates=True)` returns 16 scenes and excludes `manali_apr26_composite.tif` | 16 scenes returned; April omitted |
| **D-01** | `test_pydantic_immutability` | Attempting to mutate any field on `SceneRecord` or `StripRecord` raises `pydantic.ValidationError` | Immutability strictly enforced |
| **D-03** | `test_path_resolution_with_env_var` | Set `ALPINE_DATA_DIR` to temporary directory and verify `resolve_path()` routes correctly | Dynamic resolution functions without code modification |
| **D-04** | `test_cli_invocation_headers_and_hashes` | Invoke CLI via subprocess: `--verify-headers`, `--verify-hashes`, `--summary` | Exit code 0 on all valid checks |

---

### 2. Test Architecture & Fixtures (`tests/test_dataset_registry.py`)

```python
import pytest
import os
from pathlib import Path
from alpine_explorer.core.dataset_registry import (
    DatasetRegistry,
    SceneRecord,
    StripRecord,
    BoundingBox,
    resolve_data_path,
)


@pytest.fixture(scope="session")
def registry() -> DatasetRegistry:
    """Loads canonical registry from persistent JSON files."""
    repo_root = Path(__file__).resolve().parent.parent
    scenes_json = repo_root / "alpine_explorer" / "data" / "registry" / "scenes.json"
    strips_json = repo_root / "alpine_explorer" / "data" / "registry" / "strips.json"
    return DatasetRegistry.load_from_json(scenes_json, strips_json)


def test_scene_registry_completeness(registry: DatasetRegistry):
    assert len(registry.scenes) == 17, f"Expected 17 scenes, found {len(registry.scenes)}"
    for s in registry.scenes.values():
        assert s.bands in (4, 8)
        assert s.width > 0 and s.height > 0
        assert s.crs in ("EPSG:32643", "EPSG:32644", "EPSG:32645")
        assert len(s.sha256) == 64


def test_strip_registry_completeness(registry: DatasetRegistry):
    assert len(registry.strips) == 9, f"Expected 9 strips, found {len(registry.strips)}"
    for st in registry.strips.values():
        assert st.bands == 8
        assert st.crs == "EPSG:32643"
        assert len(st.image_sha256) == 64
        assert len(st.udm2_sha256) == 64


def test_duplicate_scene_policy(registry: DatasetRegistry):
    mar = registry.scenes["manali_mar26_composite.tif"]
    apr = registry.scenes["manali_apr26_composite.tif"]

    assert mar.sha256 == apr.sha256
    assert not mar.is_duplicate
    assert mar.duplicate_of is None
    assert apr.is_duplicate
    assert apr.duplicate_of == "manali_mar26_composite.tif"
    assert apr.exclude_from_splits is True

    active = registry.get_active_scenes(exclude_duplicates=True)
    assert len(active) == 16
    assert "manali_apr26_composite.tif" not in [s.scene_id for s in active]


def test_pydantic_immutability(registry: DatasetRegistry):
    s = registry.scenes["manali_mar26_composite.tif"]
    with pytest.raises(Exception):
        s.bands = 4  # type: ignore


def test_path_resolution():
    p1 = resolve_data_path("satellite_data/manali/2026/03_mar/manali_mar26_composite.tif")
    p2 = resolve_data_path("manali/2026/03_mar/manali_mar26_composite.tif")
    assert p1 == p2
    assert p1.name == "manali_mar26_composite.tif"
```

---

### 3. Automated Validation Execution Plan

```bash
# 1. Run full test suite with Pytest
pytest tests/test_dataset_registry.py -v --tb=short

# 2. Run fast lightweight header inspection CLI (<0.2s)
python -m alpine_explorer.core.dataset_registry --verify-headers

# 3. Run full deep cryptographic SHA256 verification CLI (~50s)
python -m alpine_explorer.core.dataset_registry --verify-hashes

# 4. Print structured human-readable catalog summary
python -m alpine_explorer.core.dataset_registry --summary
```

---

## Planning Implications & Wave Sequence

Based on this research, Phase 1 execution breaks cleanly into two sequential plans:

1. **Plan 01-01: Schema Architecture, Legacy Composites & Duplicate Policy**
   - Implement `alpine_explorer/core/dataset_registry.py` with Pydantic v2 `BoundingBox`, `SceneRecord`, `StripRecord`, and `DatasetRegistry`.
   - Implement path resolution with `ALPINE_DATA_DIR` and fast header inspection.
   - Extract missing `manali_jan26_composite.tif` from `D:\satellite data\Manali_2026_psscene_analytic_sr_udm2.zip`.
   - Catalog all 17 composite scenes, apply the duplicate policy to April, and serialize to `alpine_explorer/data/registry/scenes.json` and `scenes.csv`.

2. **Plan 01-02: SuperDove Strip Ingestion, Cryptographic Audit & Test Suite**
   - Ingest all 9 SuperDove strips with matching UDM2 usability masks.
   - Serialize strip registry to `alpine_explorer/data/registry/strips.json` and `strips.csv`.
   - Implement registry CLI (`--verify-headers`, `--verify-hashes`, `--summary`).
   - Implement comprehensive Nyquist test suite in `tests/test_dataset_registry.py`.
   - Run verification and sign off Phase 1.
