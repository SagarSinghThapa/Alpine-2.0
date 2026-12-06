# Phase 9: Geospatial Inference, Map Tiles and Terrain Overlays - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-21  
**Phase:** 09-geospatial-inference-map-tiles-and-terrain-overlays  
**Areas discussed:** Sliding-Window Inference & Overlap Blending, Probability Aggregation & Calibration Integration, Georeferenced Raster Export & Compression, Web Mercator XYZ Slippy Tiles & Vector Contours  

---

## Sliding-Window Inference & Overlap Blending

### 1. Patch Overlap & Window Stride
| Option | Description | Selected |
|---|---|:---:|
| **50% Overlap (Stride 112 px)** | Standard for remote sensing segmentation; ensures every interior pixel is covered by 4 overlapping windows for seamless transitions and robust probability blending without excessive compute overhead. | ✓ |
| 25% Overlap (Stride 168 px) | ~1.78x coverage per interior pixel; ~2.2x faster inference, suitable if GPU compute is constrained, but may leave faint grid edge boundaries. | |
| 75% Overlap (Stride 56 px) | 16x coverage per pixel; ultra-smooth blending across high-relief ridge crests, but ~4x slower inference runtime. | |
| You decide | Default to standard 50% overlap (stride 112) with configurable stride parameter in inference config. | |

**User's choice:** 50% Overlap (Stride 112 px)  
**Notes:** Provides optimal balance of boundary artifact suppression and inference throughput on the RTX 3050 Laptop GPU.

### 2. Spatial Blending Weight Function
| Option | Description | Selected |
|---|---|:---:|
| **2D Hann / Cosine Window (or 2D Gaussian Kernel)** | Smoothly tapers influence from 1.0 at window center to 0.0 at window borders with zero first-derivative boundary discontinuities, eliminating patch seamlines completely. | ✓ |
| Linear Bartlett (Pyramidal Distance) Transform | Weight decays linearly from center to edge based on Manhattan/Euclidean distance; mathematically simple, but produces slight diagonal gradient creases. | |
| Uniform Averaging (Box Window) | Equal weight (1.0) everywhere; easiest to compute, but receptive field boundary effects can still cause visible boundary lines. | |
| You decide | Use 2D Hann cosine window as default, with option to toggle Gaussian. | |

**User's choice:** 2D Hann / Cosine Window (or 2D Gaussian Kernel)  
**Notes:** Eliminates edge discontinuities by tapering window influence continuously to zero at borders.

### 3. Out-of-Core Scene Streaming & GPU Batching
| Option | Description | Selected |
|---|---|:---:|
| **Block-Window Streaming with Batched GPU Inference (Batch 16) & NumPy/Memmap Accumulator** | Stream scene row-strips via Rasterio window reads, collate into batches of 16 patches, execute on GPU (~650 MB peak VRAM on RTX 3050), and accumulate weighted probabilities directly into memory-mapped float32 arrays on host. | ✓ |
| Micro-batch Streaming (Batch 4 or 8) | Minimal peak VRAM footprint (< 400 MB), ultra-safe on 4GB GPU under high system memory pressure, but slightly lower GPU utilization. | |
| Two-Pass Pre-Extraction | Pre-tile entire GeoTIFF into disk scratch directory, infer in large batches, then re-mosaic; eliminates Rasterio window seek overhead but requires gigabytes of temporary disk storage. | |
| You decide | Batch size 16 with automatic fallback to batch size 8 if host memory pressure is high. | |

**User's choice:** Block-Window Streaming with Batched GPU Inference (Batch 16) & NumPy/Memmap Accumulator  
**Notes:** Keeps VRAM utilization well below the 3.5 GB safety threshold on RTX 3050 (~650 MB peak).

### 4. Boundary Margin Handling
| Option | Description | Selected |
|---|---|:---:|
| **Symmetric Reflective Margin Padding (Pad 112 px)** | Pad image margins by half-window width (112 px) using reflection prior to windowing, ensuring perimeter pixels receive centered receptive fields and identical blend weights; unpad final output before saving to preserve exact native UTM affine transform. | ✓ |
| Replicate / Edge Padding | Clamps outermost row/col pixels to pad margins; avoids non-physical reflections over rugged valleys, but may repeat bright snow borders. | |
| Zero / Constant Padding with Boundary Weight Normalization | Pad borders with zeros and divide by accumulated weights; simple, but zero-padded boundary windows see artificial black borders. | |
| You decide | Default to symmetric reflection padding with automatic unpadding to native raster dimensions. | |

**User's choice:** Symmetric Reflective Margin Padding (Pad 112 px)  
**Notes:** Ensures boundary pixels receive full centered receptive fields without edge shrinkage.

---

## Probability Aggregation & Calibration Integration

### 1. Mathematical Blending Space
| Option | Description | Selected |
|---|---|:---:|
| **Calibrated Probability Space Blending** | Scale raw logits by temperature T*=2.3315 per window (p = softmax(z / T*)), then accumulate weighted probabilities: P_pixel = sum(W_i * p_i) / sum(W_i); guarantees bounded, calibrated probabilities at every pixel and prevents extreme logit edge spikes from dominating the blend. | ✓ |
| Raw Logit Space Blending | Accumulate weighted raw logits: Z_pixel = sum(W_i * z_i) / sum(W_i), then apply temperature scaling and softmax once at the end; mathematically equivalent in linear zones, but susceptible to edge logit artifacts. | |
| Log-Odds / Logit Normalization | Standardize logits per window before accumulation. | |
| You decide | Default to calibrated probability space blending. | |

**User's choice:** Calibrated Probability Space Blending  
**Notes:** Enforces temperature scaling ($T^*=2.3315$) per window prior to weighted accumulation.

### 2. Decision Threshold Rule
| Option | Description | Selected |
|---|---|:---:|
| **Priority Snow Threshold Rule** | Assign snow_ice (class 1) if blended P(snow) >= tau_snow (default tau*=0.34, or loaded from calibration_parameters.json), else argmax over remaining classes; maintains exact parity with the Phase 8 scientific evaluation decision rule. | ✓ |
| Standard Argmax | Predict argmax_c P(c) without custom thresholding; simpler, but leads to high false negatives for snow in mountain transition zones. | |
| Multi-Class Decision Cascade | Custom thresholds for snow_ice (tau_snow), cloud (tau_cloud), and water (tau_water), falling back to argmax for forest/urban/barren. | |
| You decide | Use Priority Snow Threshold Rule matching Phase 8 contract. | |

**User's choice:** Priority Snow Threshold Rule  
**Notes:** Preserves identical decision logic to Phase 8 evaluation.

### 3. Source NoData & UDM2 Masking
| Option | Description | Selected |
|---|---|:---:|
| **Pre-Skip Pure NoData Windows + Post-Mask Unusable Pixels (NoData=255)** | Skip windows with >95% zero/black pixels during streaming; after probability accumulation, assign 255 (NoData) to unobserved or invalid pixels, and record UDM2 cloud/shadow/haze as an auxiliary mask channel without corrupting neural ground terrain predictions. | ✓ |
| Hard UDM2 Override | Automatically overwrite neural predictions with 'cloud' (class 5) wherever UDM2 flags cloud/heavy haze; eliminates false clear terrain under cloud, but risks erasing legitimate high-altitude snow. | |
| Neural Predictions Only | Disregard UDM2 during raster inference; output raw neural predictions everywhere inside the valid raster bounds. | |
| You decide | Skip pure nodata windows and preserve UDM2 as an auxiliary QA layer. | |

**User's choice:** Pre-Skip Pure NoData Windows + Post-Mask Unusable Pixels (NoData=255)  
**Notes:** Prevents wasting compute on black borders while protecting neural terrain outputs from UDM2 over-masking.

### 4. Dense Uncertainty & Confidence Surfaces
| Option | Description | Selected |
|---|---|:---:|
| **Dual Output: Discrete Class Raster + Normalized Shannon Entropy Uncertainty Raster** | Emit discrete 6-class GeoTIFF (uint8) plus an aligned uncertainty GeoTIFF (float32 in [0, 1] computed as H(p)/log2(6)) for Phase 10 AHP travel suitability discounting. | ✓ |
| Discrete Class Raster + Margin Confidence (1 - P_top1) | Output class index plus simple margin difference between top-1 and top-2 predictions. | |
| Full 6-Band Probability Float32 GeoTIFF | Export all 6 calibrated class probabilities as a multi-band float32 GeoTIFF; maximum information, but larger file size (~6x larger). | |
| You decide | Dual output: uint8 classified map + normalized entropy raster. | |

**User's choice:** Dual Output: Discrete Class Raster + Normalized Shannon Entropy Uncertainty Raster  
**Notes:** Directly feeds uncertainty penalties into Phase 10 AHP suitability engine.

---

## Georeferenced Raster Export & Compression

### 1. Internal Tiling & Compression Format
| Option | Description | Selected |
|---|---|:---:|
| **Cloud-Optimized GeoTIFF (COG) Structure (TILED=YES, BLOCKXSIZE=256, BLOCKYSIZE=256, COMPRESS=DEFLATE, PREDICTOR=2)** | Produces efficient, standard 256×256 tiled rasters with lossless compression, enabling fast out-of-core windowed reads, low disk footprint, and seamless QGIS/GDAL loading. | ✓ |
| Strip-Based GeoTIFF (TILED=NO, COMPRESS=LZW) | Standard row-by-row storage; slightly faster write time, but slower random spatial access for tile services. | |
| Raw Uncompressed GeoTIFF | Maximum write speed, but 4–6x larger file size on disk. | |
| You decide | Tiled DEFLATE GeoTIFF with 256×256 blocks. | |

**User's choice:** Cloud-Optimized GeoTIFF (COG) Structure  
**Notes:** Ensures GIS interoperability and fast tile serving.

### 2. GDAL Color Table (Palette)
| Option | Description | Selected |
|---|---|:---:|
| **Embedded GDAL Color Table (Palette) in uint8 GeoTIFF** | Write native GDAL color palette matching TERRAIN_COLORS (0=Forest green, 1=Snow ice cyan/white, 2=Water blue, 3=Urban red, 4=Barren brown, 5=Cloud white, 255=NoData transparent) directly into raster metadata so QGIS/ArcGIS and tile servers display colored terrain out-of-the-box. | ✓ |
| Raw Integer Values Only | Write pure 0..5 integer values without color metadata; users or web frontend must apply colormaps manually. | |
| Embedded Palette + Companion QGIS Style (.qml) | Include both the embedded GDAL color table in the TIFF header and a companion QGIS .qml style file in the output directory. | |
| You decide | Embedded GDAL Color Table matching TERRAIN_COLORS. | |

**User's choice:** Embedded GDAL Color Table (Palette) in uint8 GeoTIFF  
**Notes:** Provides instantaneous styling in GIS software.

### 3. Spatial CRS & Affine Transform
| Option | Description | Selected |
|---|---|:---:|
| **Exact Native UTM Preservation with Sub-Pixel Tolerance Check** | Output GeoTIFF inherits source scene CRS (e.g., EPSG:32643 / UTM Zone 43N) and exact Affine transform; test suite enforces affine coordinate deviation < 1e-6 pixels to guarantee zero spatial drift against PlanetScope source rasters. | ✓ |
| Direct Reprojection to Web Mercator (EPSG:3857) | Reproject during inference export; aligns with web tiles, but introduces resampling/interpolation distortions in the master classified raster. | |
| Direct Reprojection to WGS84 Geographic (EPSG:4326) | Reproject to latitude/longitude degrees; complicates metric area and distance calculations. | |
| You decide | Retain native UTM CRS and exact source Affine transform. | |

**User's choice:** Exact Native UTM Preservation with Sub-Pixel Tolerance Check  
**Notes:** Zero spatial distortion or interpolation error in primary classified rasters.

### 4. Output Organization
| Option | Description | Selected |
|---|---|:---:|
| **Scene-Scoped Hierarchical Layout with Metadata Manifest** | Store in alpine_explorer/data/classified/{region}/{scene_id}/: classified_terrain.tif (uint8 with color table), terrain_uncertainty.tif (float32 entropy), and classification_manifest.json (recording model checkpoint SHA256, temperature T*, snow threshold tau*, timestamp, and CRS bounds). | ✓ |
| Flat Directory with Prefix Naming | Store all rasters in alpine_explorer/data/classified/ with naming pattern {region}_{scene_id}_classified.tif. | |
| In-Place Suffix Naming | Save alongside source satellite GeoTIFFs with _classified.tif suffix. | |
| You decide | Scene-scoped layout with classification_manifest.json. | |

**User's choice:** Scene-Scoped Hierarchical Layout with Metadata Manifest  
**Notes:** Clean provenance tracking and scene-level organization.

---

## Web Mercator XYZ Slippy Tiles & Vector Contours

### 1. Tile Generation & Serving Architecture
| Option | Description | Selected |
|---|---|:---:|
| **Static Pre-Rendered XYZ Slippy Directory ({z}/{x}/{y}.png)** | Pre-generate standard Web Mercator PNG tiles for the scene using rasterio.warp; enables ultra-fast tile serving (< 10 ms latency) without runtime GPU/CPU reprojection overhead during interactive MapLibre map panning. | ✓ |
| Dynamic On-The-Fly Tile Endpoint | FastAPI reprojects raster windows to Web Mercator in real-time per request; saves disk storage, but introduces 100–300 ms latency per tile under multi-tile map panning. | |
| On-Demand Dynamic Tile Cache | Compute on first request and cache to disk; hybrid approach, but initial map pan experiences cache-miss stutter. | |
| You decide | Static pre-rendered XYZ tile builder. | |

**User's choice:** Static Pre-Rendered XYZ Slippy Directory ({z}/{x}/{y}.png)  
**Notes:** Fulfills $< 50\text{ ms}$ latency requirement with $< 10\text{ ms}$ static file delivery.

### 2. Target Zoom Levels
| Option | Description | Selected |
|---|---|:---:|
| **Zoom Levels 11 to 14 (Regional to Trail Resolution)** | Covers ~76 m/px at Zoom 11 down to ~9.5 m/px at Zoom 14; closely matches 3 m PlanetScope ground resolution without triggering exponential tile count explosions (bounds generation to ~500–2,000 tiles per scene). | ✓ |
| Zoom Levels 10 to 15 (Expansive Valley to Micro-Ridge) | Zoom 15 offers 4.8 m/px, but generates ~4x more tiles (> 5,000 tiles per composite), requiring longer pre-computation. | |
| Zoom Levels 12 to 14 Only | Tighter zoom range focused exclusively on local trekking corridors; fastest tile generation (~400 tiles). | |
| You decide | Zoom levels 11 to 14 with configurable max-zoom parameter. | |

**User's choice:** Zoom Levels 11 to 14 (Regional to Trail Resolution)  
**Notes:** Efficient, high-detail coverage matching satellite resolution.

### 3. Vector GeoJSON Overlays
| Option | Description | Selected |
|---|---|:---:|
| **Area-Filtered & Simplified GeoJSON Polygons** | Use rasterio.features.shapes() to vectorize snowpack and high-risk clusters, filter out micro-specks (< 100 m²), and simplify geometry with Shapely (tolerance 0.0001°); produces compact GeoJSON (< 1 MB) that loads instantaneously in MapLibre without client-side lag. | ✓ |
| Raw Pixel Polygon Vectorization | Extract all connected components without area filtering or simplification; exact pixel boundaries, but produces large GeoJSON files (10–25 MB) that can freeze web browsers. | |
| Multi-Class GeoJSON Layers | Separate GeoJSON layers for snowpack, water, forest, and high-uncertainty zones; maximum vector flexibility, but multiple files to manage. | |
| You decide | Area-filtered snowpack and high-uncertainty GeoJSON polygons. | |

**User's choice:** Area-Filtered & Simplified GeoJSON Polygons  
**Notes:** Produces clean vector overlays without browser rendering stalls.

### 4. Tile Transparency & Basemap Blending
| Option | Description | Selected |
|---|---|:---:|
| **4-Channel RGBA PNG with Transparent NoData (Alpha=0)** | Valid terrain classifications are rendered with TERRAIN_COLORS (alpha=255 or configurable opacity), while NoData / out-of-bounds pixels have alpha=0; MapLibre client can adjust overlay opacity (e.g. 70%) to let underlying satellite basemap or contour lines show through seamlessly. | ✓ |
| Opaque RGB PNG with Black Border Background | Solid black (0,0,0) for NoData; simpler, but obscures basemaps unless complex client-side shader keying is used. | |
| Dual Tile Sets: Terrain Class Overlay Tiles + Uncertainty Heatmap Overlay Tiles | Render two distinct XYZ tile directories (one for colored terrain class, one for orange/red uncertainty gradient) with transparent backgrounds. | |
| You decide | 4-channel RGBA PNG with alpha=0 for NoData. | |

**User's choice:** 4-Channel RGBA PNG with Transparent NoData (Alpha=0)  
**Notes:** Provides perfect client-side alpha blending with MapLibre basemaps.

---

## Agent's Discretion
- 2D Hann window implemented as separable outer product of 1D cosine windows.
- Dual memory backing: automatic `np.memmap` switch if scene accumulator exceeds 2.0 GB host RAM.
- Multi-threaded static tile generation for I/O throughput.

## Deferred Ideas
None.
