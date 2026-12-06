# Phase 9: Geospatial Inference, Map Tiles and Terrain Overlays - Context

**Gathered:** 2026-11-21  
**Status:** Ready for planning  

<domain>
## Phase Boundary

Phase 9 delivers end-to-end whole-scene geospatial inference, georeferenced raster export, and web mapping tile generation across multi-gigapixel PlanetScope satellite scenes. It scales the patch-level Swin Transformer models (Phases 6–8) to continuous spatial predictions with 2D tapered Hann/Gaussian overlap blending, exports Cloud-Optimized GeoTIFFs (COGs) preserving exact native UTM CRS and Affine transforms, and generates standard Web Mercator XYZ Slippy tiles and vector GeoJSON contour overlays for interactive MapLibre GL frontend visualization.
</domain>

<decisions>
## Implementation Decisions

### Sliding-Window Inference & Overlap Blending
- **D-01 (Overlap & Stride):** 50% overlap (stride 112 px across 224×224 windows), providing 4x coverage per interior pixel for seamless boundary transitions without excessive compute. — **Reversibility:** costly — Changes window extraction loop and accumulator grid scaling.
- **D-02 (Blending Weight Function):** 2D Hann / Cosine window (or 2D Gaussian kernel) smoothly decaying influence from 1.0 at window center to 0.0 at borders with zero first-derivative boundary discontinuities, eliminating patch seamlines completely. — **Reversibility:** reversible.
- **D-03 (Out-of-Core Scene Streaming & GPU Sizing):** Block-window streaming with batched GPU inference (batch size 16, ~650 MB peak VRAM on RTX 3050 Laptop GPU) and host-side NumPy/Memmap probability accumulator, preventing host RAM blowup or GPU VRAM exhaustion on large scenes. — **Reversibility:** costly — Determines dataset loader and streaming batch collation.
- **D-04 (Boundary Margin Handling):** Symmetric reflective margin padding (112 px) on raster borders so edge pixels receive centered receptive fields and identical blend weights; unpadding final output to exact native dimensions before GeoTIFF export. — **Reversibility:** reversible.

### Probability Aggregation & Calibration Integration
- **D-05 (Blending Mathematical Space):** Calibrated probability space blending. Scale raw logits by temperature $T^* = 2.3315$ per window ($p = \text{softmax}(z / T^*)$), then accumulate weighted probabilities: $P_{\text{pixel}} = \sum (W_i \cdot p_i) / \sum W_i$. Guarantees bounded, calibrated probabilities and prevents extreme edge logits from dominating the blend. — **Reversibility:** costly — Affects pipeline accumulator tensors.
- **D-06 (Decision Threshold Rule):** Priority Snow Threshold Rule. Assign `snow_ice` (class 1) if blended $P(\text{snow}) \ge \tau^*_{\text{snow}}$ (default $\tau^* = 0.34$, or loaded from `calibration_parameters.json`), else $\text{argmax}_{c \ne 1} P(c)$, maintaining exact parity with Phase 8 scientific evaluation contract. — **Reversibility:** reversible.
- **D-07 (NoData & UDM2 Masking):** Pre-skip pure NoData (>95% black/zero) windows during streaming; post-mask unobserved or invalid pixels with NoData=255; record UDM2 cloud/shadow/haze as an auxiliary mask channel without corrupting neural ground terrain predictions. — **Reversibility:** reversible.
- **D-08 (Dual Output Surfaces):** Dual Output: Discrete 6-class classified GeoTIFF (`uint8`) plus an aligned uncertainty GeoTIFF (`float32` in $[0, 1]$ computed as normalized Shannon entropy $H(p)/\log_2(6)$) for Phase 10 AHP travel suitability discounting. — **Reversibility:** costly — Downstream Phase 10 consumes both rasters.

### Georeferenced Raster Export & Compression
- **D-09 (COG Raster Format):** Cloud-Optimized GeoTIFF structure (`TILED=YES, BLOCKXSIZE=256, BLOCKYSIZE=256, COMPRESS=DEFLATE, PREDICTOR=2`) for fast windowed reads in QGIS/GDAL with compact storage. — **Reversibility:** reversible.
- **D-10 (Embedded GDAL Color Table):** Write native GDAL color palette matching `TERRAIN_COLORS` (0=Forest green `#228B22`, 1=Snow ice cyan/white `#E0F7FA`, 2=Water blue `#0000FF`, 3=Urban red `#FF0000`, 4=Barren brown `#8B4513`, 5=Cloud white `#FFFFFF`, 255=NoData transparent) directly into `uint8` GeoTIFF header for instant GIS visualization. — **Reversibility:** reversible.
- **D-11 (CRS & Affine Transform Preservation):** Inherit exact source UTM CRS (e.g. `EPSG:32643`) and source Affine transform; test suite enforces affine coordinate deviation $< 10^{-6}$ pixels to guarantee zero spatial drift against PlanetScope source rasters. — **Reversibility:** one-way — Sub-pixel GIS coordinate alignment is a strict scientific invariance.
- **D-12 (Scene-Scoped Organization):** Store outputs in `alpine_explorer/data/classified/{region}/{scene_id}/`: `classified_terrain.tif`, `terrain_uncertainty.tif`, and `classification_manifest.json` (recording model SHA256, $T^*$, $\tau^*$, timestamp, and bounds). — **Reversibility:** costly — Defines filesystem contract for tile generator and Phase 10.

### Web Mercator XYZ Slippy Tiles & Vector Contours
- **D-13 (Tile Generation Architecture):** Static pre-rendered XYZ Slippy directory structure (`alpine_explorer/data/tiles/{region}/{scene_id}/{z}/{x}/{y}.png`) using `rasterio.warp`; enables ultra-fast tile serving ($< 10\text{ ms}$ latency) without runtime GPU/CPU reprojection overhead during interactive MapLibre map panning. — **Reversibility:** costly — Defines frontend tile fetching URL contract.
- **D-14 (Target Zoom Range):** Zoom levels 11 to 14 (~76 m/px at Zoom 11 down to ~9.5 m/px at Zoom 14), closely matching 3m PlanetScope resolution while bounding generation to ~500–2,000 tiles per scene. — **Reversibility:** reversible.
- **D-15 (Vector GeoJSON Overlays):** Use `rasterio.features.shapes()` to vectorize snowpack and high-risk clusters, filter out micro-specks ($< 100\text{ m}^2$), and simplify geometry with Shapely (`tolerance=0.0001` degrees); produces compact GeoJSON ($< 1\text{ MB}$) that loads instantaneously in MapLibre. — **Reversibility:** reversible.
- **D-16 (Tile Transparency & Basemap Blending):** 4-channel RGBA PNG with alpha=0 for NoData / transparent pixels, allowing underlying MapLibre satellite or OpenStreetMap basemaps to show through seamlessly with configurable client opacity (e.g. 70%). — **Reversibility:** reversible.

### Agent's Discretion
- Exact 2D windowing formula: Hann cosine bell window implemented as separable 1D outer product: $W(x, y) = w(x) \otimes w(y)$ where $w(n) = 0.5 - 0.5 \cos(2\pi n / (N-1))$.
- Memory-mapped accumulator backing: Use `np.memmap` backing if total scene accumulator size exceeds 2.0 GB host RAM, else in-memory `np.ndarray`.
- Tile builder parallelization: Use Python `multiprocessing` or `ThreadPoolExecutor` for disk I/O tile writing across zoom levels.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Core Requirements & Roadmaps
- `.planning/REQUIREMENTS.md` — Section "Geospatial Inference & Tile Service (Phase 9)" for GEO-01, GEO-02, GEO-03.
- `.planning/ROADMAP.md` — Phase 9 objectives, dependencies, deliverables, and success criteria.

### Scientific Evaluation & Calibration Precedents
- `alpine_explorer/reports/calibration_parameters.json` — Phase 8 locked temperature scalar ($T^* = 2.3315$) and snow decision threshold ($\tau^* = 0.34$).
- `alpine_explorer/core/scientific_evaluator.py` — Calibration and threshold decision rules (`ThresholdTuner`, `TemperatureScaler`).

### Dataset & Geospatial Infrastructure
- `alpine_explorer/core/geospatial_loader.py` — Windowed patch reading, coordinate transforms, and `WorkerHandleCache`.
- `alpine_explorer/data/registry/satellite_registry.json` — Canonical scene extents, CRS, and band specifications.
- `alpine_explorer/config.py` — `TERRAIN_COLORS` color hex mapping and taxonomy.

</canonical_refs>
