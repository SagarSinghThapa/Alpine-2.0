# Chapter 3: System Analysis

## 3.1 Existing Systems & Their Limitations

| System | Approach | Limitations |
|--------|----------|-------------|
| **Google Weather API** | Meteorological station data | No terrain-level granularity; no snow/ice/vegetation percentages |
| **Windy.com** | ECMWF/GFS model forecasts | Forecasts only, no real observation; no suitability scoring |
| **MakeMy Trip Reviews** | User-generated text reviews | Subjective, outdated, no quantitative terrain data |
| **ISRO Bhuvan** | Satellite imagery viewer | Raw imagery only — no classification, no scoring, no travel context |
| **AccuWeather** | Statistical forecast models | Temperature/precipitation only; cannot assess road blockages or snow cover |

**Critical Gap:** No existing system combines **real satellite observation** with **AI classification** and **multi-criteria decision analysis** to produce a single actionable suitability score.

## 3.2 Proposed System

The Hill Station Explorer bridges this gap through a 5-stage pipeline:

```
GeoTIFF → [Ingestion + NDSI/NDVI] → [Swin-T Classification] → [Geographic Validation] → [AHP Scoring] → [Dashboard]
```

### Key Innovations
1. **Hybrid AI + Deterministic Architecture:** The Swin Transformer handles pattern recognition while the Geographic Validation Layer enforces physical impossibilities
2. **Location-Aware Snow Priors:** Per-station `snow_susceptibility` factors (0.0–1.0) prevent the model from hallucinating snow in tropical/low-snowfall regions
3. **Deep Winter Mode:** Cloud mask bypass during high-snow-probability periods prevents misclassification of snow as cloud
4. **Spectral Gate + Elevation Gate:** Two complementary gates handle snow-cloud disambiguation — one via NDSI physics, one via Sobel edge detection at altitude

## 3.3 Comparative Analysis

| Feature | Existing Systems | Hill Station Explorer |
|---------|-----------------|---------------------|
| Data Source | Weather stations/forecasts | Satellite multispectral imagery |
| Terrain Classes | None (temp/humidity only) | 6 classes (forest, snow, water, urban, barren, cloud) |
| Spatial Resolution | City-level | 3m per pixel (GeoTIFF native) |
| Temporal Awareness | None | Month-based seasonal priors |
| Geographic Context | None | Per-station snow susceptibility |
| Scoring Method | None | AHP with eigenvector weights |
| Transparency | Black box | Full pipeline trace |
| Offline Capability | Requires internet | Fully offline after data download |

## 3.4 System Modules

### Module 1: Data Ingestion Pipeline
**Files:** `core/tif_loader.py` (160 lines), `core/satellite_data.py` (32 lines)
- Loads 8-band GeoTIFF via Rasterio
- Absolute normalisation (16-bit → 8-bit via 10,000 ceiling)
- Computes NDSI from Band 4 (Green) and Band 8 (NIR)
- Computes NDVI from Band 8 (NIR) and Band 6 (Red)
- Generates cloud mask (brightness > 0.6 AND NDSI < 0.2 AND NDVI < 0.15)

### Module 2: Terrain Classifier
**File:** `core/terrain_classifier.py` (811 lines)
- **SobelEdgeDetector:** Computes gradient magnitude for ridge detection
- **SpectralGate:** NDSI-based snow logit suppression (95% suppression when NDSI < 0.4)
- **ElevationAwareGate:** Season-aware ridge-line override with Sobel analysis
- **TemporalEmbedding:** Month → 96-dim learned vector injected into patch tokens
- **SwinTerrainHead:** Full architecture with frozen backbone + trainable 4-ch projection
- **TerrainClassifier:** Inference wrapper with pixel-level validation

### Module 3: AHP Scoring Engine
**File:** `core/ahp_engine.py` (156 lines)
- Eigenvector computation from 4×4 pairwise comparison matrix
- Consistency ratio validation (CR < 0.10)
- Four criteria scoring: Safety, Weather, Accessibility, Scenic
- Dynamic rule modifiers (e.g., snow > 40% → Safety penalty −70)

### Module 4: Historical Validation
**File:** `core/historical_engine.py` (37 lines)
- 10-year baseline comparison per station per month
- Anomaly detection (deviation > 10%)
- Narrative generation for user-facing alerts

### Module 5: Map Renderer
**File:** `core/map_renderer.py` (281 lines)
- Folium-based satellite map with Google Satellite Hybrid tiles
- 8×8 safety heatmap grid with spatial variation
- Colour-coded safety scores (green → yellow → orange → red)
- Interactive popups with per-cell terrain breakdown

### Module 6: Streamlit Dashboard
**File:** `app.py` (460 lines)
- Reactive web interface with dark/light mode
- SVG altimeter gauge with CSS animations
- Tabbed layout: Terrain Analysis, AHP Breakdown, Maps, Historical, Pipeline Trace
- Session state management for cached results

### Module 7: Training & Loss
**Files:** `core/train.py` (311 lines), `core/loss.py` (177 lines)
- Dynamic Focal Loss (γ=2.0) with edge-weighted, elevation-scaled penalties
- Training scaffold with AdamW + Cosine Annealing
- 80/20 train-validation split

### Module 8: Configuration
**File:** `config.py` (134 lines)
- Hill station database (lat, lon, elevation, snow_susceptibility, baselines)
- AHP comparison matrix
- Spectral thresholds (NDSI, NDVI, cloud masking)
- Terrain class definitions and colour codes

## 3.5 Module Interaction Diagram

```mermaid
flowchart TD
    A[User selects Station + Month] --> B[SatelliteDataPipeline]
    B --> C[TifLoader]
    C --> |GeoTIFF| D[8-band ingestion]
    D --> E[RGB Normalisation]
    D --> F[NDSI Computation]
    D --> G[NDVI Computation]
    D --> H[Cloud Mask Generation]
    
    E --> I[TerrainClassifier]
    F --> I
    G --> I
    H --> I
    
    I --> J[SwinTerrainHead]
    J --> K[Early Fusion: 4-ch]
    K --> L[Temporal Embedding]
    L --> M[Swin Encoder]
    M --> N[Classification Head]
    N --> O[Spectral Gate]
    O --> P[Elevation Gate]
    
    P --> Q[Pixel-Level Analysis]
    Q --> R[Geographic Validation Layer]
    R --> S[Final Terrain Probabilities]
    
    S --> T[AHPEngine]
    T --> U[Suitability Score + Verdict]
    
    S --> V[HistoricalEngine]
    V --> W[Anomaly Detection]
    
    S --> X[MapRenderer]
    X --> Y[Satellite Map]
    X --> Z[Safety Heatmap]
    
    U --> AA[Streamlit Dashboard]
    W --> AA
    Y --> AA
    Z --> AA
```

## 3.6 Technology Justification

| Technology | Why Chosen | Alternatives Considered |
|-----------|-----------|------------------------|
| **Swin Transformer** | Hierarchical window attention captures both local textures and global context — ideal for satellite imagery | ResNet (lacks global context), ViT (computationally expensive at full resolution) |
| **Rasterio** | Purpose-built for geospatial raster data; handles CRS, multi-band reads, windowed access | GDAL (lower-level API), OpenCV (no CRS support) |
| **Streamlit** | Rapid prototyping of data-centric dashboards; native Python; no frontend build step | Flask (requires HTML templates), Dash (heavier) |
| **AHP** | Mathematically rigorous multi-criteria decision method with consistency validation | Simple weighted sum (no consistency check), TOPSIS (requires normalisation complexity) |
| **Folium** | Leaflet-based maps with Google Satellite tiles; native Streamlit integration | Mapbox (requires API key), Plotly Mapbox (limited tile options) |
| **Dynamic Focal Loss** | Addresses class imbalance + focuses on hard examples; elevation-scaled NDSI penalty | Standard Cross-Entropy (ignores class imbalance), Dice Loss (unstable for small classes) |
