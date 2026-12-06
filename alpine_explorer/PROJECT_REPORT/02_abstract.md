# Chapter 1: Abstract

## 1.1 Abstract

The **Hill Station Explorer** is an end-to-end, AI-powered travel suitability prediction system that processes high-resolution multispectral satellite imagery to assess the real-time safety and visitability of Indian hill stations. The system addresses a critical gap in travel planning: the absence of objective, satellite-verified terrain intelligence for remote mountainous destinations where conventional weather APIs and subjective human reports are unreliable.

The architecture employs a **Swin Transformer (Swin-T)** backbone with five custom enhancements — Early Fusion (4-channel RGB+NDSI input), Temporal Embedding (month-aware seasonal priors), Spectral Gate (NDSI-based snow-cloud disambiguation), Elevation-Aware Gate (Sobel ridge-line override), and a 6-class classification head (forest, snow/ice, water, urban, barren, cloud). Raw 16-bit GeoTIFF satellite data from Planet Labs SuperDove (8-band) is ingested via Rasterio, normalised to physical reflectance standards, and processed through spectral index computation (NDSI, NDVI) and cloud masking before entering the transformer pipeline.

A deterministic **Geographic Validation Layer** post-processes model output by enforcing pixel-level empirical truth — preventing algorithmic hallucinations such as snow predictions in tropical regions or cloud-snow confusion during winter months. Location-aware snow susceptibility factors ensure that stations like Darjeeling (Eastern Himalayas, snow rare) are treated differently from Manali (Western Himalayas, heavy snowfall). The validated terrain probabilities are then evaluated through an **Analytic Hierarchy Process (AHP)** engine that computes a composite suitability score (0–100) across four weighted criteria: Safety (46.7%), Weather/Microclimate (26.2%), Accessibility (16.0%), and Scenic Quality (11.1%).

The system is deployed as a reactive Streamlit web dashboard featuring interactive Folium satellite maps, Plotly-based terrain analytics, safety heatmaps, historical baseline validation, and a full pipeline trace for algorithmic transparency.

**Keywords:** Swin Transformer, Satellite Remote Sensing, NDSI, NDVI, Terrain Classification, Analytic Hierarchy Process, Travel Suitability, GeoTIFF, Spectral Analysis, Computer Vision

---

## 1.2 Problem Statement

Travellers planning visits to Indian hill stations currently rely on:
- **Subjective online reviews** that are outdated or biased
- **Generic weather APIs** that report city-level temperature/humidity without terrain-specific hazard assessment
- **Government advisories** that are delayed and lack granular spatial resolution

None of these sources provide **real-time, pixel-level terrain intelligence** — the ability to determine, from satellite imagery, the exact proportions of snow cover, cloud density, flood indicators, and vegetation health at a destination. This information gap leads to dangerous travel decisions (e.g., visiting snow-blocked regions, travelling during active landslide conditions) and missed optimal travel windows.

**Core Challenge:** How can multispectral satellite imagery be automatically processed to produce an actionable, quantified travel suitability assessment that accounts for seasonal variation, geographic context, and terrain-specific hazards?

---

## 1.3 Objectives

### Primary Objective
To design and implement an intelligent system that classifies terrain features from satellite imagery using a Vision Transformer and converts the classification into a quantified travel suitability score via multi-criteria decision analysis.

### Sub-Objectives
1. **Spectral Index Integration:** Compute NDSI (Normalized Difference Snow Index) and NDVI (Normalized Difference Vegetation Index) from 8-band GeoTIFF data to enable physics-based snow-cloud disambiguation
2. **Seasonal Awareness:** Implement temporal embedding and location-aware snow priors to prevent misclassification across different months and geographic regions
3. **Deterministic Validation:** Build a Geographic Validation Layer that enforces empirical pixel-level truth over raw ML model output
4. **Multi-Criteria Scoring:** Apply AHP (Analytic Hierarchy Process) with mathematically validated consistency to generate transparent suitability scores
5. **Interactive Visualisation:** Create a dashboard with satellite maps, safety heatmaps, terrain analytics, and historical anomaly detection
6. **Scalability:** Design the system to accept any global GeoTIFF imagery without dependency on commercial APIs

---

## 1.4 Applications

1. **Travel Safety Assessment:** Real-time hazard evaluation for tourists planning visits to hill stations
2. **Disaster Preparedness:** Early detection of unseasonal snowfall, flooding, or vegetation loss
3. **Infrastructure Planning:** Municipal authorities can assess road accessibility and terrain stability
4. **Climate Change Monitoring:** Long-term tracking of snow line recession and vegetation pattern shifts
5. **Insurance Risk Modelling:** Quantified terrain hazard scores for travel insurance underwriting
6. **Defence & Border Patrol:** Terrain passability assessment for high-altitude military logistics
7. **Agricultural Advisory:** Vegetation health monitoring for hill station farming communities

---

## 1.5 Technology Stack

| Layer | Technology | Version / Specification |
|-------|-----------|------------------------|
| **Frontend** | Streamlit | Python 3.13 reactive framework |
| **Deep Learning** | PyTorch + TorchVision | GPU/CPU inference |
| **Transformer** | Hugging Face Transformers | `microsoft/swin-tiny-patch4-window7-224` |
| **Geospatial** | Rasterio | GeoTIFF decoding, CRS extraction |
| **Spectral Computation** | NumPy + SciPy | NDSI, NDVI, Sobel edge detection |
| **Visualisation** | Plotly (charts), Folium (maps) | Interactive radar, pie, bar charts; Leaflet-based maps |
| **Image Processing** | Pillow (PIL) | Image resizing, format conversion |
| **Data** | Planet Labs SuperDove | 8-band multispectral GeoTIFF (3m resolution) |

### Key Libraries (requirements.txt)
```
streamlit, torch, torchvision, transformers, Pillow, folium,
streamlit-folium, plotly, numpy, requests, rasterio, scipy
```
