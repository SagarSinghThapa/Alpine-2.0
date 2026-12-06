# Chapter 2: Introduction

## 2.1 Background

Satellite remote sensing has evolved dramatically since the launch of Landsat-1 in 1972. Modern Earth observation satellites such as Planet Labs' SuperDove constellation provide 8-band multispectral imagery at 3-metre spatial resolution with daily revisit capability. This data revolution has unlocked new applications in agriculture, urban planning, and environmental monitoring — but its potential for **consumer travel intelligence** remains largely untapped.

Simultaneously, Vision Transformers (ViTs) have emerged as the state-of-the-art architecture for image classification tasks, surpassing traditional Convolutional Neural Networks (CNNs) by capturing long-range dependencies through self-attention mechanisms. The **Swin Transformer** (Liu et al., 2021) specifically addresses ViT's computational limitations through its shifted window approach, making it practical for high-resolution image processing.

The convergence of these two advances — affordable multispectral satellite data and powerful vision transformers — creates an opportunity to build intelligent systems that can "see" terrain conditions from space and translate that visual intelligence into actionable travel decisions.

## 2.2 Motivation

The motivation for this project stems from multiple real-world pain points:

1. **Information Asymmetry:** Tourists visiting Manali in January often have no way to assess actual road conditions or snow severity until they arrive
2. **Snow-Cloud Confusion:** Standard image classifiers frequently misidentify bright clouds as snow and vice versa — a critical error for safety assessment
3. **Seasonal Blindness:** Most terrain classification models are season-agnostic, producing identical outputs for summer clouds and winter snow
4. **Geographic Ignorance:** A model trained on Himalayan data may hallucinate snow in tropical Ooty (Tamil Nadu, 11°N latitude) where snow is physically impossible
5. **Black Box Problem:** End users cannot trust ML predictions without understanding how the classification was derived

These challenges demanded a system that combines the pattern recognition power of deep learning with the deterministic safety guarantees of rule-based validation.

## 2.3 Problem Domain Analysis

### 2.3.1 Satellite Imagery Characteristics
Planet Labs SuperDove imagery arrives as 16-bit GeoTIFF files containing 8 spectral bands:
- Bands 1–3: Visible (Blue, Green I, Green II)
- Band 4: Green (~531nm)
- Band 5: Yellow (~565nm)
- Band 6: Red (~665nm)
- Band 7: Red Edge (~705nm)
- Band 8: Near-Infrared (~865nm)

Surface reflectance values range from 0–10,000, representing 0–100% reflectance. The system must normalise these to 8-bit (0–255) for visual processing while preserving inter-seasonal brightness variances.

### 2.3.2 Snow-Cloud Disambiguation Challenge
Snow and clouds share nearly identical visual characteristics in RGB imagery:
- Both appear as bright white pixels (R>180, G>180, B>180)
- Both have high albedo (reflectance > 0.6)
- Standard CNNs cannot reliably distinguish them from texture alone

The key discriminant is **spectral**: snow has high reflectance in visible bands but low reflectance in Short-Wave Infrared (SWIR ~1.6μm), while clouds are bright across all bands. The Normalized Difference Snow Index (NDSI) exploits this:

$$\text{NDSI} = \frac{\text{Green} - \text{SWIR}}{\text{Green} + \text{SWIR}}$$

Since Planet Labs SuperDove lacks a SWIR band, our system uses Near-Infrared (NIR, Band 8) as a proxy:

$$\text{NDSI}_{proxy} = \frac{\text{Green (B4)} - \text{NIR (B8)}}{\text{Green (B4)} + \text{NIR (B8)}}$$

This proxy is effective but imperfect — the Spectral Gate and Elevation-Aware Gate compensate for its limitations.

## 2.4 Current Challenges in the Field

| Challenge | Description | Our Solution |
|-----------|-------------|--------------|
| Snow-Cloud Confusion | White pixels misclassified | Spectral Gate + NDSI |
| Seasonal Misclassification | Summer clouds → snow | Temporal Embedding + Seasonal Priors |
| Geographic Hallucination | Snow in tropical regions | Location-aware Snow Susceptibility |
| NIR-proxy NDSI Limitations | Can't distinguish snow/cloud in winter | Deep Winter Mode (cloud mask bypass) |
| Model Opacity | Black box predictions | Pipeline Trace + Geographic Validation |
| Data Heterogeneity | Varying band counts, resolutions | Absolute Normalisation (10,000 ceiling) |

## 2.5 Requirement Analysis

### Functional Requirements
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-1 | Ingest 8-band GeoTIFF satellite imagery | Critical |
| FR-2 | Compute NDSI and NDVI spectral indices | Critical |
| FR-3 | Generate cloud mask from spectral thresholds | High |
| FR-4 | Classify terrain into 6 classes using Swin-T | Critical |
| FR-5 | Apply geographic validation rules | Critical |
| FR-6 | Compute AHP suitability score (0–100) | Critical |
| FR-7 | Render interactive satellite and safety maps | High |
| FR-8 | Compare against historical baselines | Medium |
| FR-9 | Display full pipeline execution trace | Medium |
| FR-10 | Support 5 hill stations with per-month analysis | High |

### Non-Functional Requirements
| ID | Requirement | Specification |
|----|-------------|---------------|
| NFR-1 | Response Time | Full analysis < 30 seconds |
| NFR-2 | Determinism | Identical inputs → identical outputs |
| NFR-3 | Transparency | Every classification decision traceable |
| NFR-4 | Scalability | Add new stations via config only |
| NFR-5 | Offline Capable | No external API dependency at runtime |
| NFR-6 | Accuracy | Snow-cloud confusion < 5% for tested stations |

## 2.6 Project Scope

### In Scope
- 5 Indian hill stations: Manali, Shimla, Munsyari, Darjeeling, Ooty
- 12-month seasonal analysis capability
- 6-class terrain classification
- AHP-based suitability scoring
- Interactive web dashboard
- Historical baseline validation
- Model failure analysis tooling

### Out of Scope
- Real-time satellite data acquisition (uses pre-downloaded GeoTIFFs)
- Mobile application development
- User authentication and multi-tenancy
- Elevation model integration (DEM/DSM)
- Wind speed or precipitation modelling

## 2.7 PERT Chart — Project Timeline

```mermaid
gantt
    title Hill Station Explorer — Development Timeline
    dateFormat  YYYY-MM-DD
    section Foundation
    Architecture & Config           :done, a1, 2026-03-13, 7d
    TIF Loader & Data Pipeline      :done, a2, 2026-03-19, 5d
    section Core ML
    Swin-T Backbone Integration     :done, b1, 2026-03-25, 10d
    Spectral Gate (NDSI)            :done, b2, after b1, 5d
    Elevation-Aware Gate            :done, b3, after b2, 5d
    Temporal Embedding              :done, b4, after b2, 3d
    section Scoring & UI
    AHP Engine                      :done, c1, after b3, 5d
    Streamlit Dashboard             :done, c2, after c1, 7d
    Map Renderer (Folium)           :done, c3, after c2, 5d
    section Validation
    Season-Aware Tuning             :done, d1, 2026-04-08, 5d
    Snow-Cloud Disambiguation       :done, d2, 2026-04-19, 10d
    Location-Aware Susceptibility   :done, d3, 2026-05-04, 3d
    Deep Winter Cloud Mask Fix      :done, d4, 2026-05-05, 1d
    section Testing
    Validation Suite & Failure Analysis :done, e1, 2026-04-29, 7d
    Report & Documentation          :active, e2, 2026-05-05, 3d
```
