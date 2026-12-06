# Chapter 4: Design & Architecture

## 4.1 System Architecture

The Hill Station Explorer follows a **layered pipeline architecture** with clear separation between data ingestion, inference, validation, scoring, and presentation layers.

```
┌─────────────────────────────────────────────────────────────────────┐
│                         PRESENTATION LAYER                         │
│  Streamlit Dashboard │ Plotly Charts │ Folium Maps │ Pipeline Trace │
├─────────────────────────────────────────────────────────────────────┤
│                        DECISION LAYER                              │
│    AHP Engine (Eigenvector Scoring)  │  Historical Validator       │
├─────────────────────────────────────────────────────────────────────┤
│                      VALIDATION LAYER                              │
│  Geographic Rules │ Pixel Analysis │ Snow Susceptibility │ NDSI    │
├─────────────────────────────────────────────────────────────────────┤
│                       INFERENCE LAYER                              │
│  Swin-T Backbone │ Spectral Gate │ Elevation Gate │ Temporal Embed │
├─────────────────────────────────────────────────────────────────────┤
│                       INGESTION LAYER                              │
│  Rasterio TIF Loader │ NDSI/NDVI Computation │ Cloud Mask          │
├─────────────────────────────────────────────────────────────────────┤
│                         DATA LAYER                                 │
│  GeoTIFF Files (8-band) │ Config (Baselines, Thresholds, Stations) │
└─────────────────────────────────────────────────────────────────────┘
```

## 4.2 Design Patterns Used

| Pattern | Where Applied | Purpose |
|---------|--------------|---------|
| **Pipeline Pattern** | End-to-end flow from TIF → Score | Each stage transforms data and passes to next |
| **Strategy Pattern** | Pixel classification (deep_winter vs summer vs shoulder) | Different bright-pixel handling based on season |
| **Observer/Logger** | PipelineLogger attached to all modules | Centralised trace collection without tight coupling |
| **Gate Pattern** | SpectralGate, ElevationAwareGate | Conditional logit modification based on context |
| **Template Method** | AHP criteria scoring (_score_safety, _score_weather, etc.) | Common structure, different scoring rules |
| **Configuration-Driven** | config.py (stations, thresholds, matrices) | Behaviour changes without code modification |

## 4.3 UML Diagrams

### 4.3.1 Use Case Diagram

```mermaid
graph LR
    User((User/Tourist))
    
    User --> UC1[Select Hill Station]
    User --> UC2[Select Travel Month]
    User --> UC3[Run Analysis]
    User --> UC4[View Terrain Distribution]
    User --> UC5[View Suitability Score]
    User --> UC6[View Safety Heatmap]
    User --> UC7[View Historical Baselines]
    User --> UC8[Inspect Pipeline Trace]
    User --> UC9[Toggle Dark/Light Mode]
    
    UC3 --> UC10[Load Satellite GeoTIFF]
    UC3 --> UC11[Classify Terrain via Swin-T]
    UC3 --> UC12[Validate with Geographic Rules]
    UC3 --> UC13[Compute AHP Score]
    UC3 --> UC14[Generate Maps]
```

### 4.3.2 Class Diagram

```mermaid
classDiagram
    class SobelEdgeDetector {
        +sobel_x: Buffer
        +sobel_y: Buffer
        +forward(gray) tuple
    }
    
    class SpectralGate {
        +snow_idx: int
        +cloud_idx: int
        +threshold: float
        +suppression: float
        +forward(logits, mean_ndsi) Tensor
    }
    
    class ElevationAwareGate {
        +elevation_threshold: float
        +penalty_reduction: float
        +sobel_threshold: float
        +ridge_contour: float
        +sobel: SobelEdgeDetector
        +forward(logits, pixel_values, elevation, month, snow_susceptibility) tuple
    }
    
    class TemporalEmbedding {
        +embedding: Embedding
        +forward(hidden_states, month) Tensor
    }
    
    class SwinTerrainHead {
        +backbone: SwinModel
        +temporal_embedding: TemporalEmbedding
        +spectral_gate: SpectralGate
        +elevation_gate: ElevationAwareGate
        +norm: LayerNorm
        +fc1: Linear
        +fc2: Linear
        +forward(pixel_values, month, mean_ndsi, elevation, snow_susceptibility) tuple
    }
    
    class TerrainClassifier {
        +logger: PipelineLogger
        +device: Device
        +model: SwinTerrainHead
        +processor: AutoImageProcessor
        +classify(image, city_name, month, ndsi_map, ndvi_map, cloud_mask) dict
    }
    
    class AHPEngine {
        +logger: PipelineLogger
        +weights: ndarray
        +cr: float
        +compute_score(probs) dict
        -_score_safety(probs) tuple
        -_score_weather(probs) tuple
        -_score_accessibility(probs) tuple
        -_score_scenic(probs) tuple
    }
    
    class TifLoader {
        +logger: PipelineLogger
        +satellite_dir: str
        +load_tif(city_name, month) tuple
    }
    
    class MapRenderer {
        +logger: PipelineLogger
        +build_map(city_name, probs) Map
        +build_safety_map(city_name, probs, ahp_results) Map
        -_cell_safety_score(probs) float
        -_score_to_color(score) str
        -_vary_probs(base_probs, row, col, grid_size) dict
    }
    
    class HistoricalEngine {
        +logger: PipelineLogger
        +validate(city_name, month, predicted_probs) dict
        +get_monthly_trend(city_name) dict
    }
    
    class PipelineLogger {
        +logs: List~LogEntry~
        +log(stage, event, detail, icon) void
    }
    
    class DynamicFocalLoss {
        +alpha: Tensor
        +gamma: float
        +edge_boost: float
        +ndsi_penalty_weight: float
        +forward(logits, targets, pixel_values, mean_ndsi, elevation, month) Tensor
    }
    
    SwinTerrainHead --> SpectralGate
    SwinTerrainHead --> ElevationAwareGate
    SwinTerrainHead --> TemporalEmbedding
    ElevationAwareGate --> SobelEdgeDetector
    TerrainClassifier --> SwinTerrainHead
    TerrainClassifier --> PipelineLogger
    AHPEngine --> PipelineLogger
    TifLoader --> PipelineLogger
    MapRenderer --> PipelineLogger
    HistoricalEngine --> PipelineLogger
```

### 4.3.3 Sequence Diagram — Full Analysis Flow

```mermaid
sequenceDiagram
    participant U as User
    participant App as Streamlit App
    participant SDP as SatelliteDataPipeline
    participant TL as TifLoader
    participant TC as TerrainClassifier
    participant STH as SwinTerrainHead
    participant AHP as AHPEngine
    participant HE as HistoricalEngine
    participant MR as MapRenderer

    U->>App: Click RUN ANALYSIS
    App->>SDP: fetch_image(city, month)
    SDP->>TL: load_tif(city, month)
    TL->>TL: Read GeoTIFF via Rasterio
    TL->>TL: Compute NDSI, NDVI, Cloud Mask
    TL-->>SDP: (PIL Image, NDSI, NDVI, cloud_mask, metadata)
    SDP-->>App: 5-tuple result
    
    App->>TC: classify(image, city, month, ndsi, ndvi, cloud_mask)
    TC->>STH: forward(4-ch input, month, ndsi, elevation)
    STH->>STH: Patch Embedding (4-ch)
    STH->>STH: Temporal Embedding (month)
    STH->>STH: Swin Encoder (hierarchical attention)
    STH->>STH: Classification Head
    STH->>STH: SpectralGate (NDSI gating)
    STH->>STH: ElevationGate (Sobel override)
    STH-->>TC: Softmax probabilities + diagnostics
    TC->>TC: Pixel-level analysis (NDSI+NDVI+Sobel)
    TC->>TC: Geographic Validation Rules
    TC->>TC: Probability redistribution
    TC-->>App: Final terrain probabilities
    
    App->>AHP: compute_score(terrain_probs)
    AHP->>AHP: Score Safety, Weather, Accessibility, Scenic
    AHP-->>App: {final_score, verdict, sub_scores}
    
    App->>HE: validate(city, month, terrain_probs)
    HE-->>App: {variances, anomalies, narrative}
    
    App->>MR: build_map() + build_safety_map()
    MR-->>App: Folium Map objects
    
    App->>U: Render dashboard with all results
```

### 4.3.4 Activity Diagram — Pixel Classification Logic

```mermaid
flowchart TD
    A[Start: For each pixel] --> B{Cloud mask flagged?}
    B -->|Yes| C{Deep winter mode?}
    C -->|Yes| D[Fall through to analysis]
    C -->|No| E[Count as Cloud ☁️]
    B -->|No| D
    
    D --> F{NDVI > 0.3?}
    F -->|Yes| G[Count as Forest 🌲]
    F -->|No| H{Bright white pixel?}
    
    H -->|Yes| I{Deep winter?}
    I -->|Yes| J[Count as Snow ❄️]
    I -->|No| K{Summer month?}
    K -->|Yes| L[Count as Cloud ☁️]
    K -->|No| M{High altitude + sharp edges?}
    M -->|Yes| N[Count as Snow ❄️]
    M -->|No| O{NDSI below threshold?}
    O -->|Yes| P[Count as Cloud ☁️]
    O -->|No| Q[Count as Snow ❄️]
    
    H -->|No| R{Blue dominant?}
    R -->|Yes| S[Count as Water 💧]
    R -->|No| T{Green dominant?}
    T -->|Yes| U[Count as Forest 🌲]
    T -->|No| V[Urban/Barren]
```

## 4.4 Database Schema

The system uses a **configuration-driven in-memory database** rather than a traditional RDBMS. All station data and baselines are stored in `config.py`:

### Hill Station Entity
```python
{
    "station_name": str,       # e.g., "Manali"
    "lat": float,              # Latitude
    "lon": float,              # Longitude
    "elevation": int,          # metres above sea level
    "state": str,              # Indian state
    "emoji": str,              # Display icon
    "can_snow": bool,          # Physical snow possibility
    "snow_susceptibility": float,  # 0.0-1.0 snow likelihood factor
    "baselines": {             # 10-year historical averages per month
        1: {"forest": 0.18, "snow_ice": 0.50, ...},
        # ... months 2-12
    }
}
```

### AHP Comparison Matrix (4×4)
```
         Safety  Weather  Access  Scenic
Safety    1.0     2.0      3.0     4.0
Weather   0.5     1.0      2.0     3.0
Access    0.333   0.5      1.0     2.0
Scenic    0.25    0.333    0.5     1.0
```

**Eigenvector Weights:** Safety=46.7%, Weather=26.2%, Accessibility=16.0%, Scenic=11.1%
**Consistency Ratio:** CR = 0.017 (Valid, < 0.10)
