# Chapter 5: Implementation

## 5.1 Development Environment

| Component | Specification |
|-----------|--------------|
| **Operating System** | Windows 11 |
| **IDE** | Visual Studio Code |
| **Python** | 3.13 (venv-based isolation) |
| **GPU** | CUDA-capable (optional; CPU fallback supported) |
| **Version Control** | Git (GitHub repository: SagarSinghThapa/Alpine-Explorer) |

## 5.2 Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **RAM** | 8 GB | 16 GB |
| **Storage** | 20 GB (satellite data can exceed 9 GB per file) | 50 GB SSD |
| **GPU** | Not required (CPU inference) | NVIDIA GPU with CUDA support |
| **Network** | Required for initial model download | — |

## 5.3 Software Dependencies

| Library | Purpose |
|---------|---------|
| `streamlit` | Reactive web dashboard framework |
| `torch` + `torchvision` | Deep learning inference and image transforms |
| `transformers` | Hugging Face Swin Transformer model loading |
| `Pillow` | Image format conversion and resizing |
| `folium` + `streamlit-folium` | Interactive satellite maps |
| `plotly` | Interactive charts (pie, radar, bar) |
| `numpy` | Array operations and spectral index computation |
| `rasterio` | GeoTIFF reading and CRS extraction |
| `scipy` | Sobel convolution for edge detection |
| `requests` | HTTP utilities |

## 5.4 Code Structure

```
alpine_explorer/                    # Root application directory
├── app.py                         # Streamlit dashboard (460 lines)
├── config.py                      # Configuration database (134 lines)
├── requirements.txt               # Python dependencies
├── assets/
│   └── logo.jpg                   # Application logo
├── satellite_data/                # GeoTIFF imagery store
│   ├── manali_1.tif .. manali_12.tif
│   ├── darjeeling_1.tif, darjeeling_8.tif
│   ├── ooty_1.tif, ooty_8.tif
│   └── munsyari_9.tif
├── core/                          # Core pipeline modules
│   ├── __init__.py
│   ├── terrain_classifier.py      # Swin-T + Validation (811 lines)
│   ├── tif_loader.py              # GeoTIFF ingestion (160 lines)
│   ├── satellite_data.py          # Data pipeline orchestrator (32 lines)
│   ├── ahp_engine.py              # AHP scoring engine (156 lines)
│   ├── historical_engine.py       # Baseline validator (37 lines)
│   ├── map_renderer.py            # Folium map builder (281 lines)
│   ├── pipeline_logger.py         # Centralised logger (21 lines)
│   ├── loss.py                    # Dynamic Focal Loss (177 lines)
│   └── train.py                   # Training scaffold (311 lines)
├── validation_suite.py            # Patch extraction + accuracy eval (196 lines)
├── failure_analysis.py            # Model diagnostics (491 lines)
├── test_class.py                  # Classifier smoke test
├── test_loader.py                 # Loader smoke test
└── test_model.py                  # Model smoke test
```

**Total source code:** ~2,947 lines of Python across 18 files.

## 5.5 Core Algorithms

### 5.5.1 Algorithm 1: Absolute Normalisation (TifLoader)

Dynamic scaling (dividing by brightest pixel) was rejected because specular glare arbitrarily reduces brightness of darker images. Instead:

```
Input: 16-bit GeoTIFF array A with values in [0, 65535]
Output: 8-bit RGB array A' in [0, 255]

1. CEILING ← 10000.0       // Standard 100% surface reflectance
2. A_clipped ← clip(A, 0, CEILING)
3. A' ← (A_clipped / CEILING × 255).astype(uint8)
4. Return A'
```

**Rationale:** The 10,000 ceiling preserves physical inter-seasonal brightness differences. Summer images with low albedo (forests) remain dark; winter images with high albedo (snow) remain bright.

### 5.5.2 Algorithm 2: NDSI Computation

```
Input: Green band (B4), NIR band (B8) as float32 arrays
Output: NDSI map in [-1, +1]

1. denom ← Green + NIR
2. For each pixel (y, x):
     If denom[y,x] > 0:
         NDSI[y,x] ← (Green[y,x] - NIR[y,x]) / denom[y,x]
     Else:
         NDSI[y,x] ← 0.0
3. Return NDSI
```

### 5.5.3 Algorithm 3: Spectral Gate (Snow-Cloud Logit Suppression)

```
Input: logits (B, 6), mean_ndsi (B,)
Output: gated logits (B, 6)
Parameters: threshold=0.4, suppression=0.95

1. gate ← (mean_ndsi < threshold).float()      // 1 if NOT snow, 0 otherwise
2. snow_logit ← logits[:, 1]                    // snow_ice index = 1
3. suppress_amount ← snow_logit × suppression
4. logits[:, 1] -= gate × suppress_amount        // Suppress snow
5. logits[:, 5] += gate × suppress_amount        // Redirect to cloud
6. Return logits
```

### 5.5.4 Algorithm 4: AHP Eigenvector Computation

```
Input: Pairwise comparison matrix A (4×4)
Output: Priority weight vector W (4,)

1. col_sums ← A.sum(axis=0)
2. A_norm ← A / col_sums                    // Column normalisation
3. W ← A_norm.mean(axis=1)                  // Row-wise mean = eigenvector
4. // Consistency check:
5. AW ← A × W
6. λ_max ← mean(AW / W)
7. CI ← (λ_max - n) / (n - 1)              // n=4 criteria
8. CR ← CI / RI                             // RI=0.90 for n=4
9. Assert CR < 0.10                          // Consistency validated
10. Return W
```

**Computed Weights:** Safety=0.467, Weather=0.262, Accessibility=0.160, Scenic=0.111

### 5.5.5 Algorithm 5: Geographic Validation Layer

```
Input: raw_probs (dict), pixel_ratios, station_config
Output: corrected_probs (dict)

1. can_snow ← station.can_snow
2. susceptibility ← station.snow_susceptibility

3. If NOT can_snow AND raw_probs["snow_ice"] > 0:
     raw_probs["cloud"] += raw_probs["snow_ice"]
     raw_probs["snow_ice"] ← 0

4. Elif susceptibility < 0.2:
     max_snow ← susceptibility × 0.5
     If raw_probs["snow_ice"] > max_snow:
         excess ← raw_probs["snow_ice"] - max_snow
         raw_probs["cloud"] += excess
         raw_probs["snow_ice"] ← max_snow

5. // Similar rules for cloud, forest, water corrections...
6. // Lock corrected values, redistribute remaining proportionally
7. Normalise to sum = 1.0
8. Return corrected_probs
```

## 5.6 Key Implementation Details

### 5.6.1 Early Fusion — 4-Channel Patch Embedding
The standard Swin-T accepts 3-channel RGB input. We replace the patch embedding's Conv2d projection:
```python
new_proj = nn.Conv2d(in_channels=4, ...)  # RGB + NDSI
new_proj.weight[:, :3, :, :] = orig_proj.weight  # Copy pretrained RGB weights
new_proj.weight[:, 3:, :, :] = 0.0               # Zero-init NDSI channel
```
This preserves pretrained ImageNet knowledge for RGB while allowing the NDSI channel to learn task-specific features through fine-tuning.

### 5.6.2 Temporal Embedding — Month Context
A learned 12×96 embedding matrix maps each month (1–12) to a 96-dimensional vector. This vector is broadcast-added to every patch token after patch embedding, injecting seasonal context into every attention computation:
```python
month_vec = self.embedding(month_idx)  # (B, 96)
hidden_states = hidden_states + month_vec.unsqueeze(1)  # broadcast over N patches
```

### 5.6.3 Deep Winter Mode — Cloud Mask Bypass
When `deep_winter = True` (snow_prior ≥ 0.6 AND elevation ≥ 1800m), the cloud mask is bypassed because the NIR-proxy NDSI cannot distinguish snow from cloud:
```python
if cloud_mask_resized is not None and cloud_mask_resized[y, x] == 1:
    if not deep_winter:
        cloud_cnt += 1; continue
    # else: fall through to seasonal pixel analysis
```

### 5.6.4 Dynamic Focal Loss
Extends standard Focal Loss with three context-aware components:
1. **Sobel Edge Weight:** High-gradient pixels boost Snow class weight by 1.5×
2. **Temporal-Elevation Bias:** Winter + high altitude suppresses Cloud alpha by 40%, boosts Snow by 30%
3. **NDSI Confusion Penalty:** Penalises predicting snow with low NDSI, scaled down 60% above 1800m

```python
focal_loss = -alpha_t × (1 - p_t)^γ × log(p_t)  # γ = 2.0
loss = focal_loss + ndsi_penalty_weight × confusion_penalty
```

## 5.7 Configuration Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `NDSI_THRESHOLD` | 0.4 | Below this → suppress snow logit |
| `NDSI_SUPPRESSION` | 0.95 | 95% suppression factor |
| `NDVI_THRESHOLD` | 0.3 | Above this → strong vegetation |
| `CLOUD_BRIGHTNESS_THRESH` | 0.6 | Normalised brightness for cloud flagging |
| `ELEVATION_THRESHOLD` | 1800m | Elevation gate activation |
| `ELEVATION_PENALTY_REDUCTION` | 0.60 | 60% confusion penalty reduction above threshold |
| `RIDGE_SOBEL_THRESHOLD` | 0.15 | Mean Sobel magnitude for ridge detection |
| `RIDGE_ELEVATION_CONTOUR` | 2050m | Elevation for ridge-line override |
| Focal Loss γ | 2.0 | Focusing parameter |
| AHP CR threshold | 0.10 | Maximum consistency ratio |
