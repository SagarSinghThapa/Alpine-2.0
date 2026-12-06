# Chapter 7: Results & Outputs

## 7.1 Dashboard Screens

### 7.1.1 Landing Page
- Hero banner with gradient background and mountain watermark
- Dark mode toggle in sidebar
- Hill station selector (5 stations) with travel month selector
- Architecture explainer in collapsible sidebar section
- RUN ANALYSIS button (primary, full-width)

### 7.1.2 Results — Header Cards
After analysis, four glass-morphic info cards display:
- 📍 **Station Name** (e.g., Manali)
- 📅 **Month** (e.g., February)
- ⛰️ **Elevation** (e.g., 2050m)
- 🧭 **Coordinates** (e.g., 32.24, 77.19)

### 7.1.3 Suitability Altimeter
An animated SVG gauge displaying:
- Score (0–100) with animated needle rotation
- Colour-coded verdict: SAFE (green), CAUTION (yellow), HAZARDOUS (red)
- Pulsing verdict text animation

### 7.1.4 AHP Criteria Cards
Four sub-score cards showing Safety, Weather, Accessibility, and Scenic scores with their AHP weighting percentages.

### 7.1.5 Tab: Terrain Analysis
- **Donut chart** (Plotly pie with 55% hole) showing 6-class terrain mix
- **Feature distribution** — horizontal bar chart for each class percentage
- **Satellite image** thumbnail from the analysed GeoTIFF

### 7.1.6 Tab: AHP Breakdown
- **Radar chart** overlaying sub-scores (filled) with AHP weights (dotted)
- **Consistency ratio** display with validity indicator
- **Decision weight expanders** showing per-criterion scoring logic with reasons

### 7.1.7 Tab: Satellite Map
- **Folium map** with Google Satellite Hybrid tiles
- Terrain classification overlay rectangle
- Interactive popup with terrain percentages
- Layer control (satellite + topographic)

### 7.1.8 Tab: Safety Heatmap
- **8×8 safety grid** overlaid on satellite imagery
- Colour-coded cells: green (safe) → red (hazardous)
- Click any cell for popup with safety score and terrain breakdown
- Center marker with overall verdict

### 7.1.9 Tab: Historical Validation
- **Horizontal bar chart** showing baseline variance per class
- Anomaly alerts (red banners for >10% deviation)
- **12-month trend lines** for all terrain classes

### 7.1.10 Tab: Pipeline Trace
- **Full execution log** as a styled HTML table
- Timestamp, stage badge (colour-coded), event action, detail context
- Stages: INGESTION → VISION → AHP → VALIDATION → MAP

## 7.2 Quantitative Results Summary

### Station Comparison — January Analysis

| Station | Snow% | Cloud% | Forest% | Score | Verdict |
|---------|-------|--------|---------|-------|---------|
| **Manali** | 62.4% | 3.0% | 11.2% | 20.4 | 🔴 HAZARDOUS |
| **Darjeeling** | 2.5% | ~25% | 38.2% | 76.6 | 🟢 SAFE |
| **Ooty** | 0.0% | ~14% | ~48% | ~82 | 🟢 SAFE |

### Snow-Cloud Disambiguation Accuracy

| Test | Before Tuning | After Tuning | Improvement |
|------|--------------|-------------|-------------|
| Darjeeling Jan snow | 5.1% | 2.5% | ✅ −51% reduction |
| Manali Feb cloud | 39.2% | 3.0% | ✅ −92% reduction |
| Manali Feb snow | ~12% | 62.4% | ✅ +420% increase |
| Ooty Jan snow | 0% | 0% | ✅ Maintained |

## 7.3 AHP Scoring Breakdown — Manali February Example

| Criterion | Score | Weight | Weighted | Reason |
|-----------|-------|--------|----------|--------|
| Safety | 10.0 | 46.6% | 4.66 | Snow 62% > 40% → −70 |
| Weather | 25.0 | 27.7% | 6.93 | Snow > 40% → Cap 25; Cloud > 25% → −25 |
| Accessibility | 25.0 | 16.1% | 4.03 | Snow > 30% → −50 |
| Scenic | 50.0 | 9.6% | 4.80 | Snow 5-30% → +20; (but actual snow 62%) |
| **Final** | | | **20.4** | **HAZARDOUS** |

## 7.4 Pipeline Trace — Manali February

| Stage | Event | Detail |
|-------|-------|--------|
| INGESTION | File Found | Loading manali_2.tif |
| INGESTION | Band Info | 8 bands detected |
| INGESTION | NDSI Computed | mean=-0.070, range [-0.5, 0.3] |
| INGESTION | NDVI Computed | mean=0.071 → low vegetation |
| INGESTION | Cloud Mask | 39.2% pixels flagged |
| VISION | Swin-T Output | forest:0.164, snow_ice:0.200, cloud:0.164 |
| VISION | Spectral Gate | GATE ACTIVE (snow suppressed → cloud) |
| VISION | Snow Prior | raw=0.90 × susceptibility=1.00 → effective=0.900 |
| VISION | Season Context | deep_winter=True, ndsi_strategy=bypass |
| VISION | **Cloud Mask Bypassed** | **39.2% reclassified via seasonal pixel analysis** |
| VISION | Pixel Analysis | snow=62.4%, cloud=0.0%, forest=18.7% |
| VISION | Deep Winter Mode | All bright pixels at 2050m → Snow |
| VISION | Rule Triggered | Snow raised → 62.4% |
| VISION | Rule Triggered | Cloud capped → 3.0% |

## 7.5 Satellite Data Coverage

| Station | Files Available | Months Covered | Total Size |
|---------|----------------|----------------|------------|
| Manali | 9 files | Jan, Feb, Mar, Jun, Aug, Sep, Oct, Nov, Dec | ~8.8 GB |
| Darjeeling | 2 files | Jan, Aug | ~289 MB |
| Ooty | 2 files | Jan, Aug | ~110 MB |
| Munsyari | 1 file | Sep | ~9.2 GB |
| **Total** | **14 files** | | **~18.4 GB** |
