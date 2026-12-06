# Chapter 6: Testing & Validation

## 6.1 Testing Strategy

The system employs a multi-layered validation approach combining automated testing, model failure analysis, and empirical browser-based verification.

### Testing Layers
| Layer | Tool/Method | Coverage |
|-------|-----------|----------|
| **Syntax Verification** | `py_compile` on all `.py` files | 100% of source files |
| **Smoke Tests** | `test_class.py`, `test_loader.py`, `test_model.py` | Core pipeline components |
| **Validation Suite** | `validation_suite.py` | Patch extraction + manual labelling + accuracy report |
| **Failure Analysis** | `failure_analysis.py` | Automated model diagnostics across all available imagery |
| **Browser Verification** | Streamlit UI testing | End-to-end user flow validation |

## 6.2 Test Scenarios

### Test Case 1: Manali January (Heavy Snow — Control Case)
| Metric | Expected | Actual | Status |
|--------|----------|--------|--------|
| Dominant Class | Snow_ice | Snow_ice (62.4%) | ✅ PASS |
| Cloud | < 10% | 3.0% | ✅ PASS |
| Verdict | HAZARDOUS | HAZARDOUS (20.4) | ✅ PASS |
| Deep Winter Mode | Active | Active | ✅ PASS |
| Cloud Mask | Bypassed | Bypassed (39.2% reclassified) | ✅ PASS |

### Test Case 2: Darjeeling January (Eastern Himalayas — Snow Rare)
| Metric | Expected | Actual | Status |
|--------|----------|--------|--------|
| Snow_ice | < 3% | 2.5% | ✅ PASS |
| Forest | > 30% | 38.2% | ✅ PASS |
| Verdict | SAFE | SAFE (76.6) | ✅ PASS |
| Susceptibility Cap | Active (0.05) | Active | ✅ PASS |

### Test Case 3: Ooty January (Tropical — Snow Impossible)
| Metric | Expected | Actual | Status |
|--------|----------|--------|--------|
| Snow_ice | 0% | 0.0% | ✅ PASS |
| Geographic Mask | Snow → 0% | Active | ✅ PASS |
| can_snow | False | False | ✅ PASS |

### Test Case 4: Manali February (Cloud Mask Bypass Test)
| Metric | Before Fix | After Fix | Status |
|--------|-----------|-----------|--------|
| Snow_ice | ~12% | 62.4% | ✅ PASS |
| Cloud | 39.2% | 3.0% | ✅ PASS |
| Cloud Mask Status | Applied (incorrect) | Bypassed (correct) | ✅ PASS |

### Test Case 5: Manali June (Summer — No Snow)
| Metric | Expected | Actual | Status |
|--------|----------|--------|--------|
| Snow_ice | < 5% | < 5% | ✅ PASS |
| Summer Suppression | Active | Active | ✅ PASS |

## 6.3 Validation Suite (validation_suite.py)

A purpose-built tool for computing empirical model accuracy:

**Step 1 — Patch Extraction:**
```bash
python validation_suite.py --mode extract --num-patches 100
```
Extracts random 224×224 patches from available GeoTIFFs into `validation_dataset/unlabeled/`.

**Step 2 — Manual Labelling:**
User moves patches into class folders (`snow_ice/`, `forest/`, `cloud/`, etc.).

**Step 3 — Accuracy Evaluation:**
```bash
python validation_suite.py --mode evaluate
```
Generates:
- Overall accuracy percentage
- Per-class precision, recall, F1-score (via `sklearn.metrics.classification_report`)
- Confusion matrix heatmap (via Seaborn)

## 6.4 Model Failure Analysis (failure_analysis.py)

An automated diagnostic tool that runs the model on all available `.tif` files and detects:

| Failure Type | Condition | Severity |
|-------------|-----------|----------|
| `BASELINE_DEVIATION` | Model output deviates > 15% from historical baseline | MEDIUM/HIGH |
| `PIXEL_DISAGREEMENT` | Model output deviates > 20% from pixel-level analysis | MEDIUM/HIGH |
| `SUMMER_SNOW_LEAK` | Snow > 15% when seasonal prior < 0.1 | CRITICAL |
| `WINTER_CLOUD_OVERRIDE` | Cloud > 30% and snow < 15% when prior > 0.5 | CRITICAL |
| `LOW_CONFIDENCE` | Top class probability < 30% | MEDIUM |

**Output:** Text report + interactive HTML report (`failure_report.html`) with:
- Per-scene comparison cards (model vs baseline vs pixel analysis)
- Colour-coded failure badges
- Aggregate failure pattern analysis
- PlanetLabs download recommendations for worst-performing scenes

## 6.5 Edge Cases Tested

| Edge Case | Scenario | Result |
|-----------|----------|--------|
| Missing TIF file | No imagery for requested station/month | Graceful error message, analysis aborted |
| 3-band TIF | GeoTIFF with only RGB bands (no spectral) | Pseudo-NDSI/NDVI fallback via brightness |
| All-black image | Empty/corrupted TIF patch | Skipped during patch extraction |
| Tropical snow | Ooty in January (snow impossible) | `can_snow=False` → Snow forced to 0% |
| Low-susceptibility winter | Darjeeling in January | Susceptibility cap active (2.5% max snow) |
| Heavy winter cloud mask | Manali February (39.2% flagged as cloud) | Deep winter bypass → reclassified as snow |
| Summer bright terrain | Manali June (bright rocks) | Summer suppression → classified as cloud |

## 6.6 Performance Metrics

| Metric | Value |
|--------|-------|
| **Inference Time** | ~5–15 seconds per analysis (CPU) |
| **Model Size** | Swin-Tiny: ~28M parameters (backbone frozen, ~2M trainable) |
| **Memory Usage** | ~1.5 GB (model loading + inference) |
| **GeoTIFF Read Time** | ~1–3 seconds (varies with file size; largest = 9.1 GB) |
| **Dashboard Load Time** | < 2 seconds (Streamlit) |
| **AHP Consistency Ratio** | 0.017 (Valid: < 0.10 threshold) |

## 6.7 Bugs Found & Resolved

| Bug ID | Description | Root Cause | Resolution |
|--------|-------------|-----------|------------|
| B-001 | Snow 5.1% in Darjeeling January | Global snow prior (1.0) applied to all stations | Added per-station `snow_susceptibility` |
| B-002 | Cloud 39.2% in Manali February (image has < 10% cloud) | Cloud mask catches snow pixels (NIR-proxy NDSI can't distinguish) | Deep winter mode bypasses cloud mask |
| B-003 | Sidebar disappears after toggle | Streamlit default collapse behaviour | Injected CSS to force sidebar always expanded |
| B-004 | Safety heatmap blinking | `st_folium` re-render on returned objects | Set `returned_objects=[]` |
| B-005 | Summer clouds classified as snow | No seasonal awareness in pixel analysis | Added `SEASONAL_SNOW_PRIOR` + temporal gating |
