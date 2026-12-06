# Chapter 9: References & Appendices

## 9.1 References

### Research Papers
1. Liu, Z., Lin, Y., Cao, Y., et al. (2021). "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows." *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pp. 10012-10022. DOI: 10.1109/ICCV48922.2021.00986

2. Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. (2021). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." *International Conference on Learning Representations (ICLR)*.

3. Saaty, T. L. (1980). "The Analytic Hierarchy Process: Planning, Priority Setting, Resource Allocation." *McGraw-Hill*.

4. Hall, D. K., Riggs, G. A., & Salomonson, V. V. (1995). "Development of methods for mapping global snow cover using moderate resolution imaging spectroradiometer data." *Remote Sensing of Environment*, 54(2), 127-140.

5. Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). "Focal Loss for Dense Object Detection." *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, pp. 2980-2988.

6. Tucker, C. J. (1979). "Red and photographic infrared linear combinations for monitoring vegetation." *Remote Sensing of Environment*, 8(2), 127-150. (NDVI)

### Technical Documentation
7. Microsoft Research. "Swin Transformer — Hugging Face Model Card." https://huggingface.co/microsoft/swin-tiny-patch4-window7-224

8. Planet Labs. "SuperDove Satellite Constellation — Technical Specifications." https://www.planet.com/products/monitoring/

9. Rasterio Documentation. "Python library for reading and writing geospatial raster data." https://rasterio.readthedocs.io/

10. PyTorch Documentation. "An open source machine learning framework." https://pytorch.org/docs/

11. Streamlit Documentation. "The fastest way to build data apps in Python." https://docs.streamlit.io/

12. Folium Documentation. "Python data wrangling for Leaflet.js maps." https://python-visualization.github.io/folium/

13. Plotly Documentation. "Interactive graphing library for Python." https://plotly.com/python/

---

## 9.2 Appendix A: Glossary

| Term | Definition |
|------|-----------|
| **AHP** | Analytic Hierarchy Process — multi-criteria decision-making method using pairwise comparisons |
| **CRS** | Coordinate Reference System — defines how geographic coordinates are mapped to a surface |
| **Deep Winter Mode** | System state when snow_prior ≥ 0.6 AND elevation ≥ 1800m; bypasses cloud mask |
| **GeoTIFF** | Georeferenced TIFF image format standard for geospatial raster data |
| **NDSI** | Normalized Difference Snow Index — spectral index discriminating snow from cloud |
| **NDVI** | Normalized Difference Vegetation Index — spectral index measuring vegetation health |
| **NIR** | Near-Infrared — electromagnetic band (~865nm) used as SWIR proxy |
| **Patch Token** | A sub-image region processed as a single token in Vision Transformers |
| **Snow Susceptibility** | Per-station factor (0–1) indicating geographic likelihood of snow |
| **Sobel Operator** | Discrete differentiation operator for edge detection in images |
| **Spectral Gate** | NDSI-based logit modification that suppresses snow prediction for low-NDSI images |
| **Swin-T** | Swin Transformer Tiny variant — hierarchical vision transformer with shifted windows |
| **SWIR** | Short-Wave Infrared (~1.6μm) — the ideal band for snow detection (absent in SuperDove) |

## 9.3 Appendix B: Abbreviations

| Abbreviation | Full Form |
|-------------|-----------|
| AHP | Analytic Hierarchy Process |
| CI | Consistency Index |
| CR | Consistency Ratio |
| CRS | Coordinate Reference System |
| CSV | Comma-Separated Values |
| DEM | Digital Elevation Model |
| DSM | Digital Surface Model |
| GELU | Gaussian Error Linear Unit |
| GeoTIFF | Geographic Tagged Image File Format |
| GPU | Graphics Processing Unit |
| HSE | Hill Station Explorer |
| ML | Machine Learning |
| NDSI | Normalized Difference Snow Index |
| NDVI | Normalized Difference Vegetation Index |
| NIR | Near-Infrared |
| RGB | Red Green Blue |
| RI | Random Index (AHP consistency) |
| SWIR | Short-Wave Infrared |
| TIFF | Tagged Image File Format |
| UML | Unified Modelling Language |
| ViT | Vision Transformer |

## 9.4 Appendix C: Hill Station Database

### Manali, Himachal Pradesh
- **Coordinates:** 32.2396°N, 77.1887°E
- **Elevation:** 2,050m
- **Snow Susceptibility:** 1.0 (Western Himalayas — heavy snowfall)
- **`can_snow`:** True
- **Baseline January:** Forest 18%, Snow 50%, Water 8%, Urban 7%, Barren 10%, Cloud 7%

### Shimla, Himachal Pradesh
- **Coordinates:** 31.1048°N, 77.1734°E
- **Elevation:** 2,276m
- **Snow Susceptibility:** 0.7 (moderate snowfall)
- **`can_snow`:** True

### Munsyari, Uttarakhand
- **Coordinates:** 30.0668°N, 80.2381°E
- **Elevation:** 2,200m
- **Snow Susceptibility:** 1.0 (heavy snowfall)
- **`can_snow`:** True

### Darjeeling, West Bengal
- **Coordinates:** 27.0360°N, 88.2627°E
- **Elevation:** 2,042m
- **Snow Susceptibility:** 0.05 (Eastern Himalayas — snow extremely rare)
- **`can_snow`:** True (technically possible but capped aggressively)
- **Baseline January:** Forest 40%, Snow 1%, Water 10%, Urban 14%, Barren 10%, Cloud 25%

### Ooty, Tamil Nadu
- **Coordinates:** 11.4102°N, 76.6950°E
- **Elevation:** 2,240m
- **Snow Susceptibility:** 0.0 (tropical — snow physically impossible)
- **`can_snow`:** False

## 9.5 Appendix D: AHP Comparison Matrix

```
         Safety  Weather  Access  Scenic
Safety    1.000   2.000   3.000   4.000
Weather   0.500   1.000   2.000   3.000
Access    0.333   0.500   1.000   2.000
Scenic    0.250   0.333   0.500   1.000
```

**Eigenvector (Priority Weights):**
- Safety: 0.467 (46.7%)
- Weather: 0.262 (26.2%)
- Accessibility: 0.160 (16.0%)
- Scenic: 0.111 (11.1%)

**λ_max = 4.051, CI = 0.017, RI = 0.90, CR = 0.019 (Valid: < 0.10)**

## 9.6 Appendix E: Seasonal Snow Prior Table

| Month | Prior | Description |
|-------|-------|-------------|
| January | 1.0 | Peak snow |
| February | 0.9 | Heavy snow |
| March | 0.6 | Moderate snow |
| April | 0.3 | Melting |
| May | 0.05 | Rare at ≤3000m |
| June | 0.0 | Monsoon, no snow |
| July | 0.0 | Monsoon |
| August | 0.0 | Monsoon |
| September | 0.0 | Monsoon ending |
| October | 0.1 | Early accumulation |
| November | 0.4 | Pre-winter |
| December | 0.8 | Winter onset |

## 9.7 Appendix F: Source Code Statistics

| File | Lines | Size | Purpose |
|------|-------|------|---------|
| terrain_classifier.py | 811 | 41 KB | Core inference + validation |
| app.py | 460 | 24 KB | Streamlit dashboard |
| failure_analysis.py | 491 | 20 KB | Model diagnostics |
| train.py | 311 | 13 KB | Training scaffold |
| map_renderer.py | 281 | 12 KB | Folium map generation |
| validation_suite.py | 196 | 7 KB | Accuracy evaluation |
| loss.py | 177 | 8 KB | Dynamic Focal Loss |
| tif_loader.py | 160 | 8 KB | GeoTIFF ingestion |
| ahp_engine.py | 156 | 6 KB | AHP scoring |
| config.py | 134 | 6 KB | Configuration database |
| Other files | ~148 | ~3 KB | Tests, utilities, logger |
| **Total** | **~2,947** | **~152 KB** | **18 Python source files** |
