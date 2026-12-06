# Phase 3: UDM2 Processing and Cloud/Snow Quality Assessment - Research

**Researched:** 2026-11-20  
**Domain:** Remote Sensing Atmospheric Quality Assessment, PlanetScope UDM2 Usability Masks, Cloud/Snow Spectral Disambiguation, Geospatial Manifest Engineering  
**Confidence:** HIGH  

---

<user_constraints>
## User Constraints & Architectural Directives (from 03-CONTEXT.md)

### Locked Architectural Decisions
- **D-01 (Verified PlanetScope UDM2 Band Mapping):** UDM2 rasters are 8-band byte images adhering strictly to PlanetScope SuperDove specifications:
  - Band 1: `clear` ($1 = \text{clear}, 0 = \text{not clear}$)
  - Band 2: `snow` ($1 = \text{snow/ice}, 0 = \text{no snow}$)
  - Band 3: `shadow` ($1 = \text{cloud shadow}, 0 = \text{no shadow}$)
  - Band 4: `light_haze` ($1 = \text{light haze}, 0 = \text{no light haze}$)
  - Band 5: `heavy_haze` ($1 = \text{heavy haze}, 0 = \text{no heavy haze}$)
  - Band 6: `cloud` ($1 = \text{cloud}, 0 = \text{no cloud}$)
  - Band 7: `confidence` ($0\text{--}100$ integer classification confidence score)
  - Band 8: `unusable_data` (UDM1 legacy bitmask / unusable data flag)
  - Values are interpreted as non-zero boolean flags. UDM1 legacy bitmask is secondary to UDM2 multispectral quality bands.
- **D-02 (Separation of Quality from Terrain Truth):** UDM2 represents observational conditions and atmospheric interference, NOT verified terrain ground truth.
  - UDM2 Band 2 (`snow`) is an algorithmic indicator of high visible/NIR surface reflectance; it must NEVER be treated as unverified terrain ground truth without validation suite consensus or human review.
  - UDM2 Band 6 (`cloud = 0`) does NOT prove that an observation is cloud-free (e.g. thin cirrus or sub-pixel cloud fringes).
  - Raw UDM2 bands must never be fed directly into terrain classification neural network input layers.
- **D-03 (Explicit UNKNOWN / Missing UDM2 Handling):** 12 of the 17 legacy composite scenes lack UDM2 rasters.
  - The processor explicitly outputs `quality_status = "UNKNOWN_NO_UDM2"`, sets `has_udm2 = False`, and assigns `NaN` or `None` to atmospheric fractions (`cloud_fraction`, `snow_fraction`, `shadow_fraction`, `haze_fraction`).
  - Missing masks are never assumed to be "clear" or "all-valid".
  - Configurable fallback criteria (e.g. GDAL dataset validity mask, valid pixel ratio $\ge 0.95$) govern ingestion of non-UDM2 scenes without silent failure.
- **D-04 (Per-Patch Quality Metric Specification):** For every $224 \times 224$ patch window, the quality processor computes:
  - `valid_fraction`: $\text{mean}(\text{image\_valid} \land (\text{clear} \lor \text{snow}) \land \neg(\text{cloud} \lor \text{shadow} \lor \text{haze} \lor \text{black\_rgb}))$.
  - `cloud_fraction`: $\text{mean}(\text{cloud} \land \text{image\_valid})$.
  - `snow_fraction`: $\text{mean}(\text{snow} \land \text{image\_valid})$.
  - `shadow_fraction`: $\text{mean}(\text{shadow} \land \text{image\_valid})$.
  - `haze_fraction`: $\text{mean}((\text{light\_haze} \lor \text{heavy\_haze}) \land \text{image\_valid})$.
  - `nodata_fraction`: $\text{mean}(\neg\text{image\_valid} \lor \text{black\_rgb})$.
  - `mean_confidence`: average score of Band 7 over valid image pixels.
- **D-05 (Multi-Pool Classification & Cloud Pool Preservation):** Rather than binary accept/reject, patches are partitioned into distinct operational pools:
  - `ACCEPTED_CLEAR`: High valid fraction ($\ge 0.95$), minimal atmospheric degradation (`cloud <= 0.05`, `haze <= 0.10`, `shadow <= 0.05`).
  - `ACCEPTED_SNOW_CANDIDATE`: High valid fraction ($\ge 0.95$) with substantial snow indication (`snow_fraction >= 0.50`, `cloud <= 0.05`).
  - `CLOUD_TRAINING_POOL`: Patches with significant cloud cover (`cloud_fraction >= 0.20`). Preserved specifically to train the neural network's cloud-detection head and suppress cloud-to-snow false positives.
  - `MIXED_UNCERTAIN_POOL`: Patches with moderate haze, ambiguous cloud, or conflicting spectral signals, prioritized for human review (Phase 4).
  - `REJECTED_NODATA_OR_SHADOW`: Patches dominated by raster borders, NoData fill ($> 0.05$), or heavy cloud shadows.
- **D-06 (Mixed Snow/Cloud Disambiguation Protocol):** High-altitude mountain terrain exhibits severe co-occurring snow and cloud ambiguity.
  - Compute a `snow_cloud_ratio` and explicitly flag patches where both `snow_fraction > 0.10` and `cloud_fraction > 0.10` as `MIXED_SNOW_CLOUD`.
  - These patches are marked with an ambiguity flag and quarantined from pure single-class loss sets until validated in Phase 4.
- **D-07 (Policy-Driven Quality Criteria):** Thresholds are encapsulated in a Pydantic configuration model (`UDM2QualityPolicy`) rather than hardcoded.
- **D-08 (Versioned Artifacts & Non-Destructive Storage):** Legacy `patch_manifest_v1.csv` is preserved as an immutable reference. Phase 3 produces `patch_manifest_v2.json`/`.csv` and `quality_report_v2.json`. Checkpoints, frozen labels, and GeoTIFFs remain untouched.
- **D-09 (Loader Contract Alignment):** Seamless integration with Phase 2 `GeospatialPatchDataset` item contract.
- **D-10 (Non-Blocking Multiprocessing Profiling Note):** Phase 2 DataLoader multiprocessing IPC overhead recorded for steady-state profiling in Phase 7/13. Does not block Phase 3.

</user_constraints>

---

## 1. Physical & Remote Sensing Foundations of UDM2

### PlanetScope UDM2 Architecture
PlanetScope Usable Data Mask 2.0 (UDM2) is generated by Planet using a deep convolutional neural network (CNN) operating on the 8-band SuperDove surface reflectance asset.
The raster contains 8 bands of `uint8` data, geometrically co-registered pixel-for-pixel with the surface reflectance image:

| Band | Layer Name | Physical Interpretation | Value Encoding | Range / Valid Mask |
| :---: | :--- | :--- | :---: | :---: |
| **1** | `clear` | Surface unobstructed by clouds, haze, or cloud shadows | Binary flag | 0 = false, 1 = true |
| **2** | `snow` | High visible/NIR reflectance indicating snow or glacial ice | Binary flag | 0 = false, 1 = true |
| **3** | `shadow` | Cloud shadow obscuring surface illumination | Binary flag | 0 = false, 1 = true |
| **4** | `haze_light` | Optically thin aerosols or water vapor allowing partial surface observation | Binary flag | 0 = false, 1 = true |
| **5** | `haze_heavy` | Dense haze significantly perturbing surface reflectance | Binary flag | 0 = false, 1 = true |
| **6** | `cloud` | Optically thick cloud cover obscuring terrain | Binary flag | 0 = false, 1 = true |
| **7** | `confidence` | Algorithmic classification confidence percentage | Integer percent | 0 – 100 |
| **8** | `udm1` | Legacy unusable data mask (rectification, black-fill, saturation) | Binary bitmask | 0 = usable, 1 = unusable |

Empirical inspection of `satellite_data/manali/2026/01_jan/strips/8547043/composite_udm2.tif` confirms exact match:
- Dimensions: $4747 \times 4443$, 8 bands, `uint8` dtype.
- Embedded GDAL band descriptions: `('clear', 'snow', 'shadow', 'haze_light', 'haze_heavy', 'cloud', 'confidence', 'udm1')`.

### The Mountain Remote Sensing Problem: Snow vs Cloud Confusion
In standard optical remote sensing (e.g. Sentinel-2 MSI or Landsat 8/9 OLI), snow and clouds are cleanly separated using Short-Wave Infrared (SWIR, 1.6 $\mu\text{m}$ / 2.2 $\mu\text{m}$) via the Normalized Difference Snow Index:
$$\text{NDSI} = \frac{\rho_{\text{Green}} - \rho_{\text{SWIR}}}{\rho_{\text{Green}} + \rho_{\text{SWIR}}}$$
Because liquid water and ice strongly absorb SWIR while clouds reflect SWIR, snow exhibits high NDSI ($\ge 0.4$) while clouds exhibit low or negative NDSI.

**Crucial PlanetScope Limitation:** PlanetScope SuperDove has 8 optical bands spanning 431 nm to 885 nm (Coastal Blue to NIR). **It has zero SWIR bands.**
Consequently, Planet's UDM2 algorithm must rely on spatial context, texture, and subtle visible-to-NIR spectral slopes to distinguish snow from cloud:
1. **High Elevation False Clouds:** High-reflectance fresh powder snow on steep Himalayan ridges often gets misclassified by UDM2 as `cloud`.
2. **False Clear / False Snow over Thin Cirrus:** Thin, semi-transparent cirrus clouds over cold mountain ridges often lack sharp textural edges and get misclassified by UDM2 as `snow` or `clear`.
3. **Historical Evidence from Phase 6.4:** When UDM2 pseudo-labels were trusted uncritically in Phase 6.4, 74 cloud patches were predicted as snow, causing snow precision to collapse to **10.59%**.
4. **Conclusion:** UDM2 is a valuable atmospheric triage tool, but it is **not** ground truth. Decoupling UDM2 from terrain labels is essential to scientific integrity.

---

## 2. Brownfield Code Audit & Modernization Strategy

### 1. `alpine_explorer/core/udm2_processor.py` (Current Legacy Code)
- **Strengths:**
  - Opens image and UDM2 in parallel using windowed reads.
  - Verifies geometric alignment (`width`, `height`, `crs`, `transform`, `count >= 8`).
  - Reads bands 1–6 (`clear`, `snow`, `shadow`, `light_haze`, `heavy_haze`, `cloud`).
  - Computes `image_valid` via `image.dataset_mask()` and checks `black_rgb = np.all(rgb == 0)`.
- **Deficiencies:**
  - Hardcodes static logic; no configurable policy object.
  - Crashes if UDM2 does not exist (`FileNotFoundError`). Does not support composite scenes lacking UDM2.
  - Does not read Band 7 (`confidence`) or Band 8 (`udm1`).
  - Discards cloudy patches rather than categorizing them for the cloud training pool.
  - Lacks batch processing capabilities and structured Pydantic models.

### 2. `alpine_explorer/scratch/phase7/build_patch_manifest.py`
- Built `scratch/phase7/patch_manifest_v1.csv` across the 9 SuperDove strips.
- Harvested 13,834 patches with fields: `patch_id`, `scene_id`, `acquisition_date`, `image_path`, `udm2_path`, `x`, `y`, `width`, `height`, `crs`, `left`, `bottom`, `right`, `top`, `valid_fraction`, `snow_fraction`, `cloud_fraction`, `quality_status`, `candidate_type`, `human_label`, `split`.
- Yielded 9,645 `ACCEPTED`, 4,189 `REJECTED`, 4,590 snow candidates.
- Missing coverage: Did not process or index the 17 composite scenes.

### 3. Modernization Plan for Phase 3
We will modernize `alpine_explorer/core/udm2_processor.py` into a robust, high-performance module and add a manifest generator `alpine_explorer/core/quality_manifest_generator.py`:
- Implement `UDM2QualityPolicy` (Pydantic v2).
- Implement `PatchQualityMetrics` (Pydantic v2).
- Handle missing UDM2 rasters cleanly with `UNKNOWN_NO_UDM2` status and fallback mask logic.
- Support vectorized NumPy calculations for sub-millisecond per-patch processing.
- Generate `patch_manifest_v2.json` / `patch_manifest_v2.csv` and `quality_report_v2.json`.

---

## 3. Atmospheric Quality Metrics & Mathematical Definitions

Let a patch window $W$ have dimensions $H \times W$ (nominally $224 \times 224 = 50,176$ pixels).
Let $M_{\text{valid\_img}} \in \{0, 1\}^{H \times W}$ be the GDAL dataset mask ($M_{\text{valid\_img}} = \mathbb{I}(\text{dataset\_mask} > 0)$).
Let $M_{\text{black}} \in \{0, 1\}^{H \times W}$ be the unharvested black border mask ($M_{\text{black}} = \mathbb{I}(\sum_{c=1}^{C} \text{pixel}_c == 0)$).
Let $B_1 \dots B_8 \in \{0, 1\}^{H \times W}$ be the binary UDM2 layer masks.

### Pixel-Level Validity Equation
A pixel is defined as **atmospherically valid** if and only if it represents true surface data free of atmospheric interference:
$$\text{PixelValid} = M_{\text{valid\_img}} \land \neg M_{\text{black}} \land (B_1 \lor B_2) \land \neg(B_3 \lor B_4 \lor B_5 \lor B_6 \lor B_8)$$

### Patch-Level Atmospheric Fractions
For patches with verified UDM2, the fractions are normalized relative to the total patch area ($N = H \times W$):
1. **Valid Fraction:**
   $$\text{valid\_fraction} = \frac{1}{N} \sum_{i,j} \text{PixelValid}_{i,j}$$
2. **Cloud Fraction:**
   $$\text{cloud\_fraction} = \frac{1}{N} \sum_{i,j} (B_{6, i,j} \land M_{\text{valid\_img}, i,j})$$
3. **Snow Fraction:**
   $$\text{snow\_fraction} = \frac{1}{N} \sum_{i,j} (B_{2, i,j} \land M_{\text{valid\_img}, i,j})$$
4. **Shadow Fraction:**
   $$\text{shadow\_fraction} = \frac{1}{N} \sum_{i,j} (B_{3, i,j} \land M_{\text{valid\_img}, i,j})$$
5. **Haze Fraction:**
   $$\text{haze\_fraction} = \frac{1}{N} \sum_{i,j} ((B_{4, i,j} \lor B_{5, i,j}) \land M_{\text{valid\_img}, i,j})$$
6. **NoData Fraction:**
   $$\text{nodata\_fraction} = \frac{1}{N} \sum_{i,j} (\neg M_{\text{valid\_img}, i,j} \lor M_{\text{black}, i,j})$$
7. **Mean Confidence:**
   $$\text{mean\_confidence} = \frac{\sum_{i,j} B_{7, i,j} \cdot \mathbb{I}(M_{\text{valid\_img}, i,j})}{\sum_{i,j} \mathbb{I}(M_{\text{valid\_img}, i,j})}$$

### Missing UDM2 Fallback (For 12 Non-UDM2 Composites)
When $B_1 \dots B_8$ are unavailable:
- $\text{valid\_fraction} = \frac{1}{N} \sum_{i,j} (M_{\text{valid\_img}, i,j} \land \neg M_{\text{black}, i,j})$
- $\text{cloud\_fraction} = \text{NaN}, \quad \text{snow\_fraction} = \text{NaN}, \quad \text{shadow\_fraction} = \text{NaN}$
- $\text{quality\_status} = \text{"UNKNOWN\_NO\_UDM2"}$
- $\text{pool} = \text{"UNVERIFIED\_COMPOSITE\_POOL"}$ if $\text{valid\_fraction} \ge \text{min\_valid\_fraction}$ else $\text{"REJECTED\_NODATA"}$.

---

## 4. Multi-Pool Triage Logic & Ambiguity Resolution

Patches are partitioned into mutually exclusive operational pools governed by `UDM2QualityPolicy`:

```mermaid
flowchart TD
    Start["Patch Specification (224x224)"] --> HasUDM{"Has UDM2?"}
    
    HasUDM -- No --> CheckNoDataNoUDM{"valid_fraction >= min_valid?"}
    CheckNoDataNoUDM -- Yes --> PoolNoUDM["UNVERIFIED_COMPOSITE_POOL<br>(quality_status = UNKNOWN_NO_UDM2)"]
    CheckNoDataNoUDM -- No --> PoolRej1["REJECTED_NODATA_OR_SHADOW"]
    
    HasUDM -- Yes --> CheckNoData{"nodata_fraction > max_nodata OR shadow > max_shadow?"}
    CheckNoData -- Yes --> PoolRej2["REJECTED_NODATA_OR_SHADOW"]
    
    CheckNoData -- No --> CheckCloudPool{"cloud_fraction >= min_cloud_pool (0.20)?"}
    CheckCloudPool -- Yes --> PoolCloud["CLOUD_TRAINING_POOL<br>(Preserved for cloud-detection training)"]
    
    CheckCloudPool -- No --> CheckMixed{"snow > 0.10 AND cloud > 0.10?"}
    CheckMixed -- Yes --> PoolMixed["MIXED_UNCERTAIN_POOL<br>(Ambiguity flagged for Phase 4 human audit)"]
    
    CheckMixed -- No --> CheckValid{"valid_fraction >= min_valid (0.95)?"}
    CheckValid -- Yes --> CheckSnow{"snow_fraction >= min_snow (0.50)?"}
    CheckSnow -- Yes --> PoolSnow["ACCEPTED_SNOW_CANDIDATE<br>(High valid fraction with snow indication)"]
    CheckSnow -- No --> PoolClear["ACCEPTED_CLEAR<br>(Clean terrain surface observation)"]
    
    CheckValid -- No --> PoolUncertain["MIXED_UNCERTAIN_POOL<br>(Haze / Partial Artifact)"]
```

### Critical Cloud Pool Rationale
In Phase 6.4, an extreme class imbalance occurred where cloud samples were under-represented or conflated with snow. By deliberately capturing and preserving the `CLOUD_TRAINING_POOL` ($\ge 20\%$ cloud cover), Phase 6 model training has explicit negative examples for snow and positive examples for cloud, directly mitigating the 74-sample cloud-to-snow false positive failure mode.

---

## 5. Performance, Throughput, and Memory Strategy

### Computational Cost Analysis
- Strip rasters are ~4,700 $\times$ ~4,400 pixels ($~20.7\text{ Mpixels}$).
- A full grid of non-overlapping $224 \times 224$ patches across a strip yields ~380–400 patches.
- Across 9 SuperDove strips, there are exactly 13,834 patch coordinates.
- Performing $13,834$ individual windowed reads of 8 bands takes ~15–25 seconds if file handles remain open via `WorkerHandleCache`.
- Computing vectorized NumPy operations on a $(8, 224, 224)$ `uint8` array takes $\approx 0.12\text{ ms}$ per patch on CPU.
- Total processing time for 13,834 patches:
  $$13,834 \times 0.0015\text{ s (read + compute)} \approx 20\text{--}30\text{ seconds}$$
- RAM footprint during manifest generation: less than **250 MB** system RAM because only $224 \times 224$ windows are held in memory at any given time.

### Versioned Storage Layout
The outputs will be saved to:
```
alpine_explorer/
  data/
    manifests/
      patch_manifest_v2.json   # Full structured Pydantic records
      patch_manifest_v2.csv    # Flattened table for tabular data analysis
      quality_report_v2.json   # Summary metrics, pool breakdowns, and per-strip distributions
```
The legacy manifest `alpine_explorer/scratch/phase7/patch_manifest_v1.csv` is preserved unmodified.

---

## 6. Implementation Plans Formulation

Based on the research and locked decisions, Phase 3 decomposes cleanly into two waves:

- **Plan 03-01 (Wave 1): Core Quality Processing Engine & Policy Architecture**
  - Implement `UDM2QualityPolicy`, `PatchQualityMetrics`, and `UDM2Processor` in `alpine_explorer/core/udm2_processor.py`.
  - Implement verified 8-band UDM2 parsing, vectorized mask operations, missing UDM2 handling, and multi-pool categorization.
  - Implement unit verification tests in `tests/test_udm2_quality.py`.

- **Plan 03-02 (Wave 2): Batch Manifest Generator, Quality Reporting & Scientific Audit**
  - Implement batch manifest generator in `alpine_explorer/core/quality_manifest_generator.py`.
  - Process all registered strips and composites into `patch_manifest_v2.json`, `patch_manifest_v2.csv`, and `quality_report_v2.json`.
  - Expand test suite to verify 100% test pass rate, asset preservation, and cloud pool integrity.
