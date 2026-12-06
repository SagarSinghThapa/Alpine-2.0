---
last_mapped_commit: b523a718ca05a0e5f10e5cb17dd6dc2550854e9e
last_mapped_at: 2026-11-18
---
# Codebase Concerns

**Analysis Date:** 2026-11-18

## Tech Debt

**Production Checkpoint & Calibrated Threshold Disconnected from Phase 6.4 Winner:**
- Issue: Inference in `alpine_explorer/core/terrain_classifier.py` (line 401) loads `alpine_explorer/checkpoints/best_model.pt` (307.2 MB, Phase 6.1 Epoch 1 weights with 10.0% accuracy in `alpine_explorer/scratch/phase7_report.md`) instead of the validated Phase 6.4 Experiment B winner (`alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt`, 107.9 MB). The calibrated snow decision threshold (`tau* = 0.34`, documented in `.gsd/STATE.md` and `alpine_explorer/scratch/phase6_4/reports/final_scientific_audit_report.md`) is absent from `alpine_explorer/config.py` and `alpine_explorer/core/terrain_classifier.py`.
- Files: `alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/config.py`, `alpine_explorer/checkpoints/best_model.pt`, `alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt`
- Impact: Production `app.py` runs an obsolete, severely degraded neural checkpoint while ignoring the Phase 6.4 calibrated snow threshold.
- Fix approach: Promote `alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt` via a versioned checkpoint manifest, add `SNOW_DECISION_THRESHOLD = 0.34` to `alpine_explorer/config.py`, and apply it consistently inside `TerrainClassifier.classify()`.

**Duplicated Training Pipelines & Forward-Pass Drift:**
- Issue: Four separate training scripts duplicate GeoTIFF dataset loading and diverge on model invocation: `alpine_explorer/core/train.py` (lines 230–248, 276–294) and `alpine_explorer/phase6_train.py` (lines 255–269, 306–320) manually unroll `SwinTerrainHead` internals and bypass `ElevationAwareGate`, whereas `alpine_explorer/scratch/phase6_4/train_exp_b.py` (line 201) calls `model(..., return_logits=True)` (which includes `ElevationAwareGate`). Additional copies exist under `alpine_explorer/scratch/phase6_2/`, `alpine_explorer/scratch/phase6_2_cloudmask/`, `alpine_explorer/scratch/phase6_3/`, and `alpine_explorer/scratch/phase6_4/train_exp_c.py`.
- Files: `alpine_explorer/core/train.py`, `alpine_explorer/phase6_train.py`, `alpine_explorer/scratch/phase6_4/train_exp_b.py`, `alpine_explorer/scratch/phase6_4/train_exp_c.py`, `alpine_explorer/scratch/phase6_3/train.py`, `alpine_explorer/scratch/phase6_2_cloudmask/train.py`
- Impact: Model edits in `SwinTerrainHead` silently break or diverge across scripts; `core/train.py` and `phase6_train.py` train a different computational graph than inference executes.
- Fix approach: Consolidate dataset loading (`CachingTerrainDataset`) and training into a single canonical CLI in `alpine_explorer/core/train.py` that always calls `model(..., return_logits=True)`, and archive or delete superseded scratch training scripts.

**Git Repository Bloat & Misconfigured `.gitignore`:**
- Issue: `.gitignore` omits `*.pt`, `checkpoints/`, `checkpoints_phase6_old/`, `checkpoints_backup/`, `scratch/`, `*.log`, and `output*.txt`. Seven ~307 MB binary `.pt` checkpoints (~2.15 GB total), `alpine_explorer/dry_run.log`, `alpine_explorer/output.txt` through `output6.txt`, and hundreds of scratch patch PNGs under `alpine_explorer/scratch/gui_patches/` are tracked in Git (853 tracked files). Over 20 `.pt` files (>5.5 GB) and two dummy GeoTIFFs (`alpine_explorer/scratch/test_data/images/dummy4.tif` 344 MB, `dummy8.tif` 130 MB) sit unpruned on disk. Conversely, `.gitignore` line 10 ignores `*.json` globally, blocking legitimate JSON config/report files.
- Files: `.gitignore`, `alpine_explorer/checkpoints/`, `alpine_explorer/checkpoints_phase6_old/`, `alpine_explorer/checkpoints_backup/`, `alpine_explorer/scratch/`, `alpine_explorer/dry_run.log`, `alpine_explorer/output.txt`–`alpine_explorer/output6.txt`
- Impact: Slow Git operations, bloated clone sizes, cluttered repository root, and accidental ignoring of valid JSON artifacts.
- Fix approach: Add `*.pt`, `*.pth`, `*.ckpt`, `*.log`, `output*.txt`, `checkpoints*/`, and `scratch/` to `.gitignore`; replace blanket `*.json` with scoped ignore patterns (e.g., `outputs/*.json`, `failure_results.json`); remove tracked binaries from Git index (`git rm --cached`) and store production weights in Git LFS or artifact storage.

**Duplicate Virtual Environments & Conflicting IDE Config:**
- Issue: Two separate Python 3.13.3 virtual environments exist (`.venv/` and `alpine_explorer/.venv/`), while `alpine_explorer/.vscode/settings.json` sets `"python-envs.defaultEnvManager": "ms-python.python:system"`.
- Files: `.venv/`, `alpine_explorer/.venv/`, `alpine_explorer/.vscode/settings.json`
- Impact: Dependency drift between root and `alpine_explorer/` runs; scripts execute against inconsistent interpreters.
- Fix approach: Standardize on a single root `.venv/`, delete `alpine_explorer/.venv/`, and point `alpine_explorer/.vscode/settings.json` to `${workspaceFolder}/.venv`.

**Stale Architecture Copy in UI & Root Documentation:**
- Issue: `alpine_explorer/app.py` (lines 228–242, 266–268) describes **"Early Fusion (RGB + NDSI 4-channel input)"**, a **"Spectral Gate (score < 0.15)"**, **"Elevation Gate using Sobel operators above 1800m"**, and **"Dynamic Focal Loss"**. Actual `SwinTerrainHead` in `alpine_explorer/core/terrain_classifier.py` uses 3-channel RGB + `DEMPatchEncoder` mid-fusion, has no `SpectralGate`, and `ElevationAwareGate` applies a scalar month×susceptibility logit shift with no Sobel logic. Similarly, `ARCHITECTURE.md` (lines 65–67, 85) erroneously identifies `alpine_explorer/validation_suite.py` as the runtime validation layer, whereas runtime grounding lives inside `alpine_explorer/core/terrain_classifier.py` (lines 603–697).
- Files: `alpine_explorer/app.py`, `alpine_explorer/core/terrain_classifier.py`, `ARCHITECTURE.md`, `STACK.md`
- Impact: Misleads developers and users about how predictions and safety overrides actually work.
- Fix approach: Update `alpine_explorer/app.py` explainer copy and root docs to match the implemented 3-channel RGB + DEM mid-fusion + deterministic post-processing pipeline.

**Placeholder Evaluation Report Displayed in Sidebar Debug Mode:**
- Issue: `alpine_explorer/outputs/evaluation_report.json` contains synthetic placeholder metrics (`overall_accuracy: 1.0`, `macro_f1: 1.0`, `cohens_kappa: 1.0`, `support: 1.0` per class), which `alpine_explorer/app.py` (lines 204–219) renders verbatim when "Debug / Validation Mode" is checked.
- Files: `alpine_explorer/outputs/evaluation_report.json`, `alpine_explorer/app.py`
- Impact: Users enabling Debug Mode see fabricated 100% accuracy and 1.000 Macro F1 instead of real test metrics (34.62% accuracy / 0.1326 Macro F1).
- Fix approach: Generate `alpine_explorer/outputs/evaluation_report.json` directly from the locked test evaluator (`evaluate_locked_test.py` / `core/evaluator.py`) and include dataset split name, sample count, and checkpoint SHA in the report schema.

**Working-Directory-Coupled Relative Paths:**
- Issue: Relative string paths (`"checkpoints/best_model.pt"`, `"satellite_data"`, `"assets/logo.jpg"`, `"outputs/evaluation_report.json"`) are resolved against the current working directory instead of `Path(__file__).resolve().parent`.
- Files: `alpine_explorer/app.py`, `alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/core/tif_loader.py`, `alpine_explorer/scratch/phase9_validation.py`
- Impact: Running `streamlit run alpine_explorer/app.py` or test scripts from repository root fails to locate checkpoints, assets, or imagery.
- Fix approach: Define `PACKAGE_ROOT = Path(__file__).resolve().parent` in `alpine_explorer/config.py` and construct all asset, checkpoint, data, and output paths relative to `PACKAGE_ROOT`.

**Dead Code, Duplicate `.gsd/` Trees & Invalid Python Notebook Script:**
- Issue: `SobelEdgeDetector` (`alpine_explorer/core/terrain_classifier.py:38-71`) is never instantiated; `expected_distribution` in `SatelliteDataPipeline.fetch_image()` (`alpine_explorer/core/satellite_data.py:9`) is unused; `requests` in `alpine_explorer/requirements.txt:10` is never imported; `alpine_explorer/colab_swin_test.py:13` contains Jupyter magic (`!pip install ...`) that is a `SyntaxError` under Python; planning state is split across both `.gsd/` (Phase 6.4) and `alpine_explorer/.gsd/` (Phases 6–9).
- Files: `alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/core/satellite_data.py`, `alpine_explorer/requirements.txt`, `alpine_explorer/colab_swin_test.py`, `.gsd/`, `alpine_explorer/.gsd/`
- Impact: Inflates maintenance surface and confuses tooling and contributors about canonical code and planning state.
- Fix approach: Remove dead classes/arguments/dependencies, convert `colab_swin_test.py` to `.ipynb` or remove shell magic, and consolidate planning metadata under one directory.

## Known Bugs

**`TifLoader.load_tif()` Treats Non-`_composite` GeoTIFFs as Their Own UDM2 Cloud Mask:**
- Symptoms: Any GeoTIFF loaded via legacy naming (`manali_1.tif`, `Manali_June_2025.tif`) has ~100% of non-snow pixels flagged as cloud, triggering `DATA_INSUFFICIENT` in `AHPEngine`.
- Files: `alpine_explorer/core/tif_loader.py` (lines 235–257)
- Trigger: Load any 8-band `.tif` whose filename does not contain `_composite`. `filepath.replace('_composite', '_udm2')` returns `filepath` unchanged; `os.path.exists(udm2_path)` evaluates `True`, opening the satellite composite itself as a UDM2 mask where raw reflectance values in bands 3/5/6 are `> 0`.
- Workaround: Name all GeoTIFFs with `_composite.tif`. Permanent fix: guard with `if '_composite' in os.path.basename(filepath):` and verify `udm2_path != filepath` before opening.

**`failure_analysis.py` Crashes on Every Run (Tuple Unpacking Mismatch):**
- Symptoms: Raises `ValueError: too many values to unpack (expected 6)` on the first scene analyzed.
- Files: `alpine_explorer/failure_analysis.py` (lines 135–140), `alpine_explorer/core/satellite_data.py` (line 39)
- Trigger: Run `python failure_analysis.py`. `sdp.fetch_image()` returns 7 items (including `dem_map`), while line 135 unpacks 6. Additionally, line 140 calls `classifier.classify(img, station, month)` without forwarding `snow_score_map`, `brightness_map`, `ndvi_map`, `cloud_mask`, or `dem_map`.
- Workaround: None without code fix. Unpack all 7 values and forward spectral/DEM arguments to `classifier.classify()`.

**`validation_suite.py` Extracts Wrong Spectral Bands for 8-Band & 4-Band Imagery:**
- Symptoms: Extracted validation PNG patches are false-color / channel-swapped (R and B inverted on 4-band Dove; Coastal Blue / Blue / Green I mapped to RGB on 8-band SuperDove).
- Files: `alpine_explorer/validation_suite.py` (lines 100–102)
- Trigger: Run `python validation_suite.py --mode extract`. It unconditionally reads `r = src.read(1)`, `g = src.read(2)`, `b = src.read(3)` instead of `(6, 4, 2)` for 8-band SuperDove or `(3, 2, 1)` for 4-band Dove.
- Workaround: Use `alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py` band mapping (`B6/B4/B2` for 8-band, `B3/B2/B1` for 4-band) via a shared reader helper in `core/tif_loader.py`.

**`ElevationAwareGate.forward()` Uses Only `month[0]` Across Entire Batches:**
- Symptoms: Every sample in a shuffled training/evaluation batch receives the seasonal snow prior boost of sample 0, corrupting logits for samples from other months.
- Files: `alpine_explorer/core/terrain_classifier.py` (lines 96–128)
- Trigger: Call `SwinTerrainHead.forward(pv, dem=dem, month=months_tensor, return_logits=True)` with `batch_size > 1` (as done in `alpine_explorer/scratch/phase6_4/train_exp_b.py:201` and `evaluate_locked_test.py:152`). Line 98 executes `m_val = month[0].item()` and broadcasts a single scalar `boost_amount` across `logits[:, self.snow_idx]`.
- Workaround: None at batch size > 1. Permanent fix: vectorize `SEASONAL_SNOW_PRIOR` lookup via a 13-element registered buffer tensor indexed by `month` to produce per-sample `(B,)` offsets.

**`TifLoader.load_tif()` Discards Real NIR Band on 4-Band PlanetScope GeoTIFFs:**
- Symptoms: 4-band scenes (e.g., `manali_jan26_composite.tif` with B1=Blue, B2=Green, B3=Red, B4=NIR) fall back to RGB pseudo-NDVI `(G-R)/(G+R)` and grayscale pseudo-snow-score `gray*2 - 1` instead of true NIR-based NDVI and Green-NIR snow index.
- Files: `alpine_explorer/core/tif_loader.py` (lines 181, 270–284)
- Trigger: Load any 4-band GeoTIFF (`num_bands == 4`). Line 181 requires `num_bands >= 8` (`max(BAND_BLUE..BAND_NIR)`), skipping the real spectral branch entirely.
- Workaround: None without code fix. Add an explicit `elif num_bands == 4:` branch using B1/B2/B3/B4 for true reflectance, NDVI `(B4-B3)/(B4+B3)`, and Snow Index `(B2-B4)/(B2+B4)`.

**`DynamicFocalLoss` Sobel Scale Mismatch & Active HNM During Validation:**
- Symptoms: `mean_sobel > 0.15` triggers on almost every sample regardless of edge sharpness; validation loss includes Hard Negative Mining penalty despite comment stating it is skipped.
- Files: `alpine_explorer/core/loss.py` (lines 104–115, 141–145, 188–202), `alpine_explorer/core/train.py` (line 295)
- Trigger: Pass Hugging Face ImageNet-normalized `pixel_values` (values in roughly `[-2.1, +2.6]`) into `DynamicFocalLoss.forward()`. `_compute_mean_sobel()` does not normalize gradient magnitude to `[0, 1]`, so raw magnitudes vastly exceed `sobel_threshold = 0.15`.
- Workaround: Phase 6.4 (`train_exp_b.py`) bypassed `DynamicFocalLoss` and switched to `nn.CrossEntropyLoss(weight=...)`. If `DynamicFocalLoss` is retained, normalize Sobel magnitude per image as in `SobelEdgeDetector` and gate HNM on `self.training`.

**`smoke_test.py` Hardcoded Dataset Count Mismatch & CPU Crash:**
- Symptoms: Fails immediately with `AssertionError: Train count mismatch!` (`16698` vs `16911`/`14439`) and crashes on CPU-only machines at line 133 (`torch.cuda.max_memory_allocated(0)`).
- Files: `alpine_explorer/smoke_test.py` (lines 33, 133), `alpine_explorer/phase6_train.py` (line 178)
- Trigger: Execute `python smoke_test.py`.
- Workaround: Guard CUDA telemetry with `if torch.cuda.is_available():` and remove brittle hardcoded row-count assertions.

**Locked Test Audit Report Mislabels Failed Macro-F1 Target & Exhibits Severe Cloud-to-Snow Over-Prediction:**
- Symptoms: On the locked 156-sample test set (`tau* = 0.34`), Phase 6.4 Experiment B achieves 90.0% Snow Recall (9/10) but only **10.59% Snow Precision** (74 of 126 cloud patches misclassified as `snow_ice`), **0.0% recall on `forest` (0/13) and `barren` (0/7)**, **34.62% overall accuracy**, and **0.1326 Macro-F1** — which is below the report's own `>= 0.15` target despite being marked `PASSED`.
- Files: `alpine_explorer/scratch/phase6_4/reports/final_scientific_audit_report.md` (lines 14–48), `alpine_explorer/scratch/phase6_4/evaluate_locked_test.py`
- Trigger: Run `evaluate_locked_test.py --tau 0.34`.
- Workaround: `app.py` overrides raw neural probabilities with deterministic spectral/geographic rules (`alpine_explorer/core/terrain_classifier.py:603-697`).

**`app.py` Double-Renders Folium Map & Displays Stale Results After Selector Changes:**
- Symptoms: `build_map()` executes twice on analysis runs (line 302 cached, then discarded and rebuilt on lines 339–340). Changing `city` or `month` in the sidebar without clicking "RUN ANALYSIS" shows mismatched sidebar inputs against previously cached results.
- Files: `alpine_explorer/app.py` (lines 197–200, 301–302, 326–340)
- Trigger: Run analysis for one station/month, then select a different station or month in the sidebar.
- Workaround: Click "RUN ANALYSIS" after every dropdown change. Permanent fix: remove duplicate `build_map()` at line 302 and show a clear "Parameters changed — click RUN ANALYSIS" banner when sidebar selections differ from `st.session_state.results`.

## Security Considerations

**Unsafe PyTorch Pickle Deserialization (`weights_only=False`):**
- Risk: Arbitrary code execution if a tampered or third-party `.pt` checkpoint file is loaded via Python `pickle`.
- Files: `alpine_explorer/core/terrain_classifier.py` (line 407), `alpine_explorer/phase6_train.py` (line 224), `alpine_explorer/scratch/evaluate_test.py` (line 24), `alpine_explorer/scratch/phase6_4/evaluate_locked_test.py` (line 135), `alpine_explorer/scratch/phase6_4/evaluate_exp_b.py` (line 39), `alpine_explorer/scratch/phase6_4/evaluate_exp_c.py` (line 39), `alpine_explorer/scratch/phase6_4/tune_threshold_validation.py` (line 39), `alpine_explorer/scratch/phase6_3/train.py` (lines 217, 242)
- Current mitigation: Local-only checkpoints generated in-house.
- Recommendations: Save pure weight tensors (`model.state_dict()` or `safetensors`) for inference checkpoints and load exclusively with `torch.load(..., weights_only=True)` or `safetensors.torch.load_file()`.

**Unsanitized HTML Interpolation (`unsafe_allow_html=True` & Folium/HTML Reports):**
- Risk: HTML/XSS injection if filenames, exception messages, or station names containing HTML/JS characters flow into pipeline logs (`log.detail`), Folium popups, or generated HTML failure reports.
- Files: `alpine_explorer/app.py` (lines 130, 195, 252, 343–346, 379–385, 409–410, 428–429, 449–450, 481–489, 525–530), `alpine_explorer/core/map_renderer.py` (lines 126–134, 214–239), `alpine_explorer/failure_analysis.py` (lines 345–432)
- Current mitigation: Inputs are currently restricted to static `HILL_STATIONS` keys and local filenames.
- Recommendations: Escape all dynamic text with `html.escape()` before interpolating into HTML strings (especially `log.detail` and exception messages in `app.py:528`), or replace custom HTML tables with `st.dataframe()`.

**Unpinned Remote Model Downloads & Unofficial External Tile/Font Endpoints:**
- Risk: `SwinModel.from_pretrained("microsoft/swin-tiny-patch4-window7-224")` downloads weights/config from Hugging Face Hub without a pinned commit `revision` (supply-chain tampering risk); `alpine_explorer/core/map_renderer.py` (lines 110, 185) uses an undocumented, unauthenticated Google Maps tile URL (`https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}`), violating Google ToS and leaking map viewport coordinates externally; `app.py:39` loads Google Fonts over the network.
- Files: `alpine_explorer/core/terrain_classifier.py` (lines 218, 412), `alpine_explorer/core/map_renderer.py` (lines 110, 185), `alpine_explorer/app.py` (line 39)
- Current mitigation: Phase 6.4 scratch scripts set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`; production `app.py` and `core/terrain_classifier.py` do not.
- Recommendations: Pin the Hugging Face `revision` SHA (or load from local bundled weights with `local_files_only=True`), and switch Folium base tiles to a licensed/open provider (e.g., Esri World Imagery / Sentinel-2 Cloudless / OpenTopoMap).

**Missing Secret-File Protections in `.gitignore`:**
- Risk: No `.env` or credential files currently exist in the workspace, but `.gitignore` does not ignore `.env`, `.env.*`, `*.pem`, `*.key`, or `*credentials*`. Future addition of PlanetLabs API keys or cloud storage credentials could be accidentally committed.
- Files: `.gitignore`
- Current mitigation: Manual discipline only.
- Recommendations: Add `.env`, `.env.*`, `*.pem`, `*.key`, and `*secret*` patterns to `.gitignore` immediately.

## Performance Bottlenecks

**Pure-Python Nested Pixel Loops in Inference & Analysis:**
- Problem: Pixel-level spectral classification iterates pixel-by-pixel in nested Python `for y` / `for x` loops (50,176 iterations per 224×224 image, scaling quadratically for larger inputs).
- Files: `alpine_explorer/core/terrain_classifier.py` (lines 551–592), `alpine_explorer/failure_analysis.py` (lines 101–118)
- Cause: Scalar indexing (`img_arr[y, x]`, `ndvi_resized[y, x]`) instead of vectorized NumPy boolean masks.
- Improvement path: Replace the nested loop with ~15 lines of vectorized NumPy boolean indexing (`cloud_mask_resized == 1`, `ndvi_resized > NDVI_THRESHOLD`, etc.) for a 50–100× speedup.

**Per-Sample GeoTIFF Open/Close & Redundant DEM Loading During Training:**
- Problem: Training epochs perform tens of thousands of repeated `rasterio.open()` calls on multi-GB GeoTIFFs (up to 8.7 GB) and re-instantiate `TifLoader` + `load_dem_tile()` on every `__getitem__` call.
- Files: `alpine_explorer/phase6_train.py` (lines 94–125), `alpine_explorer/core/train.py` (lines 98–133)
- Cause: No file-handle caching and no pre-extracted patch store. (`train_exp_b.py` caches open `rasterio` handles in `self.file_handles`, but leaks handles if training terminates abnormally before `.close()`.)
- Improvement path: Pre-extract training/validation patches into a compressed local `.npz`/WebDataset/LMDB cache or memory-mapped tensor store, and use context managers or `weakref.finalize` for any cached `rasterio` handles.

**Single-Threaded DataLoaders (`num_workers=0`) & I/O-Bound Multi-GB Rasters:**
- Problem: All training and evaluation scripts force `num_workers=0` (and `pin_memory=False` in Phase 6.4) while reading random 224×224 windows from 2–8.7 GB GeoTIFF composites.
- Files: `alpine_explorer/core/train.py` (lines 165–168), `alpine_explorer/phase6_train.py` (lines 181–182), `alpine_explorer/scratch/phase6_4/train_exp_b.py` (lines 163–164), `alpine_explorer/scratch/phase6_4/evaluate_locked_test.py` (line 132)
- Cause: Windows `spawn` multiprocessing + GDAL cache fragmentation crashes on 4 GB VRAM laptops when `num_workers > 0`.
- Improvement path: Decouple GDAL/rasterio I/O from training by pre-materializing 224×224 uint8 patches to disk (total 16,911 patches ≈ ~2.5 GB raw or <800 MB PNG/WebP), enabling fast sequential reads and multi-worker loading.

**Missing Streamlit Resource/Data Caching:**
- Problem: Toggling UI controls (e.g., "Show cloud mask overlay" or Dark Mode) re-runs Folium map rendering and Plotly chart construction; `TerrainClassifier` uses an unsynchronized class attribute `_cached_model` instead of `@st.cache_resource`.
- Files: `alpine_explorer/app.py` (lines 280–340), `alpine_explorer/core/terrain_classifier.py` (lines 388–417)
- Cause: Absence of `@st.cache_resource` (for model/processor loading) and `@st.cache_data` (for GeoTIFF loading and Plotly/Folium outputs).
- Improvement path: Wrap model loading in `@st.cache_resource` and GeoTIFF/index loading in `@st.cache_data(max_entries=16)`.

**Aggressive 18× Bilinear Downsampling Before Spectral Index Computation:**
- Problem: Large composites (>2000×2000) are center-cropped to 4000×4000 and immediately bilinear-downsampled to 224×224 before computing NDVI, Snow Score, Cloud Mask, and UDM2 overlays.
- Files: `alpine_explorer/core/tif_loader.py` (lines 150–158, 239–243)
- Cause: Single-tile 224×224 shortcut to avoid reading gigabytes into RAM.
- Improvement path: Compute spectral statistics over a tiled grid (or COG overviews) so cloud/snow edges are not smeared before thresholding.

## Fragile Areas

**Sequential Post-Processing Override Cascade in `TerrainClassifier.classify()`:**
- Files: `alpine_explorer/core/terrain_classifier.py` (lines 603–697)
- Why fragile: Line 614 checks `if cloud_mask_resized is not None or actual_cloud_ratio is not None:`, which is *always* `True` (since `actual_cloud_ratio` is always a float), unconditionally overwriting neural `cloud` probability. Subsequent rules pin `snow_ice`, `forest`, and `water` into `fixed_amounts`; when `fixed_sum >= 0.99`, `urban` and `barren` collapse to `0.0`, while when `fixed_sum < 0.99`, all remaining probability mass is dumped into unfixed classes, distorting `urban`/`barren` shares.
- Safe modification: Treat rule-based spectral evidence and neural predictions via an explicit, unit-tested fusion formula with documented invariants (non-negativity, sum = 1.0, bounded shifts) rather than ad-hoc sequential pinning.
- Test coverage: No unit tests cover `fixed_sum >= 0.99`, `unfixed_sum == 0`, or boundary interactions between `cloud`, `snow_ice`, `forest`, and `water` overrides.

**Hardcoded GeoTIFF Directory/Year Discovery in `TifLoader.load_tif()`:**
- Files: `alpine_explorer/core/tif_loader.py` (lines 117–138)
- Why fragile: Only checks exact hardcoded year folders `2026` and `2025` and six rigid filename templates. Imagery from any other year (e.g., `2024`, `2027`) or slightly different naming returns `None` and triggers `st.stop()` in `alpine_explorer/app.py:284-286`.
- Safe modification: Glob dynamically across `satellite_data/{city}/*/{month:02d}_{abbr}/*_composite.tif` (sorting newest year first) and fall back cleanly to flat patterns.
- Test coverage: `alpine_explorer/test_loader.py` only checks 6 fixed `(city, month)` pairs and does not test year generalization or missing-file fallback.

**Synthetic Radial-Noise Safety Heatmap (`MapRenderer.build_safety_map()`):**
- Files: `alpine_explorer/core/map_renderer.py` (lines 66–96, 168–274)
- Why fragile: `_vary_probs()` fabricates an 8×8 spatial grid by adding seeded Gaussian noise scaled by distance from the map center to a single global terrain probability vector, and `_cell_safety_score()` uses a separate continuous linear formula that diverges from `AHPEngine`'s step-function scoring (`alpine_explorer/core/ahp_engine.py:72-179`). Cell popups imply localized ground-truth safety scores that do not correspond to actual terrain at those coordinates.
- Safe modification: Clearly label simulated heatmaps in UI or replace with genuine spatial tile inference mapped to `src.bounds`.
- Test coverage: Zero unit tests for `map_renderer.py`.

**Destructive Production-File Mutation in Validation Script:**
- Files: `alpine_explorer/scratch/phase9_validation.py` (lines 60–75)
- Why fragile: Tests missing-checkpoint fallback by executing `os.rename("checkpoints/best_model.pt", "checkpoints/best_model.pt.bak")` on the live production checkpoint. A crash or interrupt between lines 60 and 75 leaves production inference broken.
- Safe modification: Parameterize `checkpoint_path` in `TerrainClassifier.__init__()` and pass a nonexistent temporary path in tests instead of mutating live files.
- Test coverage: Script is ad-hoc and not integrated into any test runner.

**Uncommitted Working-Tree Changes in Core Modules:**
- Files: `alpine_explorer/core/loss.py`, `alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/core/tif_loader.py`
- Why fragile: Core files carry uncommitted modifications (+88/-23 lines, including LF/CRLF line-ending warnings) alongside untracked `alpine_explorer/checkpoints_backup/` and `alpine_explorer/scratch/phase6_4/`, making behavior unreproducible from `HEAD`.
- Safe modification: Review, test, and commit core changes cleanly with normalized line endings (`.gitattributes`).
- Test coverage: No CI gate verifies clean working tree or cross-module regression.

## Scaling Limits

**Local GPU VRAM & Windows Memory Ceiling:**
- Current capacity: Single NVIDIA RTX 3050 Laptop GPU (4.0 GB VRAM); Phase 6.4 stays within ~119 MB VRAM only by freezing all 4 Swin encoder stages, setting `GDAL_CACHEMAX=64`, `num_workers=0`, and running `gc.collect()` + `torch.cuda.empty_cache()` every 200 steps (`alpine_explorer/scratch/phase6_4/train_exp_b.py:223-225`).
- Limit: Unfreezing Swin stages 2–3 with larger batch sizes (`>4–8`) or multi-worker GDAL loading triggers CUDA OOM or Windows cuBLAS Lt allocation crashes.
- Scaling path: Pre-extract patches to disk to eliminate GDAL memory churn during training, and offload multi-stage fine-tuning to cloud GPUs (>=16 GB VRAM) with containerized config.

**Local Monolithic GeoTIFF Storage:**
- Current capacity: 17 composite GeoTIFFs + 4 UDM2 masks occupy ~28+ GB locally (single scenes reach 6.0–8.7 GB: `alpine_explorer/satellite_data/munsyari/2026/09_sep/munsyari_sep26_composite.tif` is 8.7 GB).
- Limit: Covering all 60 `(5 stations × 12 months)` combinations at current composite sizes requires ~100–300 GB of local storage; adding more hill stations scales linearly and breaks local-only deployment.
- Scaling path: Convert composites to Cloud-Optimized GeoTIFFs (COGs) with internal overviews and LZW/DEFLATE/ZSTD compression hosted on object storage (S3/GCS), streaming only required bounding-box windows via `rasterio`/GDAL `/vsicurl/`.

**Single-Process Global Model Singleton in Streamlit:**
- Current capacity: 1 local user; `TerrainClassifier._cached_model` (`alpine_explorer/core/terrain_classifier.py:388`) is an unlocked class global, and `classify()` mutates global PyTorch RNG (`torch.manual_seed(42)` at line 450).
- Limit: Concurrent multi-user Streamlit sessions will race on GPU memory and global RNG state without batching or queueing.
- Scaling path: Use `@st.cache_resource` with a per-model lock or decouple inference into a dedicated FastAPI/TorchServe microservice using local `torch.Generator` instances.

**Hardcoded 5-Station Catalog:**
- Current capacity: 5 hill stations hardcoded in `HILL_STATIONS` (`alpine_explorer/config.py:52-96`) with hand-authored monthly baseline dicts.
- Limit: Adding stations requires editing Python source code, authoring synthetic baselines, and manually placing GeoTIFFs on disk.
- Scaling path: Externalize station registry and historical climatology baselines to structured data files (JSON/SQLite/PostGIS) and support arbitrary lat/lon AOI queries.

## Dependencies at Risk

**Unpinned & Incomplete `alpine_explorer/requirements.txt`:**
- Risk: None of the 12 packages in `alpine_explorer/requirements.txt` have version constraints; four actively imported packages are missing (`pandas` in `alpine_explorer/app.py:3`, `scikit-learn` in `alpine_explorer/core/evaluator.py:5` and `phase6_train.py:23`, `matplotlib` and `seaborn` in `alpine_explorer/validation_suite.py:24-25`); `app.py` uses `width='stretch'` (lines 192, 224, 401, 411, 424, 445, 466, 504, 521), which requires Streamlit >= 1.50 and breaks on the `^1.30.0` version documented in `STACK.md`.
- Impact: Fresh `pip install -r alpine_explorer/requirements.txt` fails immediately on `import pandas` when launching `app.py` and fails on `sklearn`/`matplotlib`/`seaborn` in evaluation/training scripts; older Streamlit releases raise `TypeError` on `width='stretch'`.
- Migration plan: Add `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, pin compatible version ranges (including `streamlit>=1.50`), remove unused `requests`, and generate a lockfile (`requirements.lock` or `uv.lock` / `pyproject.toml`).

**Deprecated `torch.cuda.amp` APIs:**
- Risk: `alpine_explorer/phase6_train.py` (lines 204, 254, 305) and `alpine_explorer/smoke_test.py` (lines 43, 61, 103) use `torch.cuda.amp.GradScaler` and `torch.cuda.amp.autocast`, which are deprecated in PyTorch 2.4+ and emit warnings or face removal in future releases.
- Impact: Training and smoke test scripts break on future PyTorch upgrades.
- Migration plan: Migrate all AMP calls to `torch.amp.GradScaler('cuda')` and `torch.amp.autocast('cuda')` (matching `alpine_explorer/scratch/phase6_4/train_exp_b.py`).

**Unofficial Google Satellite Hybrid Tile URL:**
- Risk: `alpine_explorer/core/map_renderer.py` (lines 110, 185) hardcodes `https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}` with no API key or SLA.
- Impact: Satellite map tabs break silently with blank tiles if Google throttles, blocks, or changes the endpoint.
- Migration plan: Switch to a documented, free-tier/open tile layer (e.g., Esri World Imagery, Sentinel-2 Cloudless, or Stadia/Mapbox via env-configured API key) with OpenTopoMap fallback.

**Unpinned Hugging Face Model Hub Reference:**
- Risk: `SWIN_MODEL_NAME = "microsoft/swin-tiny-patch4-window7-224"` (`alpine_explorer/config.py:136`) has no pinned commit revision and requires internet access on first initialization.
- Impact: Offline deployments fail without pre-populated HF cache; upstream config/processor updates can alter preprocessing silently.
- Migration plan: Pin a verified commit hash via `revision=...` and document offline cache pre-warming.

## Missing Critical Features

**Zero Real DEM GeoTIFF Tiles (`*_dem.tif`):**
- Problem: No `*_dem.tif` files exist anywhere in `alpine_explorer/satellite_data/`. `TifLoader.load_dem_tile()` (`alpine_explorer/core/tif_loader.py:68-105`) always falls back to a constant flat scalar plane, and `train_exp_b.py` (lines 114–116) hardcodes a constant scalar plane during training.
- Blocks: `DEMPatchEncoder` (`alpine_explorer/core/terrain_classifier.py:163-197`) receives zero spatial elevation gradients, preventing the Swin mid-fusion branch from learning ridge/slope morphology to separate clouds from alpine snow.

**Incomplete Satellite Imagery & UDM2 Mask Coverage (43 of 60 Scenes Missing):**
- Problem: Only 17 of 60 configured `(station × month)` combinations have `.tif` files (Shimla: 0/12; Darjeeling: 2/12; Ooty: 2/12; Munsyari: 3/12; Manali: 10/12), and only 4 of 17 scenes have `_udm2.tif` files (remaining entries are 0-byte `.txt` placeholders).
- Blocks: 71.7% of selectable UI combinations abort immediately at `alpine_explorer/app.py:284-286` (`st.stop()`), making Shimla completely unusable and leaving 13 of 17 scenes without UDM2 quality masks.

**Model Promotion & Real Evaluation Report Pipeline:**
- Problem: No scripted workflow promotes a validated checkpoint from `scratch/` to `alpine_explorer/checkpoints/best_model.pt`, records provenance/thresholds (`tau* = 0.34`), and writes real metrics to `alpine_explorer/outputs/evaluation_report.json`.
- Blocks: Safe deployment of Phase 6.4 improvements into `app.py` and truthful reporting in Sidebar Debug Mode.

**True Spatially-Localized Safety Heatmap:**
- Problem: `MapRenderer.build_safety_map()` simulates spatial variation via radial Gaussian noise around one global prediction rather than tiling and classifying sub-regions of the GeoTIFF with real CRS bounds.
- Blocks: Actionable sub-kilometre hazard localization for travelers and planners.

**Automated CI/CD & Unified Test Runner:**
- Problem: No `pytest` suite, no `pyproject.toml`, and no `.github/workflows/` CI checks for Python code (existing `scripts/validate-*.ps1` only validate `.agent/` markdown templates/skills).
- Blocks: Regression prevention on core modules (`tif_loader.py`, `terrain_classifier.py`, `ahp_engine.py`, `loss.py`).

## Test Coverage Gaps

**Zero Automated Unit Test Suite (`pytest` / `unittest`):**
- What's not tested: No unit test framework or mocked/synthetic test fixtures exist; all existing test scripts (`test_class.py`, `test_loader.py`, `test_model.py`, `test_cloud_mask.py`, `smoke_test.py`, `scratch/phase9_validation.py`) are manual CLI scripts tightly coupled to multi-GB local GeoTIFFs and local Hugging Face cache.
- Files: `alpine_explorer/test_class.py`, `alpine_explorer/test_loader.py`, `alpine_explorer/test_model.py`, `alpine_explorer/test_cloud_mask.py`, `alpine_explorer/smoke_test.py`, `alpine_explorer/scratch/phase9_validation.py`
- Risk: Regressions like the `failure_analysis.py` 6-vs-7 tuple unpack crash, `ElevationAwareGate` batch bug, and `tif_loader.py` UDM2 self-masking bug ship unnoticed.
- Priority: High

**AHP Decision Engine & Historical Validation Untested:**
- What's not tested: Eigenvector weight calculation, Consistency Ratio (`CR < 0.10`), `DATA_INSUFFICIENT` gating at `MAX_CLOUD_FRACTION = 0.70`, step-threshold boundaries (`snow_ice > 0.40`, `SAFE >= 70`, `CAUTION >= 40`), score clamping `[0, 100]`, and `HistoricalEngine` anomaly thresholding (`abs(diff) > 0.10`).
- Files: `alpine_explorer/core/ahp_engine.py`, `alpine_explorer/core/historical_engine.py`
- Risk: Silent scoring inversions or verdict threshold bugs directly alter user-facing travel safety advisories (`SAFE` vs `HAZARDOUS`).
- Priority: High

**GeoTIFF Ingestion, Cloud Masking & Band Ordering Edge Cases Untested:**
- What's not tested: Non-`_composite` filename UDM2 handling, 4-band Dove NIR spectral indices, corrupted/truncated GeoTIFF error handling, reflectance capping edge cases, and missing-DEM fallback behavior.
- Files: `alpine_explorer/core/tif_loader.py`, `alpine_explorer/core/satellite_data.py`
- Risk: Silent cloud-mask corruption (100% cloud false positives) or inverted RGB channels feeding the classifier.
- Priority: High

**Classifier Grounding Rules & Batch Gate Behavior Untested:**
- What's not tested: `ElevationAwareGate` with multi-month batch tensors, `TerrainClassifier.classify()` probability redistribution when `fixed_sum >= 0.99` or `unfixed_sum == 0`, `DynamicFocalLoss` Sobel scale calibration, and `ClassificationResult` backward compatibility.
- Files: `alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/core/loss.py`
- Risk: Corrupted training gradients, distorted `urban`/`barren` probability allocation, or NaN/zero-division errors.
- Priority: High

**Locked Test Set Missing `water` & `urban` Classes and Heavily Skewed to `cloud`:**
- What's not tested: `alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv` (156 valid test rows) contains **0 `water`**, **0 `urban`**, **7 `barren`**, **10 `snow_ice`**, **13 `forest`**, and **126 `cloud` (80.8%)** samples. Additionally, `alpine_explorer/core/evaluator.py:56-62` (`spatial_split`) performs a random shuffle mutating global `random` state rather than true scene/coordinate-grouped splitting.
- Files: `alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv`, `alpine_explorer/core/evaluator.py`
- Risk: Zero empirical visibility into `water` and `urban` classification accuracy; statistically noisy precision/recall estimates on `snow_ice`, `barren`, and `forest`.
- Priority: High

**Streamlit UI & Folium Map Rendering Untested:**
- What's not tested: Only `py_compile` syntax validation is run on `app.py`; zero automated UI tests (e.g., `streamlit.testing.v1.AppTest`) or unit tests for `MapRenderer` exist.
- Files: `alpine_explorer/app.py`, `alpine_explorer/core/map_renderer.py`
- Risk: Broken session state transitions, duplicate rendering, or runtime exceptions on missing stations/modes go undetected until manual click-through.
- Priority: Medium

---

*Concerns audit: 2026-11-18*
