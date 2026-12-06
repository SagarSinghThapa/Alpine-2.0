---
last_mapped_commit: b523a718ca05a0e5f10e5cb17dd6dc2550854e9e
last_mapped_at: 2026-11-18
---
<!-- refreshed: 2026-11-18 -->

# Technology Stack

**Analysis Date:** 2026-11-18

## Languages

**Primary:**
- Python 3.13 (verified `3.13.3` on system PATH; 3.11+ compatible) - Entire application, geospatial ingestion, Swin Transformer inference/training pipelines, AHP decision engine, and validation scripts across `alpine_explorer/`

**Secondary:**
- HTML / CSS / SVG (inline) - Custom glassmorphism theme, animated altimeter SVG widget, and Leaflet/Folium legend & popup overlays in `alpine_explorer/app.py`, `alpine_explorer/core/map_renderer.py`, and HTML diagnostic reports in `alpine_explorer/failure_analysis.py`
- PowerShell (`.ps1`) and Bash (`.sh`) - Cross-platform GSD repository validators and optional search tool setup scripts in `scripts/`
- YAML / JSON / CSV - Agent model capability registry (`model_capabilities.yaml`), evaluation outputs (`alpine_explorer/outputs/evaluation_report.json`, `alpine_explorer/scratch/phase6_4/reports/*.json`), and dataset manifests/training logs (`alpine_explorer/training_log.csv`, `alpine_explorer/scratch/*.csv`)

## Runtime

**Environment:**
- CPython 3.13 on Windows 11 with local virtual environments at `.venv/` and `alpine_explorer/.venv/`
- PyTorch CUDA runtime for GPU acceleration (verified on NVIDIA GeForce RTX 3050 Laptop GPU, 4.0 GB VRAM) with automatic CPU fallback (`torch.device("cuda" if torch.cuda.is_available() else "cpu")`) in `alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/core/train.py`, and `alpine_explorer/phase6_train.py`
- Global determinism flags enforced in `alpine_explorer/app.py` and `alpine_explorer/core/terrain_classifier.py` (`np.random.seed(42)`, `torch.manual_seed(42)`, `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`)

**Package Manager:**
- `pip` with flat dependency list in `alpine_explorer/requirements.txt` (all 12 entries unpinned; no `pyproject.toml`, `setup.py`, or `requirements-dev.txt`)
- Lockfile: Missing (no `requirements.lock`, `uv.lock`, `poetry.lock`, or `Pipfile.lock`)

## Frameworks

**Core:**
- Streamlit (`streamlit`, unpinned) - Interactive web dashboard, sidebar controls, multi-tab layout, and `st.session_state` caching (`alpine_explorer/app.py`)
- PyTorch (`torch`, `torchvision`, unpinned) - Deep learning backbone, custom `SwinTerrainHead` with `DEMPatchEncoder`, `TemporalEmbedding`, `ElevationAwareGate`, `SobelEdgeDetector`, `DynamicFocalLoss`, AMP mixed-precision training (`torch.cuda.amp.GradScaler`), and `.pt` checkpoints (`alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/core/loss.py`, `alpine_explorer/core/train.py`, `alpine_explorer/phase6_train.py`)
- Hugging Face Transformers (`transformers`, unpinned) - Loads pretrained `microsoft/swin-tiny-patch4-window7-224` via `SwinModel`, `AutoImageProcessor`, and `SwinForImageClassification` (`alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/colab_swin_test.py`)
- Folium (`folium`, `streamlit-folium`, unpinned) - Leaflet-based interactive satellite maps, terrain bounding boxes, cloud raster overlays, and 8×8 safety heatmap grids (`alpine_explorer/core/map_renderer.py`, `alpine_explorer/app.py`)
- Plotly (`plotly`, unpinned) - Interactive donut, horizontal bar, polar radar (`Scatterpolar`), and 12-month historical trend line charts (`alpine_explorer/app.py`)

**Testing:**
- No formal test runner configured (no `pytest`, `unittest` test suite config, `tox.ini`, or coverage config)
- Standalone Python verification & validation scripts executed directly via `python`:
  - Core/unit smoke scripts: `alpine_explorer/smoke_test.py`, `alpine_explorer/test_class.py`, `alpine_explorer/test_cloud_mask.py`, `alpine_explorer/test_loader.py`, `alpine_explorer/test_model.py`, `alpine_explorer/check_images.py`
  - Evaluation & failure diagnostics: `alpine_explorer/validation_suite.py`, `alpine_explorer/failure_analysis.py`, `alpine_explorer/core/evaluator.py`
  - Phase 6.4 contract & memory verification scripts: `alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py`, `alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py`, `alpine_explorer/scratch/phase6_4/test_batch_load.py`, `alpine_explorer/scratch/phase6_4/debug_mem.py`
- Repository metadata validators: `scripts/validate-all.ps1` / `scripts/validate-all.sh` (delegating to `validate-workflows.*`, `validate-skills.*`, `validate-templates.*`)

**Build/Dev:**
- No build pipeline, bundler, linter, formatter, or static type-checker configured (no `ruff.toml`, `.flake8`, `mypy.ini`, or `.pre-commit-config.yaml`)
- VS Code environment hint: `alpine_explorer/.vscode/settings.json` (`python-envs.defaultEnvManager` set to `ms-python.python:system`)
- Tkinter (`tkinter`, Python stdlib) - Desktop GUI for blind human ground-truth patch labeling (`alpine_explorer/scratch/blind_reviewer.py`)
- Optional CLI search utilities: `scripts/setup_search.ps1`, `scripts/setup_search.sh`, `scripts/search_repo.ps1`, `scripts/search_repo.sh` (wraps `ripgrep`/`fd` when installed, with `Select-String`/`grep` fallback)

## Key Dependencies

**Critical (declared in `alpine_explorer/requirements.txt`):**
- `rasterio` - GDAL-backed 16-bit multispectral PlanetScope GeoTIFF & UDM2 mask ingestion, windowed slicing (`rasterio.windows.Window`), bilinear/nearest resampling, and CRS extraction (`alpine_explorer/core/tif_loader.py`, `alpine_explorer/phase6_train.py`, `alpine_explorer/scratch/phase6_4/train_exp_b.py`)
- `numpy` - Surface reflectance scaling (`uint16` clipped at `10000.0`), spectral indices (NDVI, Snow Score, Brightness), and AHP eigenvector matrix math (`alpine_explorer/core/tif_loader.py`, `alpine_explorer/core/ahp_engine.py`)
- `scipy` - Morphological cloud mask filtering (`scipy.ndimage.binary_closing`, `binary_opening` in `alpine_explorer/core/tif_loader.py`) and 2D Sobel edge convolution (`scipy.ndimage.convolve` in `alpine_explorer/core/terrain_classifier.py`)
- `Pillow` (`PIL`) - 8-bit RGB image assembly, bilinear/nearest map resizing, and PNG patch saving (`alpine_explorer/core/tif_loader.py`, `alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/validation_suite.py`)
- `torch`, `torchvision`, `transformers` - Neural inference, training, and pretrained Swin-T backbone management
- `streamlit`, `folium`, `streamlit-folium`, `plotly` - Dashboard UI, map rendering, and interactive analytics
- `requests` - Declared in `alpine_explorer/requirements.txt` (not directly imported in source files; used transitively by Hugging Face Hub downloads)

**Undeclared Dependencies (imported in codebase, missing from `alpine_explorer/requirements.txt`):**
- `pandas` - Imported directly in `alpine_explorer/app.py` and across CSV dataset/evaluation scripts (`alpine_explorer/scratch/blind_reviewer.py`, `alpine_explorer/scratch/phase6_4/evaluate_locked_test.py`)
- `scikit-learn` (`sklearn.metrics`) - Required by `alpine_explorer/core/evaluator.py` (`classification_report`, `cohen_kappa_score`, `confusion_matrix`), `alpine_explorer/phase6_train.py`, `alpine_explorer/validation_suite.py`, and all `alpine_explorer/scratch/phase6_4/` scripts
- `matplotlib` & `seaborn` - Required by `alpine_explorer/validation_suite.py` and `alpine_explorer/scratch/evaluate_test.py` for confusion matrix heatmaps
- `tqdm` - Used for training progress bars in `alpine_explorer/colab_swin_test.py`
- `psutil` - Used for host RAM profiling in `alpine_explorer/scratch/phase6_4/debug_mem.py` and `alpine_explorer/scratch/phase6_4/test_batch_load.py`

> **Prescriptive note:** When provisioning a fresh environment from `alpine_explorer/requirements.txt`, also install `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `tqdm`, and `psutil` (or add them and pin versions in `alpine_explorer/requirements.txt`) to avoid `ModuleNotFoundError` across `app.py`, `core/evaluator.py`, and training/validation scripts.

## Configuration

**Environment:**
- No `.env` or `.env.*` files exist in the repository; no `st.secrets` or API keys are required
- Runtime environment variables set programmatically inside Phase 6.4 training/evaluation scripts (`alpine_explorer/scratch/phase6_4/train_exp_b.py`, `train_exp_c.py`, `evaluate_exp_b.py`, `evaluate_exp_c.py`, `evaluate_locked_test.py`, `tune_threshold_validation.py`, `debug_mem.py`, `test_batch_load.py`):
  - `GDAL_CACHEMAX=64` - Caps GDAL block cache at 64 MB to prevent Windows RAM fragmentation during multi-scene GeoTIFF patch reads
  - `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` - Forces local Hugging Face cache loading without outbound HTTP calls
- Primary application configuration is centralized in `alpine_explorer/config.py`:
  - PlanetScope SuperDove 8-band 1-indexed mapping: `BAND_BLUE=2`, `BAND_GREEN=3`, `BAND_RED=6`, `BAND_RED_EDGE=7`, `BAND_NIR=8`
  - Spectral & cloud gating constants: `FINAL_SNOW_THRESHOLD`, `BRIGHTNESS_THRESHOLD`, `NDVI_THRESHOLD`, `CLOUD_BRIGHTNESS_THRESH`, `CLOUD_FLATNESS_THRESH`, `CLOUD_NDVI_UPPER`, `CLOUD_SNOW_SCORE_UPPER`, `MAX_CLOUD_FRACTION`
  - Elevation & seasonal priors: `ELEVATION_THRESHOLD`, `ELEVATION_PRIOR_WEIGHT`, `SEASONAL_SNOW_PRIOR`, `WINTER_MONTHS`, `SUMMER_MONTHS`
  - Station catalog & 10-year monthly baselines: `HILL_STATIONS` (Manali, Shimla, Munsyari, Darjeeling, Ooty)
  - Classification & scoring definitions: `TERRAIN_CLASSES` (6 classes), `TERRAIN_COLORS`, 4×4 `AHP_MATRIX`, `SCORE_THRESHOLDS`, `VERDICT_MAP`, `SWIN_MODEL_NAME`, `CLASS_WEIGHTS`
- Optional agent guidance registry: `model_capabilities.yaml`

**Build:**
- Interpreted Python application; run from `alpine_explorer/` working directory so relative paths (`checkpoints/best_model.pt`, `satellite_data/`, `outputs/evaluation_report.json`, `assets/logo.jpg`) resolve accurately
- Launch command: `cd alpine_explorer && streamlit run app.py`
- Git ignore policies: `.gitignore` (ignores `.venv/`, `.agent/`, `.gemini/`, `.gsd/`, `*.tif`, `*.tiff`, `*.json`, `outputs/`, `logs/`, `out.txt`, `failure_report.html`) and `.kilo/.gitignore`

## Platform Requirements

**Development:**
- OS: Windows 11 primary environment (PowerShell scripts in `scripts/*.ps1`); Linux/macOS supported via `scripts/*.sh`; optional Google Colab T4 GPU workflow in `alpine_explorer/colab_swin_test.py`
- Compute: CUDA-capable NVIDIA GPU recommended for model training (4 GB VRAM sufficient with frozen Swin stages 0–3 / AMP + gradient accumulation; ~119 MB VRAM measured in Phase 6.4); CPU-only execution supported for Streamlit dashboard inference
- Disk: Multi-hundred-MB local storage for 16-bit GeoTIFF composites in `alpine_explorer/satellite_data/` and PyTorch checkpoints (`alpine_explorer/checkpoints/best_model.pt` is ~322 MB; Phase 6.4 `checkpoints_b/best_model.pt` is ~113 MB)
- Working directory invariant: Execute `app.py` and core scripts with CWD set to `alpine_explorer/` (not repository root) because paths like `checkpoints/best_model.pt` and `satellite_data` are relative to `alpine_explorer/`

**Production:**
- Deployment target: Localhost Streamlit server (`streamlit run app.py`, default `http://localhost:8501`)
- No containerization (`Dockerfile`), reverse proxy, cloud IaC, or managed hosting configuration present

---

*Stack analysis: 2026-11-18*
