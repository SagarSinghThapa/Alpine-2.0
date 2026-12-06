---
last_mapped_commit: b523a718ca05a0e5f10e5cb17dd6dc2550854e9e
last_mapped_at: 2026-11-18
---
# Codebase Structure

**Analysis Date:** 2026-11-18

## Directory Layout

```text
D:\1830639/
├── alpine_explorer/                  # Primary Python application (Hill Station Explorer)
│   ├── app.py                        # Streamlit web dashboard entry point
│   ├── config.py                     # Central configuration (bands, thresholds, stations, AHP)
│   ├── requirements.txt              # Runtime Python dependencies
│   ├── phase6_train.py               # Resumable AMP patch-based Swin-T trainer
│   ├── failure_analysis.py           # Cross-station model vs. baseline/pixel diagnostic CLI
│   ├── validation_suite.py           # Manual patch extraction & evaluation CLI
│   ├── smoke_test.py                 # GPU forward/backward smoke test for Phase 6 training
│   ├── test_*.py                     # Standalone verification scripts (loader, model, class, cloud mask)
│   ├── core/                         # Production domain & ML modules
│   │   ├── __init__.py               # Package marker
│   │   ├── tif_loader.py             # GeoTIFF/UDM2/DEM ingestion & spectral index computation
│   │   ├── satellite_data.py         # Ingestion pipeline facade
│   │   ├── terrain_classifier.py     # SwinTerrainHead + TerrainClassifier hybrid inference
│   │   ├── ahp_engine.py             # Analytic Hierarchy Process suitability scoring
│   │   ├── historical_engine.py      # 10-year monthly baseline comparison & anomaly detection
│   │   ├── map_renderer.py           # Folium satellite terrain & 8×8 safety heatmap builder
│   │   ├── pipeline_logger.py        # In-memory stage trace logger
│   │   ├── loss.py                   # DynamicFocalLoss / WeightedTerrainLoss with HNM
│   │   ├── train.py                  # Directory-based Swin-T fine-tuning CLI
│   │   └── evaluator.py              # Accuracy/F1/Kappa/IoU evaluator → evaluation_report.json
│   ├── assets/                       # Static UI assets (`logo.jpg`)
│   ├── checkpoints/                  # Active production & emergency PyTorch model checkpoints
│   ├── checkpoints_phase6_old/       # Archived earlier Phase 6 checkpoints
│   ├── outputs/                      # Generated evaluation JSON & cloud-mask preview PNGs
│   ├── satellite_data/               # Local PlanetScope 8-band composite & UDM2 GeoTIFFs
│   │   ├── darjeeling/2026/01_jan..12_dec/
│   │   ├── manali/2026/01_jan..12_dec/
│   │   ├── munsyari/2026/01_jan..12_dec/
│   │   └── ooty/2026/01_jan..12_dec/
│   ├── scratch/                      # Experimentation, patch manifests, Phase 6.2–6.4 suites
│   │   ├── gui_patches/              # Extracted PNG patches + `gui_tasks.csv` for human review
│   │   ├── gui_patches_v2/           # Second-round extracted PNG patches + task CSV
│   │   ├── phase6_2/                 # UDM2 integration, dataset split & QC experiment scripts
│   │   ├── phase6_2_cloudmask/       # Cloud-masked dataset experiment, checkpoints & reports
│   │   ├── phase6_3/                 # Direction A late-fusion UDM2 model (`model_a.py`) & logs
│   │   ├── phase6_4/                 # Audited frozen-backbone Exp B/C training, tuning & locked test
│   │   └── test_data/                # Minimal dummy GeoTIFF test fixtures (`dummy4.tif`, `dummy8.tif`)
│   ├── PROJECT_REPORT/               # Academic/project report chapters (`01_front_matter.md`..`10_references.md`)
│   ├── .gsd/                         # Legacy app-scoped GSD phase plans (Phases 6–9)
│   └── .vscode/                      # Editor settings
├── .agent/                           # Workspace-local GSD skills & legacy workflows (gitignored)
├── .gemini/                          # Gemini adapter config (gitignored)
├── .gsd/                             # Active GSD state (`SPEC.md`, `ROADMAP.md`, `STATE.md`, `phases/6.4/`) (gitignored)
├── .planning/                        # Codebase map & planning artifacts (`codebase/`)
├── .kilo/                            # Tooling ignore metadata
├── adapters/                         # Optional LLM-specific adapter docs (`CLAUDE.md`, `GEMINI.md`, `GPT_OSS.md`)
├── docs/                             # Operational docs (`runbook.md`, `model-selection-playbook.md`, `token-optimization-guide.md`)
├── scripts/                          # Repo search & GSD validation PowerShell/Bash helper scripts
├── ARCHITECTURE.md                   # Legacy root architecture summary (superseded by `.planning/codebase/ARCHITECTURE.md`)
├── STACK.md                          # Legacy root stack summary
├── PROJECT_RULES.md                  # Canonical GSD methodology rules
├── GSD-STYLE.md                      # GSD documentation style guide
├── model_capabilities.yaml           # Multi-LLM capability routing config
└── .gitignore                        # Git ignore rules
```

## Directory Purposes

**`alpine_explorer/`:**
- Purpose: Self-contained application root for Alpine Explorer (Hill Station Explorer); acts as CWD and Python module root for all runtime and training commands.
- Contains: Streamlit entry point, global config, diagnostic/training CLIs, ad-hoc test scripts, and legacy log/text artifacts (`out.txt`, `output*.txt`, `dry_run.log`, `training_log*.csv`).
- Key files: `alpine_explorer/app.py`, `alpine_explorer/config.py`, `alpine_explorer/requirements.txt`, `alpine_explorer/phase6_train.py`, `alpine_explorer/failure_analysis.py`, `alpine_explorer/validation_suite.py`.

**`alpine_explorer/core/`:**
- Purpose: Production domain logic, ML model definitions, raster ingestion, suitability scoring, historical validation, map rendering, and reusable loss/evaluation code.
- Contains: 10 Python modules plus `__init__.py`.
- Key files: `alpine_explorer/core/tif_loader.py`, `alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/core/ahp_engine.py`, `alpine_explorer/core/historical_engine.py`, `alpine_explorer/core/map_renderer.py`, `alpine_explorer/core/satellite_data.py`, `alpine_explorer/core/loss.py`, `alpine_explorer/core/evaluator.py`, `alpine_explorer/core/train.py`, `alpine_explorer/core/pipeline_logger.py`.

**`alpine_explorer/satellite_data/`:**
- Purpose: Local geospatial raster archive organized by hill station, year, and zero-padded month.
- Contains: 21 real `.tif` files (PlanetScope 8-band `*_composite.tif` and `*_udm2.tif` across `darjeeling`, `manali`, `munsyari`, `ooty`; note `shimla` has baselines in `config.py` but no local directory yet) alongside 0-byte `.txt` placeholder stubs for unacquired months.
- Key files: `alpine_explorer/satellite_data/manali/2026/03_mar/manali_mar26_composite.tif`, `alpine_explorer/satellite_data/manali/2026/03_mar/manali_mar26_udm2.tif`, `alpine_explorer/satellite_data/munsyari/2026/01_jan/munsyari_jan26_composite.tif`.

**`alpine_explorer/checkpoints/` & `alpine_explorer/checkpoints_phase6_old/`:**
- Purpose: Persisted PyTorch model weight snapshots (`~322 MB` each for full Swin + optimizer state).
- Contains: `.pt` checkpoint files (`best_model.pt`, `last_model.pt`, `final_model.pt`, `emergency_last_model.pt`).
- Key files: `alpine_explorer/checkpoints/best_model.pt` (loaded directly by `TerrainClassifier`).

**`alpine_explorer/outputs/`:**
- Purpose: Runtime-readable evaluation metrics and visual diagnostic outputs (gitignored).
- Contains: `evaluation_report.json` (read by `app.py` Debug Mode) and `cloud_mask_test/` RGBA/diagnostic PNGs generated by `test_cloud_mask.py`.
- Key files: `alpine_explorer/outputs/evaluation_report.json`.

**`alpine_explorer/scratch/`:**
- Purpose: Iterative ML research workspace for dataset curation, blind human snow review, and Phase 6.2–6.4 model experiments.
- Contains: Patch PNG archives (`gui_patches/`, `gui_patches_v2/`), dataset manifests (`train_tasks_v2*.csv`, `snow_candidates_*.csv`), standalone helper scripts (`blind_reviewer.py`, `extract_snow_candidates.py`, `evaluate_test.py`), dummy GeoTIFF fixtures (`test_data/`), and isolated phase experiment suites (`phase6_2/`, `phase6_2_cloudmask/`, `phase6_3/`, `phase6_4/`).
- Key files: `alpine_explorer/scratch/phase6_4/train_exp_b.py`, `alpine_explorer/scratch/phase6_4/train_exp_c.py`, `alpine_explorer/scratch/phase6_4/tune_threshold_validation.py`, `alpine_explorer/scratch/phase6_4/evaluate_locked_test.py`, `alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py`, `alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py`, `alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt`, `alpine_explorer/scratch/phase6_4/reports/final_scientific_audit_report.md`.

**`alpine_explorer/PROJECT_REPORT/`:**
- Purpose: Structured academic/project documentation chapters (`01_front_matter.md` through `10_references.md`).
- Contains: Markdown report chapters summarizing system analysis, design, implementation, testing, and results.
- Key files: `alpine_explorer/PROJECT_REPORT/05_design_architecture.md`, `alpine_explorer/PROJECT_REPORT/06_implementation.md`.

**Root GSD & Tooling Directories (`.agent/`, `.gsd/`, `.planning/`, `adapters/`, `docs/`, `scripts/`):**
- Purpose: Project governance, multi-LLM workflow definitions, validation scripts, and codebase planning artifacts.
- Contains: Skill definitions, phase plans/summaries, templates, runbooks, and PowerShell/Bash repo validation scripts.
- Key files: `PROJECT_RULES.md`, `.gsd/STATE.md`, `.gsd/ROADMAP.md`, `.planning/codebase/ARCHITECTURE.md`, `.planning/codebase/STRUCTURE.md`, `scripts/validate-all.ps1`.

## Key File Locations

**Entry Points:**
- `alpine_explorer/app.py`: Streamlit interactive web dashboard (`streamlit run app.py`).
- `alpine_explorer/core/train.py`: Simple directory-based model training CLI.
- `alpine_explorer/phase6_train.py`: Resumable windowed patch training CLI.
- `alpine_explorer/scratch/phase6_4/train_exp_b.py`: Current audited frozen-backbone baseline trainer.
- `alpine_explorer/failure_analysis.py`: Batch failure diagnosis and HTML/JSON report generator.
- `alpine_explorer/validation_suite.py`: Patch extraction and labeled-folder evaluation CLI.

**Configuration:**
- `alpine_explorer/config.py`: Spectral band indices, thresholds, seasonal priors, `HILL_STATIONS` database, `TERRAIN_CLASSES`, `AHP_MATRIX`, `SWIN_MODEL_NAME`, `CLASS_WEIGHTS`.
- `alpine_explorer/requirements.txt`: Python package requirements (note: `scikit-learn`, `matplotlib`, `seaborn`, `pandas` are also imported in app/eval scripts).
- `model_capabilities.yaml`: GSD multi-model capability routing metadata.
- `alpine_explorer/.vscode/settings.json`: Workspace editor configuration.

**Core Logic:**
- `alpine_explorer/core/tif_loader.py`: GeoTIFF/UDM2/DEM ingestion, reflectance scaling, NDVI/snow score/cloud mask computation.
- `alpine_explorer/core/satellite_data.py`: Ingestion pipeline facade.
- `alpine_explorer/core/terrain_classifier.py`: `SwinTerrainHead` architecture and `TerrainClassifier` hybrid grounding pipeline.
- `alpine_explorer/core/ahp_engine.py`: AHP weighting, cloud gating, and suitability scoring.
- `alpine_explorer/core/historical_engine.py`: Baseline variance and anomaly detection.
- `alpine_explorer/core/map_renderer.py`: Folium terrain map and 8×8 safety heatmap generation.
- `alpine_explorer/core/loss.py`: `DynamicFocalLoss` with Sobel weighting and Type-B HNM.
- `alpine_explorer/core/evaluator.py`: Metric computation and `outputs/evaluation_report.json` writer.
- `alpine_explorer/core/pipeline_logger.py`: Execution trace logger.

**Testing & Verification:**
- `alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py`: Verifies 8-band/4-band RGB ordering, reflectance scaling, and cloud mask behavior.
- `alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py`: Verifies manifest integrity (0 spatial leakage, 0 dropped snow) and raw-logit loss contract.
- `alpine_explorer/smoke_test.py`: GPU forward/backward smoke test.
- `alpine_explorer/test_loader.py`: Verifies `TifLoader.load_tif()` across multiple stations/months.
- `alpine_explorer/test_model.py`: Verifies `SwinTerrainHead` forward pass shape and probability sum.
- `alpine_explorer/test_class.py`: End-to-end `TifLoader` + `TerrainClassifier` sanity script for Manali.
- `alpine_explorer/test_cloud_mask.py`: Visual UDM2 cloud-masking verification generating PNGs in `outputs/cloud_mask_test/`.
- `scripts/validate-all.ps1` / `scripts/validate-all.sh`: Validates GSD skills, workflows, and templates.

## Naming Conventions

**Files:**
- Python modules & scripts: `snake_case.py` (`tif_loader.py`, `terrain_classifier.py`, `train_exp_b.py`).
- Ad-hoc test/verification scripts: `test_*.py` or `verify_*.py` (`test_loader.py`, `verify_model_loss_contract.py`).
- Satellite composite rasters: `{station}_{mmm}{yy}_composite.tif` inside `satellite_data/{station}/{yyyy}/{mm}_{mmm}/` (e.g., `manali_mar26_composite.tif`).
- Companion UDM2 cloud masks: `{station}_{mmm}{yy}_udm2.tif` in the same folder (`TifLoader` resolves via `.replace('_composite', '_udm2')`).
- Optional DEM tiles: `{station}_dem.tif` directly under `alpine_explorer/satellite_data/` (e.g., `manali_dem.tif`).
- Model checkpoints: `best_model.pt`, `last_model.pt`, `final_model.pt`, `emergency_last_model.pt`.
- Planning & report docs: `UPPERCASE.md` for canonical docs (`ARCHITECTURE.md`, `STATE.md`, `ROADMAP.md`), numbered `NN_slug.md` for report chapters (`05_design_architecture.md`) and GSD phase plans (`01-VERIFICATION-HYGIENE-PLAN.md`).

**Directories:**
- Python packages & data folders: lowercase `snake_case` (`alpine_explorer/`, `core/`, `satellite_data/`, `gui_patches_v2/`).
- Experiment phase folders: `phase{major}_{minor}` (`phase6_2/`, `phase6_2_cloudmask/`, `phase6_3/`, `phase6_4/`).
- Month folders in `satellite_data/`: `{mm}_{mmm}` (`01_jan/` through `12_dec/`).
- Tooling/hidden directories: dot-prefixed lowercase (`.agent/`, `.gsd/`, `.planning/`, `.gemini/`, `.vscode/`).

## Where to Add New Code

**New Runtime Pipeline Feature (Scoring, Validation, Visualization, or Sensor Index):**
- Configuration constants & thresholds: `alpine_explorer/config.py`
- Domain engine or service class: `alpine_explorer/core/<feature_name>.py` (accept `logger: PipelineLogger` in `__init__` and log structured events)
- Dashboard wiring & UI tab/widgets: `alpine_explorer/app.py`
- Verification script / unit test: Create `alpine_explorer/tests/test_<feature_name>.py` (or add a targeted contract script alongside existing verification scripts until a unified `pytest` suite is established)

**New Hill Station or Satellite Imagery:**
- Station metadata & 12-month baselines: Add an entry to `HILL_STATIONS` in `alpine_explorer/config.py` (include `lat`, `lon`, `elevation`, `state`, `emoji`, `can_snow`, `snow_susceptibility`, `baselines` with `"default"`).
- Imagery placement: Place 8-band composite at `alpine_explorer/satellite_data/{station_lower}/{yyyy}/{mm}_{mmm}/{station_lower}_{mmm}{yy}_composite.tif` and optional companion UDM2 mask at `..._udm2.tif`.
- Optional DEM tile: Place at `alpine_explorer/satellite_data/{station_lower}_dem.tif`.

**New Model Architecture Variant or Training Experiment:**
- Reusable backbone/head changes intended for production: `alpine_explorer/core/terrain_classifier.py` (preserve `return_logits` contract and `SwinTerrainHead` checkpoint compatibility).
- Loss function changes: `alpine_explorer/core/loss.py`.
- Isolated experiment, dataset ablation, or threshold calibration: Create a new phase directory under `alpine_explorer/scratch/phase<N>_<M>/` with `checkpoints/`, `reports/`, training script, and contract tests — do NOT scatter new experiment scripts directly in `alpine_explorer/` root.

**Shared Geospatial / Spectral Helpers:**
- Band reflectance, spectral indices, and cloud masking helpers: `alpine_explorer/core/tif_loader.py` (import from here rather than re-implementing band indexing in training/validation scripts).
- Evaluation metrics and spatial split helpers: `alpine_explorer/core/evaluator.py`.

## Special Directories

**`alpine_explorer/satellite_data/`:**
- Purpose: Stores multi-hundred-MB to multi-GB PlanetScope GeoTIFF rasters and UDM2 masks.
- Generated: No (externally acquired satellite scenes + 0-byte `.txt` placeholders).
- Committed: `.tif` files are gitignored (`*.tif`, `*.tiff` in `.gitignore`); folder structure and `.txt` placeholders may be tracked locally.

**`alpine_explorer/checkpoints/` & `alpine_explorer/checkpoints_phase6_old/`:**
- Purpose: Stores trained PyTorch `.pt` weights (`~113–334 MB` per file).
- Generated: Yes (produced by training scripts).
- Committed: Should remain untracked/LFS (note: `*.pt` is currently not listed in `.gitignore`).

**`alpine_explorer/outputs/`:**
- Purpose: Holds generated `evaluation_report.json` and `cloud_mask_test/*.png` previews.
- Generated: Yes (produced by `core/evaluator.py` and `test_cloud_mask.py`).
- Committed: No (`outputs/` and `*.json` are in `.gitignore`).

**`alpine_explorer/scratch/`:**
- Purpose: Experimental phase workspaces (`phase6_2`–`phase6_4`), patch PNG caches (`gui_patches*`), CSV manifests, and reports.
- Generated: Mixed (scripts and plans authored; PNGs, `.pt` checkpoints, logs, and JSON reports generated).
- Committed: Partially (`.tif` and `.json` ignored by `.gitignore`; keep large generated artifacts out of git).

**`.venv/` & `alpine_explorer/.venv/`:**
- Purpose: Python virtual environments (skipped during analysis).
- Generated: Yes.
- Committed: No (`.venv/` in `.gitignore`).

**`.agent/`, `.gemini/`, `.gsd/`:**
- Purpose: Workspace-local GSD skills, workflows, templates, and phase state tracking.
- Generated: Mixed (managed by GSD workflows).
- Committed: No (explicitly listed in `.gitignore`).

**`.planning/codebase/`:**
- Purpose: GSD codebase map documents consumed by `/gsd:plan-phase` and `/gsd:execute-phase`.
- Generated: Yes (by `gsd-codebase-mapper`).
- Committed: Yes (not in `.gitignore`).

---

*Structure analysis: 2026-11-18*
