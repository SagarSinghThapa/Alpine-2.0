---
last_mapped_commit: b523a718ca05a0e5f10e5cb17dd6dc2550854e9e
last_mapped_at: 2026-11-18
---
# Coding Conventions

**Analysis Date:** 2026-11-18

## Naming Patterns

**Files:**
- Use `snake_case.py` for all Python modules and scripts across `alpine_explorer/` and `alpine_explorer/core/` (e.g., `alpine_explorer/core/terrain_classifier.py`, `alpine_explorer/core/tif_loader.py`, `alpine_explorer/core/ahp_engine.py`, `alpine_explorer/core/historical_engine.py`, `alpine_explorer/core/map_renderer.py`, `alpine_explorer/core/pipeline_logger.py`, `alpine_explorer/core/satellite_data.py`, `alpine_explorer/core/evaluator.py`, `alpine_explorer/core/loss.py`, `alpine_explorer/core/train.py`).
- Use action-prefixed `snake_case.py` for standalone scripts:
  - Test scripts: `test_<subject>.py` (`alpine_explorer/test_model.py`, `alpine_explorer/test_loader.py`, `alpine_explorer/test_class.py`, `alpine_explorer/test_cloud_mask.py`)
  - Verification scripts: `verify_<subject>.py` (`alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py`, `alpine_explorer/scratch/phase6_2/verify_udm2_integration.py`)
  - Evaluation & training scripts: `evaluate_<subject>.py`, `train_<subject>.py` (`alpine_explorer/scratch/phase6_4/train_exp_b.py`, `alpine_explorer/scratch/phase6_4/evaluate_locked_test.py`)
- Name satellite GeoTIFF assets using lowercase city and month abbreviations: `{city}_{mon}{yy}_composite.tif`, `{city}_{mon}{yy}_udm2.tif`, and `{city}_dem.tif` (resolved in `alpine_explorer/core/tif_loader.py:77-79` and `alpine_explorer/core/tif_loader.py:117-124`).

**Functions:**
- Use `snake_case` for all functions and methods (`load_tif`, `load_dem_tile`, `compute_cloud_mask`, `to_reflectance`, `compute_score`, `build_map`, `build_safety_map`, `compute_sobel_edges_numpy`, `iou_per_class`, `spatial_split`, `save_checkpoint`).
- Prefix internal/private helper methods with a single underscore (`_compute_weights`, `_score_safety`, `_score_weather`, `_score_accessibility`, `_score_scenic` in `alpine_explorer/core/ahp_engine.py`; `_compute_mean_sobel` in `alpine_explorer/core/loss.py`; `_cell_safety_score`, `_score_to_color`, `_score_to_label`, `_vary_probs` in `alpine_explorer/core/map_renderer.py`; `_get_src` in `alpine_explorer/scratch/phase6_4/train_exp_b.py`).
- Decorate pure helper methods inside classes with `@staticmethod` when they do not require `self` (`alpine_explorer/core/map_renderer.py:10-96`).

**Variables:**
- Use `snake_case` for local variables, parameters, and instance attributes (`snow_score_map`, `brightness_map`, `ndvi_map`, `cloud_mask`, `dem_map`, `predicted_probs`, `raw_probs`, `final_probs`, `snow_susceptibility`).
- Use `UPPER_SNAKE_CASE` for module-level configuration constants in `alpine_explorer/config.py` (`BAND_BLUE`, `BAND_GREEN`, `BAND_RED`, `BAND_RED_EDGE`, `BAND_NIR`, `TERRAIN_CLASSES`, `NUM_CLASSES`, `TERRAIN_COLORS`, `HILL_STATIONS`, `AHP_MATRIX`, `SCORE_THRESHOLDS`, `VERDICT_MAP`, `SWIN_MODEL_NAME`, `CLASS_WEIGHTS`, `SEASONAL_SNOW_PRIOR`, `MAX_CLOUD_FRACTION`), feature flags (`HAS_TRANSFORMERS` in `alpine_explorer/core/terrain_classifier.py:30`), and class constants (`DEM_MAX_ELEV = 6000.0` in `alpine_explorer/core/tif_loader.py:62`).
- Use `_leading_underscore` for class-level singleton caches (`_cached_model`, `_cached_processor` in `alpine_explorer/core/terrain_classifier.py:388-389`).
- Use concise tensor/math names inside PyTorch and NumPy numerical blocks (`B, C, H, W`, `pv`, `gx`, `gy`, `r, g, b`, `m`, `p`).

**Types:**
- Use `PascalCase` for all classes, `nn.Module` subclasses, `Dataset` subclasses, and dataclasses:
  - Pipeline engines: `SatelliteDataPipeline`, `TifLoader`, `TerrainClassifier`, `AHPEngine`, `HistoricalEngine`, `MapRenderer`, `PipelineLogger`
  - Neural modules: `SwinTerrainHead`, `DEMPatchEncoder`, `TemporalEmbedding`, `ElevationAwareGate`, `SobelEdgeDetector`, `DynamicFocalLoss`
  - Data wrappers: `LogEntry`, `ClassificationResult`, `TerrainDataset`, `Phase4Dataset`, `CachingTerrainDataset`, `LockedTestDataset`
- Name inline stub/mock classes `_SilentLogger` (private inside function scope, e.g., `alpine_explorer/core/train.py:127`, `alpine_explorer/phase6_train.py:120`) or `DummyLogger` / `DummyArgs` (in test scripts, e.g., `alpine_explorer/test_class.py:10`, `alpine_explorer/smoke_test.py:121`).

## Code Style

**Formatting:**
- No automated formatter (`black`, `ruff`, `autopep8`, `yapf`) or `.editorconfig` / `pyproject.toml` is configured.
- `alpine_explorer/.vscode/settings.json` only sets `"python-envs.defaultEnvManager": "ms-python.python:system"`.
- Follow PEP 8 4-space indentation across all `.py` files.
- Align `=` vertically for grouped constant blocks and related attribute assignments:
  ```python
  # alpine_explorer/config.py:5-9
  BAND_BLUE      = 2   # Blue (~490nm)      — used for BRIGHTNESS
  BAND_GREEN     = 3   # Green I (~531nm)   — used for SNOW_INDEX numerator, BRIGHTNESS
  BAND_RED       = 6   # Red (~665nm)       — used for NDVI, BRIGHTNESS
  BAND_RED_EDGE  = 7   # Red Edge (~705nm)  — used for SNOW_INDEX_RE denominator
  BAND_NIR       = 8   # NIR (~865nm)       — used for NDVI, SNOW_INDEX denominator
  ```
- Separate major classes and pipeline stages with Unicode box-drawing banners (`# ═══...═══` for top-level sections, `# ── Step N: ... ──` for logical blocks inside functions).
- Target 80–120 characters per line for Python logic; inline HTML/CSS/SVG template strings in `alpine_explorer/app.py` and `alpine_explorer/core/map_renderer.py` may exceed 120 characters.

**Linting:**
- No static linter or type checker (`flake8`, `ruff`, `pylint`, `mypy`) is configured or installed.
- Verify syntax before committing UI/module edits using `python -m py_compile <file>.py` (as codified in `alpine_explorer/scratch/phase9_validation.py:78`).

**Type Annotations:**
- Type annotations are optional and currently sparse; add them on new dataclasses, public data structures, and tensor-transforming `nn.Module` signatures:
  - Example dataclass (`alpine_explorer/core/pipeline_logger.py:5-11`):
    ```python
    @dataclass
    class LogEntry:
        stage: str
        event: str
        detail: str
        timestamp: str
        icon: str
    ```
  - Example tensor signature (`alpine_explorer/core/terrain_classifier.py:175-189`):
    ```python
    def __init__(self, embed_dim: int = 96, patch_size: int = 4):
    ...
    def forward(self, dem: torch.Tensor) -> torch.Tensor:
    ```
- When omitting annotations on legacy/NumPy functions, document input/output shapes and dtypes in the docstring.

**Determinism:**
- Enforce deterministic seeding at every entry point (`alpine_explorer/app.py:10-17`, `alpine_explorer/core/terrain_classifier.py:24-25`, `alpine_explorer/phase6_train.py:162-164`):
  ```python
  np.random.seed(42)
  torch.manual_seed(42)
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False
  ```

## Import Organization

**Order:**
1. Standard library (`os`, `sys`, `json`, `csv`, `random`, `argparse`, `math`, `datetime`, `dataclasses`, `typing`)
2. Third-party ML/geospatial/UI libraries (`numpy`, `pandas`, `torch`, `torchvision`, `transformers`, `rasterio`, `PIL`, `sklearn`, `scipy`, `folium`, `streamlit`, `plotly`)
3. Local project imports (`from config import ...`, `from core.<module> import ...`)

**Path Aliases & `sys.path` Conventions:**
- No package manifest (`pyproject.toml` / `setup.py`) or path aliases are defined.
- All modules assume `alpine_explorer/` is on `sys.path` (standard working directory is `alpine_explorer/`). Import configuration directly as `from config import ...` and sibling core modules as `from core.<module> import ...` — never use relative imports (`from .foo import ...`).
- Standalone scripts invoked from nested directories (`alpine_explorer/core/train.py:35`, `alpine_explorer/phase6_train.py:27`, `alpine_explorer/scratch/phase9_validation.py:5`, `alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py:11-12`) must explicitly prepend `alpine_explorer/` to `sys.path` before local imports:
  ```python
  sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
  ```
- Offline training/evaluation scripts (`alpine_explorer/scratch/phase6_4/train_exp_b.py:1-6`, `evaluate_locked_test.py:1-6`) must set GDAL/HuggingFace environment guards before importing `rasterio` or `transformers`:
  ```python
  import os
  os.environ['GDAL_CACHEMAX'] = '64'
  os.environ['HF_HUB_OFFLINE'] = '1'
  os.environ['TRANSFORMERS_OFFLINE'] = '1'
  ```

**Lazy & Guarded Imports:**
- Guard optional heavy dependencies at module load with `try/except ImportError` and a boolean flag (`HAS_TRANSFORMERS` in `alpine_explorer/core/terrain_classifier.py:27-32`).
- Defer heavy or conditionally used imports (`scipy.ndimage`, `rasterio`, `core.tif_loader.TifLoader`) inside methods when only needed on specific code paths (e.g., `alpine_explorer/core/satellite_data.py:21`, `alpine_explorer/core/tif_loader.py:51`, `alpine_explorer/core/terrain_classifier.py:363`).

## Error Handling

**Patterns:**
- **Graceful degradation in inference/UI pipeline (`alpine_explorer/core/` and `alpine_explorer/app.py`):**
  - Catch `Exception as e`, record a structured error/warning entry via `self.logger.log(...)`, and return a safe fallback instead of crashing the Streamlit app:
    - `TifLoader.load_tif()` (`alpine_explorer/core/tif_loader.py:135-138, 301-303`) returns `(None, None, None, None, None, {"source": "Fallback Generator", "resolution": "Simulated"})` when a GeoTIFF is missing or unreadable.
    - `TifLoader.load_dem_tile()` (`alpine_explorer/core/tif_loader.py:81-105`) catches rasterio errors and falls back to a constant `(H, W)` float32 elevation plane derived from `HILL_STATIONS`.
    - UDM2 mask integration (`alpine_explorer/core/tif_loader.py:236-267`) isolates its own `try/except` so UDM2 failures fall back to the spectral cloud mask without aborting tile ingestion.
    - `TerrainClassifier.__init__()` (`alpine_explorer/core/terrain_classifier.py:398-422`) catches missing checkpoints or load errors, sets `self.model = None`, and `classify()` falls back to uniform `raw_probs` grounded by deterministic spectral and geographic rules.
    - `AHPEngine.compute_score()` (`alpine_explorer/core/ahp_engine.py:32-47`) gates cloud cover > `MAX_CLOUD_FRACTION` (`0.70`) and returns a structured result with `"verdict": "DATA_INSUFFICIENT"` rather than raising.
  - Strict-mode UI boundary (`alpine_explorer/app.py:284-286`): when `img is None`, call `st.error(...)` followed by `st.stop()` rather than proceeding with synthetic data.
- **Fail-fast in training and validation scripts (`alpine_explorer/phase6_train.py`, `alpine_explorer/core/train.py`, `alpine_explorer/scratch/`):**
  - Raise `FileNotFoundError` or `ValueError` for missing manifests/band mismatches (`alpine_explorer/core/train.py:68`, `alpine_explorer/test_cloud_mask.py:26-29`), or assert exact dataset cardinalities (`alpine_explorer/phase6_train.py:178-179`).
  - Handle `KeyboardInterrupt` and CUDA OOM (`RuntimeError` checking `"out of memory" in str(e).lower()`) in long training loops by writing an emergency checkpoint before `sys.exit(...)` (`alpine_explorer/phase6_train.py:366-382`).
  - Always write checkpoints atomically using a `.tmp` file + `os.replace(tmp_path, path)` (`alpine_explorer/phase6_train.py:141-155`).

## Logging

**Framework:**
- Custom in-memory structured logger `PipelineLogger` (`alpine_explorer/core/pipeline_logger.py`) for all application pipeline components.
- Do NOT use Python's stdlib `logging` module in `alpine_explorer/core/` (only `transformers.logging.set_verbosity_error()` is used to mute HuggingFace warnings in `alpine_explorer/core/terrain_classifier.py:28-29`).

**Patterns:**
- Inject `logger: PipelineLogger` as the first constructor argument of every core pipeline class (`SatelliteDataPipeline`, `TifLoader`, `TerrainClassifier`, `AHPEngine`, `HistoricalEngine`, `MapRenderer`).
- Log via `self.logger.log(stage, event, detail, icon)` using the five canonical stage tags styled in `alpine_explorer/app.py:524`:
  - `"INGESTION"` (`#457b9d`) — GeoTIFF/DEM/spectral loading (`TifLoader`, `SatelliteDataPipeline`)
  - `"VISION"` (`#7f5af0`) — Swin-T inference, Sobel/NDVI/cloud masks, grounding rules (`TerrainClassifier`)
  - `"AHP"` (`#e9c46a`) — Eigenvector weights, CR validation, cloud gating, final score (`AHPEngine`)
  - `"VALIDATION"` (`#2a9d8f`) — Historical baseline variance & anomaly search (`HistoricalEngine`)
  - `"MAP"` (`#e76f51`) — Folium terrain & safety heatmap rendering (`MapRenderer`)
- When calling `TifLoader` inside PyTorch `Dataset.__getitem__` loops, pass a local `_SilentLogger` stub (`def log(self, *args): pass`) to avoid unbounded memory growth (`alpine_explorer/core/train.py:127-131`, `alpine_explorer/phase6_train.py:120-123`).
- For CLI training, evaluation, and verification scripts, use `print()` with emoji prefixes (`📦`, `🖥️`, `💾`, `✅`, `⚠️`, `❌`, `🛑`) and `flush=True` in buffered/long-running loops (`alpine_explorer/scratch/phase6_4/train_exp_b.py:75`).

## Comments

**When to Comment:**
- Document domain physics and sensor specifics inline: PlanetScope 1-indexed vs 0-indexed band numbers (`alpine_explorer/core/tif_loader.py:160-165, 244-245`), reflectance scaling caps (`10000.0`), wavelength mappings (`alpine_explorer/config.py:5-9`), and snow-cloud disambiguation rationales (`alpine_explorer/core/loss.py:170-178`, `alpine_explorer/core/tif_loader.py:252-254`).
- Label multi-step pipelines sequentially with `# ── STEP N: ... ──` (`alpine_explorer/core/terrain_classifier.py:444-698`).

**Docstrings:**
- Include a module-level docstring at the top of core architectural and CLI files explaining architecture choices, CLI usage, and data layout (`alpine_explorer/core/loss.py:1-18`, `alpine_explorer/core/terrain_classifier.py:1-11`, `alpine_explorer/core/train.py:1-22`, `alpine_explorer/validation_suite.py:1-15`).
- Document `nn.Module` classes using NumPy-style sections (`Components`, `Parameters` with underlined dashes) and document `forward()` tensor shapes explicitly:
  ```python
  # alpine_explorer/core/terrain_classifier.py:275-282
  """
  pixel_values:         (B, 3, 224, 224) — RGB, normalized by HF processor
  dem:                  (B, 1, 224, 224) — DEM tile normalized to [0, 1], or None
  month:                int 1-12 or LongTensor (B,)
  snow_susceptibility:  float 0-1 — station-specific snow likelihood
  return_logits:        bool — if True, returns raw pre-softmax logits for training loss
  Returns:              (B, num_classes) probabilities or logits, elev_diag dict
  """
  ```

## Function Design

**Size:**
- Keep pure computation and scoring helpers concise (10–45 lines): `to_reflectance` (`alpine_explorer/core/tif_loader.py:10-18`), `compute_cloud_mask` (`alpine_explorer/core/tif_loader.py:20-57`), `iou_per_class` (`alpine_explorer/core/evaluator.py:9-20`), `_score_safety` / `_score_weather` / `_score_accessibility` / `_score_scenic` (`alpine_explorer/core/ahp_engine.py:72-179`).
- Note that pipeline orchestrators and UI entry points are currently monolithic (`TerrainClassifier.classify` ~290 lines, `TifLoader.load_tif` ~197 lines, `app.py:main` ~350 lines); when extending them, extract new logic into focused private helpers rather than expanding the main body.

**Parameters:**
- Bind tunable thresholds to constants imported from `config.py` as default keyword arguments (`def compute_score(self, p, cloud_mask=None, max_cloud_fraction=MAX_CLOUD_FRACTION)` in `alpine_explorer/core/ahp_engine.py:24`; `def compute_cloud_mask(bands, bright_thresh=CLOUD_BRIGHTNESS_THRESH, ...)` in `alpine_explorer/core/tif_loader.py:20`).
- Default optional spectral/DEM maps to `None` (`snow_score_map=None, brightness_map=None, ndvi_map=None, cloud_mask=None, dem_map=None` in `alpine_explorer/core/terrain_classifier.py:427-428`) so classifiers remain runnable with RGB-only inputs.

**Return Values:**
- Return plain `dict` payloads for structured engine outputs (`AHPEngine.compute_score`, `HistoricalEngine.validate`, `evaluator.evaluate`).
- When attaching traceability metadata to an existing `dict` return contract, subclass `dict` to preserve backward compatibility — follow the `ClassificationResult(dict)` pattern in `alpine_explorer/core/terrain_classifier.py:373-382` (dict keys hold final probabilities; `.raw_probs` and `.spectral_evidence` attach provenance).
- Return `(primary_tensor, diagnostics_dict)` 2-tuples from neural `forward()` methods (`SwinTerrainHead.forward`, `ElevationAwareGate.forward`, `DynamicFocalLoss.forward`).
- Clamp probability distributions to sum to `1.0` after rounding by adjusting the dominant class (`alpine_explorer/core/terrain_classifier.py:693-696`), and clamp AHP/safety scores to `[0, 100]` (`max(0, min(100, score))`).

## Module Design

**Exports:**
- Modules do not declare `__all__`; all top-level classes, functions, and constants are public unless underscore-prefixed.
- Preserve backward compatibility when renaming classes via module-level aliases (e.g., `WeightedTerrainLoss = DynamicFocalLoss` in `alpine_explorer/core/loss.py:217`).
- Centralize domain constants, band indices, station metadata, and thresholds in `alpine_explorer/config.py` (which also expands `"default"` monthly baselines across months `1..12` at import time in `alpine_explorer/config.py:98-103`). Import `TERRAIN_CLASSES` from `config.py` rather than redefining class lists locally (avoid duplicating `CLASS_NAMES` as currently done in `alpine_explorer/core/evaluator.py:7`).

**Barrel Files:**
- `alpine_explorer/core/__init__.py` is intentionally empty (0 bytes). Do not add re-export barrels; import symbols directly from their concrete submodule (`from core.terrain_classifier import TerrainClassifier`).

**State & Caching:**
- Cache heavy PyTorch/HuggingFace weights at the class level (`TerrainClassifier._cached_model`, `TerrainClassifier._cached_processor` in `alpine_explorer/core/terrain_classifier.py:388-389`) and cache per-run Streamlit pipeline outputs in `st.session_state.results` (`alpine_explorer/app.py:310-323`).

## Commit & Workflow Conventions

- Per `PROJECT_RULES.md` and `GSD-STYLE.md`, format commit messages as Conventional Commits: `type(scope): description` where `type` ∈ `{feat, fix, docs, refactor, test, chore}` and `scope` is the phase or component (e.g., `feat(phase-6): ...`).
- Follow atomic commits (one task = one commit) and capture empirical verification output before marking work complete.

---

*Convention analysis: 2026-11-18*
