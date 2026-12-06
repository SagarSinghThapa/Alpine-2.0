---
last_mapped_commit: b523a718ca05a0e5f10e5cb17dd6dc2550854e9e
last_mapped_at: 2026-11-18
---
# Testing Patterns

**Analysis Date:** 2026-11-18

## Test Framework

**Runner:**
- No test runner framework is actively invoked by the codebase; all tests are standalone executable Python scripts driven by `if __name__ == "__main__":` (or top-level script execution).
- Environment note: `pytest 9.2.0` is installed in the repository-root virtual environment (`.venv/Scripts/python.exe`, Python 3.13.3), alongside `torch 2.10.0+cu130`, `transformers 5.3.0`, `rasterio 1.5.0`, `scikit-learn 1.9.0`, and `streamlit 1.55.0`. The nested `alpine_explorer/.venv` contains bare Python 3.13.3 with no installed packages.
- Config: Not detected (no `pytest.ini`, `pyproject.toml`, `setup.cfg`, or `tox.ini`).

**Assertion Library:**
- Native Python `assert` statements (`assert len(train_ds) == 16698`, `assert not np.isnan(snow_score).any()`)
- Numerical tolerances via `numpy.allclose(...)` and `torch.allclose(..., atol=1e-3)`
- Imperative pass/fail exit-code checks (`if ...: print("FAIL: ..."); sys.exit(1)`)
- Empirical ML metrics via `scikit-learn` (`classification_report`, `confusion_matrix`, `f1_score`, `precision_score`, `recall_score`, `cohen_kappa_score`)

**Run Commands:**

```powershell

# Activate root virtual environment (required — alpine_explorer/.venv is empty)

.\.venv\Scripts\Activate.ps1

# Core component & integration tests (run from alpine_explorer/)

cd alpine_explorer
python test_model.py                          # SwinTerrainHead forward pass smoke test
python test_loader.py                         # TifLoader multi-station GeoTIFF ingestion test
python test_class.py                          # TifLoader + TerrainClassifier end-to-end check
python test_cloud_mask.py                     # UDM2 vs PlanetScope 8-band alignment & PNG preview
python smoke_test.py                          # GPU AMP train/val/checkpoint smoke test
python scratch/phase9_validation.py           # Normal + missing-checkpoint fallback + app.py syntax

# Phase 6.4 contract & manifest tests (run from repo root D:\1830639)

python alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py
python alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py
python alpine_explorer/scratch/phase6_4/test_batch_load.py

# Empirical evaluation & failure analysis (run from alpine_explorer/)

python validation_suite.py --mode evaluate    # Confusion matrix on validation_dataset/
python failure_analysis.py --html             # Scene-level baseline/pixel deviation audit
python phase6_train.py --dry_run              # Dataset + model initialization check

# GSD repo structure validators (run from repo root)

.\scripts\validate-all.ps1
```

## Test File Organization

**Location:**
- No dedicated `tests/` directory exists.
- Component tests, smoke tests, and evaluation suites live flat at `alpine_explorer/` root.
- Phase-specific contract verifiers, synthetic logic tests, dataset integrity audits, and locked-test evaluators live under `alpine_explorer/scratch/` and phase subdirectories (`phase6_2/`, `phase6_2_cloudmask/`, `phase6_3/`, `phase6_4/`).

**Naming:**
- `test_<component>.py` — targeted component/contract checks (`alpine_explorer/test_model.py`, `alpine_explorer/test_loader.py`, `alpine_explorer/test_class.py`, `alpine_explorer/test_cloud_mask.py`, `alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py`, `alpine_explorer/scratch/phase6_4/test_batch_load.py`)
- `smoke_test.py` — end-to-end GPU training/checkpoint sanity check (`alpine_explorer/smoke_test.py`)
- `verify_<feature>.py` — contract, dataset integrity, and checkpoint checks (`alpine_explorer/scratch/verify.py`, `alpine_explorer/scratch/phase6_2/verify_snow_protection.py`, `alpine_explorer/scratch/phase6_2/verify_udm2_integration.py`, `alpine_explorer/scratch/phase6_2_cloudmask/verify_checkpoint.py`, `alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py`)
- `validation_suite.py` / `phase9_validation.py` — multi-stage empirical and logic validation (`alpine_explorer/validation_suite.py`, `alpine_explorer/scratch/phase9_validation.py`)
- `evaluate_<target>.py` / `failure_analysis.py` — held-out TEST/VAL model evaluation and failure diagnostics (`alpine_explorer/failure_analysis.py`, `alpine_explorer/scratch/evaluate_test.py`, `alpine_explorer/scratch/phase6_4/evaluate_locked_test.py`)

**Structure:**

```text
alpine_explorer/
├── test_model.py                       # Forward pass smoke test on SwinTerrainHead
├── test_loader.py                      # Multi-station TifLoader verification
├── test_class.py                       # TifLoader + TerrainClassifier check
├── test_cloud_mask.py                  # UDM2 alignment & diagnostic RGBA/PNG generator
├── smoke_test.py                       # Phase 6 GPU/AMP + checkpoint smoke test
├── validation_suite.py                 # Patch extraction & labeled accuracy/confusion matrix CLI
├── failure_analysis.py                 # Scene-level baseline/pixel/snow-cloud failure audit
├── check_images.py                     # MD5 hash & band mean sanity check
└── scratch/
    ├── phase9_validation.py            # End-to-end normal + fallback + py_compile suite
    ├── verify.py                       # Dataset merge & 224x224 spatial non-overlap checks
    ├── evaluate_test.py                # Held-out TEST split evaluation against checkpoints
    ├── test_data/                      # Minimal synthetic 4-band & 8-band GeoTIFF fixtures
    │   ├── labels.csv
    │   └── images/{dummy4.tif, dummy8.tif}
    ├── phase6_2/
    │   ├── verify_snow_protection.py   # Pure synthetic UDM2 snow-protection mask unit test
    │   └── verify_udm2_integration.py  # Live TifLoader UDM2 integration check
    ├── phase6_2_cloudmask/
    │   └── verify_checkpoint.py        # Checkpoint key & weight loading verifier
    └── phase6_4/
        ├── test_preprocessing_contract.py  # 8-band/4-band ordering & reflectance scaling
        ├── verify_model_loss_contract.py   # Manifest isolation, raw logits, AMP, anti-collapse
        ├── test_batch_load.py              # DataLoader batch shape & RAM/RSS leak check
        ├── evaluate_exp_b.py               # Experiment B VAL evaluation
        ├── evaluate_exp_c.py               # Experiment C VAL evaluation
        ├── compare_exp_b_vs_c.py           # Markdown audit report generator
        ├── tune_threshold_validation.py    # Validation-only threshold calibration
        └── evaluate_locked_test.py         # Locked 156-sample TEST evaluation
```

## Test Structure

**Suite Organization (Contract Test Pattern):**
Follow the function-grouped contract test pattern from `alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py`:

```python
import os
import sys
import torch
import numpy as np

# Ensure repository root and alpine_explorer are in path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..', 'alpine_explorer')))

from config import TERRAIN_CLASSES, NUM_CLASSES
from core.terrain_classifier import SwinTerrainHead
from core.loss import WeightedTerrainLoss

def test_model_loss_contract():
    print("\n=== Testing Model Logit Contract & Multi-Metric Checkpoint Selection ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SwinTerrainHead().to(device)
    # ... arrange dummy tensors, assert shapes/invariants, verify gradients ...
    assert raw_logits.shape == (B, NUM_CLASSES), f"Unexpected raw_logits shape: {raw_logits.shape}"
    assert model.fc2.weight.grad is not None, "Gradient missing in classification head fc2"
    print("PASS: Raw-logit contract, mixed-precision amp, and gradient flow verified.")

if __name__ == "__main__":
    test_dataset_manifest_integrity()
    test_model_loss_contract()
```

**Suite Organization (Pipeline Logic & Exit-Code Pattern):**
Follow the stateful verification pattern from `alpine_explorer/scratch/phase9_validation.py`:

```python
def phase9_test():
    logger = PipelineLogger()
    classifier = TerrainClassifier(logger)
    ahp = AHPEngine(logger)
    sdp = SatelliteDataPipeline(logger)

    img, snow_score_map, brightness_map, ndvi_map, cloud_mask, metadata, dem_map = sdp.fetch_image(
        city, month, expected_dist
    )
    if img is None:
        print(f"FAIL: No GeoTIFF found for {city} month {month}")
        sys.exit(1)

    res = classifier.classify(
        img, city, month,
        snow_score_map=snow_score_map, brightness_map=brightness_map,
        ndvi_map=ndvi_map, cloud_mask=cloud_mask, dem_map=dem_map,
    )
    if not isinstance(res, dict) or not hasattr(res, 'raw_probs'):
        print("FAIL: ClassificationResult contract broken")
        sys.exit(1)
```

**Patterns:**
- **Setup:** Inject `alpine_explorer/` onto `sys.path`, set offline/GDAL environment variables (`GDAL_CACHEMAX=64`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) for training/eval scripts, lock RNG seeds to `42`, and instantiate `PipelineLogger()` (or a stub logger).
- **Teardown:** Wrap destructive state changes (such as temporarily moving `checkpoints/best_model.pt` to test fallback execution in `alpine_explorer/scratch/phase9_validation.py:60-75`) in `try ... finally` blocks, and explicitly close cached `rasterio` file handles via `dataset.close()` (`alpine_explorer/scratch/phase6_4/evaluate_locked_test.py:112-118`).
- **Assertions:** Print clear `PASS:` / `[PASS]` / `FAIL:` / `[FAIL]` lines with observed vs expected values so empirical proof can be captured directly from stdout per `PROJECT_RULES.md`.

## Mocking

**Framework:** None (`unittest.mock` and `pytest-mock` are not used anywhere in the repository).

**Patterns:**
- **Inline Logger Stubs** — replace `PipelineLogger` when testing components headless or inside `Dataset.__getitem__`:
  ```python
  # alpine_explorer/test_class.py:10-13
  class DummyLogger:
      def log(self, *args):
          # Drop the last arg which is the emoji
          print("LOG:", args[:-1])
  ```
  ```python
  # alpine_explorer/core/train.py:127-129
  class _SilentLogger:
      """Suppress DEM log noise during dataset iteration."""
      def log(self, *args): pass
  ```
- **Synthetic Tensors & Arrays** — construct minimal NumPy/PyTorch inputs to isolate math, loss, and mask logic (`alpine_explorer/test_model.py:9`, `alpine_explorer/scratch/phase6_2/verify_snow_protection.py:13-17`, `alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py:96-99`):
  ```python
  # alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py:96-100
  raw_synthetic = np.array([0, 5000, 10000, 15000], dtype=np.uint16)
  refl = to_reflectance(raw_synthetic, cap=10000.0)
  expected = np.array([0.0, 0.5, 1.0, 1.0], dtype=np.float32)
  assert np.allclose(refl, expected), f"Reflectance scaling failed: got {refl}"
  ```
- **Synthetic Label/Prediction Scenarios** — verify metric and collapse-detection logic with constructed class-count arrays (`mock_true`, `mock_pred_collapse`, `mock_pred_healthy` in `alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py:159-171`).
- **Temporary State Mutation for Fallback Tests** — reset class-level cache (`TerrainClassifier._cached_model = None`) and temporarily rename checkpoint inside `try/finally` (`alpine_explorer/scratch/phase9_validation.py:58-75`).

**What to Mock:**
- Mock `PipelineLogger` with `DummyLogger` / `_SilentLogger` when testing `TifLoader`, `TerrainClassifier`, `AHPEngine`, or `Dataset` classes without UI rendering.
- Mock CLI `argparse.Namespace` with a tiny `DummyArgs` class when testing `save_checkpoint()` (`alpine_explorer/smoke_test.py:121-125`).
- Use synthetic `torch.Tensor` / `np.ndarray` inputs for unit-testing loss functions (`DynamicFocalLoss`), spectral scaling (`to_reflectance`), cloud/snow mask boolean algebra (`compute_cloud_mask`, UDM2 snow protection), and AHP scoring rules.

**What NOT to Mock:**
- Do NOT mock `rasterio` when verifying PlanetScope 8-band SuperDove vs 4-band Dove-Classic band ordering or UDM2 CRS/transform alignment (`test_preprocessing_contract.py`, `test_cloud_mask.py`).
- Do NOT mock `SwinTerrainHead` forward passes or checkpoint `load_state_dict` when validating architectural compatibility (`test_model.py`, `verify_checkpoint.py`, `verify_model_loss_contract.py`).

## Fixtures and Factories

**Test Data:**
- Minimal synthetic GeoTIFF fixture bundle in `alpine_explorer/scratch/test_data/`:
  - `alpine_explorer/scratch/test_data/images/dummy4.tif` (4-band synthetic tile)
  - `alpine_explorer/scratch/test_data/images/dummy8.tif` (8-band synthetic tile)
  - `alpine_explorer/scratch/test_data/labels.csv`:
    ```csv
    filename,class,month,city
    dummy8.tif,forest,1,Darjeeling
    dummy4.tif,cloud,6,Manali
    ```
- Ground-truth and split CSV manifests (asserted with exact row/class counts in `alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py` and `alpine_explorer/scratch/verify.py`):
  - `alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv` — human-labeled `VALIDATION` (55 patches) and locked `TEST` (156 valid patches, 10 `snow_ice`)
  - `alpine_explorer/scratch/phase6_2/train_tasks_split.csv` — scene-isolated `TRAIN` (14,439) and `VAL` (2,472 from `manali_mar26_composite.tif`, 28 `snow_ice`)
  - `alpine_explorer/scratch/phase6_2_cloudmask/train_tasks_qc.csv` — QC-filtered `TRAIN` (13,408; 1,031 cloud-contaminated dropped, all 197 `snow_ice` preserved) and `VAL` (2,472)
  - `alpine_explorer/scratch/train_tasks_v2.csv` — merged Phase 6 training manifest (16,911 rows)
- Real local satellite GeoTIFFs under `alpine_explorer/satellite_data/` are consumed directly by integration tests (`test_loader.py`, `test_class.py`, `test_cloud_mask.py`, `smoke_test.py`, `test_preprocessing_contract.py`, `phase9_validation.py`). Note: `*.tif` files are git-ignored (`.gitignore:8`), so these tests depend on local data presence.

**Location:**
- Synthetic raster fixtures: `alpine_explorer/scratch/test_data/`
- Phase manifests & evaluation reports: `alpine_explorer/scratch/phase6_*/` and `alpine_explorer/scratch/phase6_4/reports/`
- Manual patch validation directory (created on demand by `validation_suite.py --mode extract`): `alpine_explorer/validation_dataset/`

## Coverage

**Requirements:** None enforced (`coverage` / `pytest-cov` are not installed or configured).

**View Coverage:**
- Not configured. If adding formal unit tests under `pytest`, run with:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest
  ```

**Observed Coverage Snapshot:**
- **Covered by automated scripts:** `TifLoader` ingestion & UDM2 integration, `to_reflectance`, 8-band/4-band band ordering, `SwinTerrainHead` forward/logit/gradient contracts, `DynamicFocalLoss` NaN/Inf & AMP checks, `TerrainClassifier` normal + missing-checkpoint fallback, dataset split isolation & spatial non-overlap, checkpoint save/load, and `app.py` syntax compilation.
- **Not covered by automated tests:** `AHPEngine` sub-scoring edge thresholds (`_score_safety`, `_score_weather`, `_score_accessibility`, `_score_scenic`, cloud gating > 0.70), `HistoricalEngine` anomaly thresholds (`abs(diff) > 0.10`), `MapRenderer` safety grid/HTML generation, `core/evaluator.py` (`iou_per_class`, `evaluate`, `spatial_split`), and interactive Streamlit UI flows in `alpine_explorer/app.py`.

## Test Types

**Unit & Contract Tests:**
- Fast, deterministic scripts testing individual invariants with synthetic tensors/arrays or small CSV reads:
  - `alpine_explorer/test_model.py` — `SwinTerrainHead` output shape `(1, 6)` and probability sum `1.0`
  - `alpine_explorer/scratch/phase6_2/verify_snow_protection.py` — synthetic 4-pixel truth table for UDM2 snow protection mask
  - `alpine_explorer/scratch/phase6_4/test_preprocessing_contract.py` — SuperDove 8-band, Dove 4-band, and reflectance `[0, 10000] -> [0.0, 1.0]` clamping contracts
  - `alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py` — manifest counts, 0-leakage split isolation, `return_logits=True` vs `False`, AMP gradient flow, and anti-collapse selection gate

**Integration & Smoke Tests:**
- Exercise multiple pipeline stages against real GeoTIFFs, checkpoints, and GPU/CPU hardware:
  - `alpine_explorer/smoke_test.py` — loads `Phase4Dataset`, runs 2 train batches with `GradScaler`/`autocast`, gradient clipping, 1 validation batch, atomic checkpoint write (`scratch/smoke_test_ckpt.pt`), and reports peak CUDA VRAM
  - `alpine_explorer/scratch/phase9_validation.py` — runs `SatelliteDataPipeline` → `TerrainClassifier` → `AHPEngine` in normal and missing-checkpoint fallback modes, then runs `python -m py_compile app.py`
  - `alpine_explorer/test_loader.py` and `alpine_explorer/test_class.py` — verify real multi-station GeoTIFF ingestion and full classification
  - `alpine_explorer/scratch/phase6_4/test_batch_load.py` — iterates 20 `DataLoader` batches while monitoring RSS and available system memory via `psutil`

**Empirical Model Evaluation & Failure Audits:**
- `alpine_explorer/core/evaluator.py` — computes overall accuracy, macro F1, Cohen's kappa, per-class IoU, and confusion matrix, writing `outputs/evaluation_report.json`
- `alpine_explorer/validation_suite.py` — two-step CLI (`--mode extract`, `--mode evaluate`) generating `confusion_matrix.png`
- `alpine_explorer/failure_analysis.py` — audits every local `(station, month)` scene for `BASELINE_DEVIATION`, `PIXEL_DISAGREEMENT`, `SUMMER_SNOW_LEAK`, `WINTER_CLOUD_OVERRIDE`, and `LOW_CONFIDENCE`, outputting console, JSON (`failure_results.json`), and HTML (`failure_report.html`) reports
- `alpine_explorer/scratch/phase6_4/evaluate_locked_test.py` — evaluates frozen winning checkpoints on the locked 156-sample `TEST` split

**E2E / UI Tests:**
- Not used. No browser automation (Playwright/Selenium) or Streamlit `AppTest` suite exists; `alpine_explorer/app.py` is verified only via `py_compile` and manual inspection.

**Repository / GSD Validators:**
- `scripts/validate-all.ps1` (and `scripts/validate-all.sh`) orchestrates `validate-workflows`, `validate-skills`, and `validate-templates` to validate `.agent/` and `.gsd/` markdown/YAML artifacts.

## Common Patterns

**Async Testing:**
- Not applicable (the entire Python codebase is synchronous).

**GPU / Mixed-Precision & Offline Testing:**
Verify both CUDA AMP and CPU fallback paths cleanly, and set offline guards so HuggingFace never blocks on network calls (`alpine_explorer/smoke_test.py:16-61`, `alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py:81-133`):

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
with torch.amp.autocast('cuda'):
    raw_logits, elev_diag = model(
        dummy_pixels, dem=dummy_dem, month=dummy_months, return_logits=True
    )
    loss_ce = ce_criterion(raw_logits, dummy_labels)
    assert not torch.isnan(loss_ce) and not torch.isinf(loss_ce)

scaler = torch.amp.GradScaler('cuda')
scaler.scale(loss_ce).backward()
assert model.fc2.weight.grad is not None
```

*(Note: Newer `phase6_4` scripts use `torch.amp.autocast('cuda')` / `torch.amp.GradScaler('cuda')`; legacy `smoke_test.py` and `phase6_train.py` still call `torch.cuda.amp.*`. Prefer `torch.amp.*` in new tests.)*

**Error & Fallback Testing:**
Test degraded-mode fallbacks explicitly and always restore global/filesystem state in `finally` (`alpine_explorer/scratch/phase9_validation.py:57-75`):

```python
TerrainClassifier._cached_model = None
os.rename("checkpoints/best_model.pt", "checkpoints/best_model.pt.bak")
try:
    classifier_fallback = TerrainClassifier(logger)
    res_fb = classifier_fallback.classify(
        img, city, month,
        snow_score_map=snow_score_map, brightness_map=brightness_map,
        ndvi_map=ndvi_map, cloud_mask=cloud_mask, dem_map=dem_map,
    )
    if res_fb.raw_probs is not None:
        print("FAIL: raw_probs should be None in fallback mode")
        sys.exit(1)
finally:
    os.rename("checkpoints/best_model.pt.bak", "checkpoints/best_model.pt")
```

**Data Leakage & Spatial Isolation Testing:**
Assert zero scene overlap between `TEST` and `TRAIN`/`VAL` splits (`alpine_explorer/scratch/phase6_4/verify_model_loss_contract.py:68-76`) and zero `224×224` bounding-box overlap when merging new training candidates (`alpine_explorer/scratch/verify.py:33-47`):

```python
leak_train = test_scenes.intersection(train_scenes)
leak_val = test_scenes.intersection(val_scenes_set)
assert len(leak_train) == 0, f"Spatial leakage detected: TEST scene in TRAIN: {leak_train}"
assert len(leak_val) == 0, f"Spatial leakage detected: TEST scene in VAL: {leak_val}"
```

---

*Testing analysis: 2026-11-18*
