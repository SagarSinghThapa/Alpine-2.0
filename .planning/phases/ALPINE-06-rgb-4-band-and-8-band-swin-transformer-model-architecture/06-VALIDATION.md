# Phase 6: RGB, 4-Band and 8-Band Swin Transformer Model Architecture - Validation Strategy

**Document Status:** Locked  
**Phase:** ALPINE-06-rgb-4-band-and-8-band-swin-transformer-model-architecture  
**Date:** 2026-11-20  
**Requirements Covered:** `ARCH-01`, `ARCH-02`, `ARCH-03`  
**Decisions Enforced:** `D-01` through `D-16`  

---

## 1. Validation Architecture & Modularization

The neural architecture for Phase 6 is implemented as a modular hierarchy under `alpine_explorer/core/models/`, accompanied by a backward-compatible facade in `alpine_explorer/core/terrain_classifier.py`:

```
alpine_explorer/
├── core/
│   ├── models/
│   │   ├── __init__.py               # Public package exports
│   │   ├── spectral_adapters.py      # ARCH-01: MultispectralInputAdapter, 1x1 conv, gated residual
│   │   ├── ridge_detector.py         # ARCH-02: SobelEdgeDetector (replicate padding), MorphologicalRidgeOverride
│   │   └── swin_multispectral.py     # ARCH-01/02/03: MultispectralSwinTerrainClassifier, DEM mid-fusion,
│   │                                 # temporal priors, staged freezing, checkpointing, raw logit contract
│   └── terrain_classifier.py         # Backward-compatible facade re-exporting classes and inference API
tests/
└── test_model_architecture.py        # Comprehensive 11-test architectural verification suite
```

---

## 2. Comprehensive Test Matrix (`tests/test_model_architecture.py`)

The automated test suite evaluates 11 critical architectural criteria across all operational modalities:

| Test ID | Test Target | Verification Criteria | Expected Outcome | Decision / Req |
| :---: | :--- | :--- | :--- | :---: |
| **TEST-01** | Multi-Band Ingestion | Ingest synthetic tensors with channel depths $C \in \{3, 4, 8\}$ and spatial resolution $224 \times 224$. | Output logit tensor has shape strictly $(B, 6)$ with zero dimension mismatches. | ARCH-01, D-01, D-03 |
| **TEST-02** | Identity at Step 0 | Compare adapter output with RGB channels at initialization ($\alpha = -3.0$). | $x_{\text{adapted}} \equiv x[:, :3]$ with exact numerical equality (`torch.equal`). | ARCH-01, D-02, D-04 |
| **TEST-03** | Trainable Parameter Gradient Flow | Run backward pass from dummy loss; inspect `.grad` on adapter weights, DEM encoder, Swin stages 2 & 3, LayerNorm, and head. | All trainable parameters have non-null, finite gradients (`not torch.isnan`). | D-09, D-12 |
| **TEST-04** | Backbone Freezing Verification | Inspect `.grad` on Swin patch embeddings, Stage 0, and Stage 1 parameters after backward pass. | Gradients are strictly `None` or all zeros (`requires_grad == False`). | ARCH-01, D-09 |
| **TEST-05** | DEM Bypass Degradation | Evaluate model with `dem=None` vs valid DEM tensor $(B, 1, 224, 224)$. | `dem=None` executes without error, setting `dem_used=False`, `dem_gate=0.0`. | ARCH-02, D-06 |
| **TEST-06** | Temporal Bypass Degradation | Evaluate model with `month=None` vs integer month $m \in [1, 12]$. | `month=None` degrades gracefully to neutral prior without raising exceptions. | ARCH-02, D-08 |
| **TEST-07** | Morphological Ridge Override | Compare diffuse cloud patch against sharp ridge fracture patch. | Ridge patch receives $\Delta_{\text{snow}} > 0$ and $\Delta_{\text{cloud}} < 0$; diffuse cloud receives 0 adjustment. Replicate padding introduces $< 0.0001$ edge energy on flat tiles. | ARCH-02, D-05 |
| **TEST-08** | Gradient Checkpointing | Toggle `gradient_checkpointing=True` and perform backward pass. | Backward completes cleanly; forward outputs match non-checkpointed outputs within $10^{-5}$. | D-10 |
| **TEST-09** | Strict Raw Logit Contract | Evaluate `forward()`, `.predict_proba()`, and `.predict()`. | `forward()` outputs raw unbounded logits (sum $\ne 1$); `.predict_proba()` sums to $1.0 \pm 10^{-5}$; `.predict()` returns canonical taxonomy strings. | ARCH-03, D-13, D-14, D-16 |
| **TEST-10** | Offline Mock Fallback | Instantiate model with invalid backbone name under simulated offline environment. | Fallback creates deterministic mock Swin model; forward pass succeeds. | D-11 |
| **TEST-11** | Brownfield Asset Integrity | Verify SHA256 of frozen review CSV and byte size of baseline checkpoint B. | SHA256 matches `f63e0bcb028d...`; size equals 113,121,306 bytes. | Brownfield Safety |

---

## 3. Hardware & Memory Constraints

- **Execution Environment:** Windows 11 PowerShell, Python 3.13.3 (`.venv`).
- **GPU Budget:** RTX 3050 Laptop GPU (4.0 GB VRAM).
- **Inference / Unit Test Memory:** $< 1.5\text{ GB}$ peak VRAM during automated test runs.
- **Mixed Precision:** FP16 AMP compatible (`torch.amp.autocast('cuda')`).
- **Graceful Degradation:** All tests must pass cleanly on CPU when CUDA is unavailable.

---

## 4. Acceptance Criteria & Quality Gates

1. **Pass Rate:** 100% of tests in `tests/test_model_architecture.py` must pass (11/11).
2. **Zero Regression:** All existing test suites (`test_dataset_registry.py`, `test_geospatial_loader.py`, `test_spatial_buffer_engine.py`, `test_spatial_leakage.py`, `test_ground_truth_manager.py`) must continue to pass 100%.
3. **No Embedded Softmax:** Static analysis and runtime assertions confirm `forward()` contains zero softmax operations.
4. **Brownfield Preservation:** Verification confirms zero modifications to `human_review_v2_frozen.csv` or `scratch/phase6_4/checkpoints_b/best_model.pt`.
