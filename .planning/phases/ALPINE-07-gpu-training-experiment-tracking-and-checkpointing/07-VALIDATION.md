# Phase 7: GPU Training, Experiment Tracking and Checkpointing - Validation Strategy

**Document Status:** Locked  
**Phase:** ALPINE-07-gpu-training-experiment-tracking-and-checkpointing  
**Date:** 2026-11-20  
**Requirements Covered:** `TRAIN-01`, `TRAIN-02`, `TRAIN-03`  
**Decisions Enforced:** `D-01` through `D-13`  

---

## 1. Validation Architecture & Modularization

The GPU training pipeline and experiment tracking system for Phase 7 is implemented across modular components:

```
alpine_explorer/
├── configs/
│   └── train_config.yaml             # Complete training, hardware, loss, and telemetry configuration
├── core/
│   └── training_pipeline.py          # LabelSufficiencyGate, MeasuredWarmupSizer, CheckpointManager,
│                                     # ExperimentTracker, and Trainer classes
scripts/
└── train_model.py                    # Production CLI runner with pre-flight validation and dry-run modes
tests/
├── test_training_components.py       # Wave 1 unit tests: Gate, Warmup, Checkpoint, and Tracker
└── test_training_smoke.py            # Wave 2 comprehensive test matrix (TEST-01 to TEST-08)
```

---

## 2. Comprehensive Test Matrix (`tests/test_training_smoke.py`)

The automated test suite evaluates 8 critical criteria across hardware boundaries, scientific safety gates, and state persistence:

| Test ID | Test Name | Target Component | Verifies Requirement | Description & Success Criteria |
| :---: | :--- | :--- | :---: | :--- |
| **TEST-01** | `test_label_sufficiency_gate_rejection` | `LabelSufficiencyGate` | `TRAIN-02`, `D-03` | Ingests real 197 `supervised_train` samples (Munsyari Jan). Asserts that `InsufficientClassLabelsError` is raised with missing classes `['forest', 'water', 'urban', 'cloud']`. |
| **TEST-02** | `test_label_sufficiency_gate_partial_pass` | `LabelSufficiencyGate` | `TRAIN-02`, `D-03` | Evaluates sub-split with `allow_partial_classes=True` or `required_classes=['snow_ice', 'barren']`. Asserts validation passes cleanly and returns class summary dictionary. |
| **TEST-03** | `test_measured_warmup_sizer_peak_vram` | `MeasuredWarmupSizer` | `TRAIN-01`, `D-06` | Executes measured warmup on CUDA (or CPU fallback). Verifies that candidate batch sizes (16, 8, 4) are tested through forward + backward + optimizer steps and selection fits $< 3.5\text{ GB}$ VRAM. |
| **TEST-04** | `test_trainer_forward_backward_step` | `Trainer` | `TRAIN-01`, `ARCH-03` | Runs 1 synthetic step through `Trainer`. Verifies raw unnormalized logits contract, non-zero gradient computation, AMP `GradScaler` unscaling, and parameter updates. |
| **TEST-05** | `test_checkpoint_manager_multi_save` | `CheckpointManager` | `TRAIN-03`, `D-01` | Runs 2 synthetic validation steps where epoch 1 has higher Macro-F1 and epoch 2 has higher Snow-F1. Verifies that `best_macro_f1.pt`, `best_snow_f1.pt`, and `latest_checkpoint.pt` are all created atomically. |
| **TEST-06** | `test_checkpoint_manager_resume_state` | `CheckpointManager` | `TRAIN-03`, `D-01` | Saves `latest_checkpoint.pt` and reloads it into a fresh model and optimizer. Verifies that parameter weights, optimizer states, epoch number, and metrics match exactly. |
| **TEST-07** | `test_experiment_tracker_artifacts` | `ExperimentTracker` | `TRAIN-01`, `D-09` | Logs 3 synthetic epochs. Verifies creation of `train_config_resolved.yaml`, valid JSON Lines in `metrics.jsonl`, valid columns in `training_history.csv`, and PNG file header in `training_curve.png`. |
| **TEST-08** | `test_brownfield_asset_preservation` | File Integrity | Brownfield Rule | Computes SHA256 hashes of `scratch/phase6_4/checkpoints_b/best_model.pt` (`df11f37...`) and `scratch/phase7/human_review_v2_frozen.csv` (`f63e0bc...`). Asserts cryptographic match. |

---

## 3. Hardware & Memory Constraints

- **Hardware Target:** NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM).
- **Peak VRAM Cap:** $\le 3.5\text{ GB}$ peak VRAM throughout training (leaving $\ge 500\text{ MB}$ safety headroom for Windows DWM and display buffers).
- **Measured CUDA Warmup:** Sizing does not assume batch size 16 fits from forward pass measurements alone. The pipeline empirically runs full forward, backward, and optimizer updates across candidate batch sizes (16, 8, 4).
- **Prohibition of Routine Cache Emptying:** Routine calls to `torch.cuda.empty_cache()` every 100 steps are explicitly prohibited to prevent GPU synchronization pipeline bubbles and native allocator memory fragmentation.
- **Mixed Precision:** PyTorch AMP (`torch.amp.autocast('cuda')` with `torch.amp.GradScaler('cuda')`).
- **CPU Fallback:** All modules gracefully execute on CPU when CUDA is unavailable (e.g., in CI or offline test environments).

---

## 4. Acceptance Criteria & Quality Gates

1. **Gate Rejection:** `LabelSufficiencyGate` strictly blocks full six-class training on the current 197-sample Munsyari Jan dataset, raising `InsufficientClassLabelsError`.
2. **Decoupled Checkpoints:** `CheckpointManager` successfully persists `best_macro_f1.pt`, `best_snow_f1.pt`, and `latest_checkpoint.pt` with atomic file swapping.
3. **Loss Contract:** Uniform focal loss baseline ($\alpha_c = 1.0, \gamma = 2.0$) operates strictly on unnormalized raw logits. Zero class weights are calculated from missing classes or evaluation splits.
4. **Controlled Baseline:** Model initializes in RGB-only mode (`in_channels=3`, `dem=None`, `month=None`) with `MorphologicalRidgeOverride` disabled by default.
5. **Pass Rate:** 100% of tests in `tests/test_training_smoke.py` pass.
6. **Zero Regression:** All existing 106 tests across the repository pass without error.
7. **Asset Immutability:** SHA256 hashes of `human_review_v2_frozen.csv` and `checkpoints_b/best_model.pt` remain identical.
