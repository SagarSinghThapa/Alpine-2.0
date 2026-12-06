# Phase 7: GPU Training, Experiment Tracking and Checkpointing - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-20  
**Phase:** 7-GPU Training, Experiment Tracking and Checkpointing  
**Areas discussed:** Model Selection & Checkpoint Strategy, Class Imbalance & Focal Loss Calibration, VRAM Safety & Hardware Guardrails, Experiment Tracking & Telemetry, Multi-Modal Feature Ingestion Strategy  

---

## 1. Model Selection & Checkpoint Strategy (TRAIN-03)

| Option | Description | Selected |
| :--- | :--- | :---: |
| **Composite Selection Score with Anti-Collapse Guard (1A)** | $\text{Score} = \text{Macro-F1} + 1.5 \times \text{Snow-F1}$ with 50% majority hallucination filter; single `best_model.pt` | |
| **Pure Validation Macro-F1 (1B)** | Save `best_model.pt` strictly based on unweighted validation Macro-F1 across all 6 classes | |
| **Decoupled Multi-Checkpoint Storage (1C)** | Save distinct checkpoints: `best_macro_f1.pt`, `best_snow_f1.pt`, and `latest_checkpoint.pt` for independent Phase 8 evaluation | ✓ |

**User's choice:** Option 1C.  
**Notes:** Decouples macro operating performance from safety-critical snow recall, providing flexible checkpoints for Phase 8 scientific evaluation. Historical baseline checkpoint `scratch/phase6_4/checkpoints_b/best_model.pt` remains permanently frozen.

---

## 2. Class Imbalance & Focal Loss Calibration (TRAIN-02)

| Option | Description | Selected |
| :--- | :--- | :---: |
| **Baseline-Calibrated Hybrid with Config Toggle (2A)** | Baseline Phase 6.4 weights ($\alpha = [0.8, 2.5, 1.2, 1.5, 1.0, 1.5]$) with optional data-driven toggle | |
| **Strict Data-Driven Inverse Frequency (2B)** | Compute inverse class frequencies dynamically from 197 Munsyari Jan training samples | |
| **Unweighted Uniform Focal Loss (2C)** | Set $\alpha_c = 1.0$ for all classes with pure $\gamma = 2.0$ focal loss focusing | ✓ |

**User's choice:** Option 2C with mandatory Label-Sufficiency Gate.  
**Notes:** 
- Strict prohibition against computing class weights from missing classes (e.g. division by zero) or using evaluation-set frequencies (which causes evaluation leakage).
- Implement the complete GPU training infrastructure, but do NOT launch full six-class training yet.
- Mandatory `LabelSufficiencyGate` ensures training halts with a descriptive error if the training split lacks sufficient samples across all six classes (currently 197 samples contain only snow/ice and barren).

---

## 3. VRAM Safety, Batch Sizing & Hardware Guardrails (TRAIN-01)

| Option | Description | Selected |
| :--- | :--- | :---: |
| **Balanced Staged Freezing with VRAM Watchdog (3A)** | Batch size 16, AMP FP16, `empty_cache()` every 100 steps, alert at 3.4 GB | |
| **Conservative Low-Memory Profile (3B)** | Batch size 8, gradient accumulation 4, gradient checkpointing on unconditionally, cap at 2.2 GB | |
| **Measured CUDA Warmup & Dynamic Auto-Tuning (3C)** | Measured CUDA warmup with forward, backward, and optimizer steps to determine safe batch sizes on RTX 3050 4 GB GPU | ✓ |

**User's choice:** Option 3C with specific hardware directives.  
**Notes:**
- Do not assume batch size 16 fits based on forward-pass VRAM measurements alone; backward activations and AdamW optimizer states consume significant memory.
- Avoid using `torch.cuda.empty_cache()` every 100 steps as routine memory management (causes CUDA synchronization overhead and memory fragmentation). Rely on PyTorch's native caching allocator and proper batch sizing.

---

## 4. Experiment Tracking, Telemetry & Reproducibility (TRAIN-01, TRAIN-03)

| Option | Description | Selected |
| :--- | :--- | :---: |
| **Fully Local Structured Artifacts + Optional TensorBoard (4A)** | Structured directory (`runs/train_YYYYMMDD_HHMMSS/`) with config snapshot, streaming `metrics.jsonl`, CSV spreadsheet, convergence plot, and optional `--tensorboard` flag | ✓ |
| **Minimalist Headless CSV & JSON Only (4B)** | Output only `metrics.jsonl` and checkpoints with no plotting or TensorBoard dependencies | |
| **TensorBoard Required by Default (4C)** | Force TensorBoard event logging on by default for live browser tracking | |

**User's choice:** Option 4A.  
**Notes:** 100% local, self-contained scientific artifacts with zero external SaaS requirements. Deterministic seed 42 enforced across PyTorch, CUDA, NumPy, and random.

---

## 5. Multi-Modal Feature Routing & Training Baseline

| Option | Description | Selected |
| :--- | :--- | :---: |
| **Standard RGB + DEM + Month with Multi-Band Smoke Verification (5A)** | Train primary supervised epochs using RGB + DEM + month; smoke test 4-band/8-band | |
| **RGB-Only Controlled Baseline (5B)** | Initial training baseline operates strictly on RGB bands (`dem=None`, `month=None` by default). Multi-band and DEM kept available for later comparisons | ✓ |
| **Channel-Masked Data Augmentation (5C)** | Random dropout applied to DEM tiles during training | |

**User's choice:** Option 5B.  
**Notes:** 
- RGB-only training serves as the initial clean, controlled baseline.
- Four-band, eight-band, and DEM mid-fusion experiments remain accessible for subsequent ablation studies.
- Morphological ridge override kept disabled by default in training/validation passes until independently validated.

---

## 6. Summary of User-Mandated Safeguards

1. Implement complete GPU training infrastructure, but do not launch full six-class training yet.
2. Enforce a `LabelSufficiencyGate`: 197 training samples currently contain only snow/ice and barren, so full six-class training must fail clearly until all classes have sufficient verified examples.
3. Preserve all 156 locked-test samples and 157 validation samples under strict evaluation reservations.
4. Use a measured CUDA warmup (forward, backward, and optimizer steps) to determine safe batch sizes on the RTX 3050 4 GB GPU.
5. Do not assume batch size 16 fits based on forward-pass VRAM measurements alone.
6. Avoid using `torch.cuda.empty_cache()` every 100 steps as routine memory management.
7. Use RGB-only training as the initial controlled baseline; keep 4-band, 8-band, and DEM available for later comparisons.
8. Keep morphological ridge override disabled by default until independently validated.
9. Do not calculate class weights from missing classes or use evaluation-set frequencies.
10. Preserve historical checkpoints (`scratch/phase6_4/checkpoints_b/best_model.pt`) and all existing data.

---

## the agent's Discretion

- Sizing and design of the `LabelSufficiencyGate` reporting interface.
- Measured warmup execution helper structure and synthetic batch profiling routines.
- Structure of the unit tests in `tests/test_training_smoke.py`.

## Deferred Ideas

- Full 6-class training execution: Deferred until ground-truth annotations cover all 6 canonical classes with sufficient sample counts.
- Pre-training on 1,104 `ssl_train_pool` patches: Deferred to future self-supervised learning milestone.
- Morphological ridge override calibration: Deferred to Phase 8 independent evaluation.
