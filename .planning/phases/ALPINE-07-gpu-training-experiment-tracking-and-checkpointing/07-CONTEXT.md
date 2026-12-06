# Phase 7: GPU Training, Experiment Tracking and Checkpointing - Context

**Gathered:** 2026-11-20  
**Status:** Ready for planning  

<domain>
## Phase Boundary

Phase 7 implements the reproducible, mixed-precision (FP16 AMP) GPU training infrastructure (`alpine_explorer/core/training_pipeline.py`, `alpine_explorer/configs/train_config.yaml`, and verification tools) for the `MultispectralSwinTerrainClassifier` on the NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM). The phase delivers a memory-watchdogged training loop, decoupled multi-checkpoint management (`best_macro_f1.pt`, `best_snow_f1.pt`, `latest_checkpoint.pt`), uniform focal loss baseline with anti-leakage safeguards, and a mandatory label-sufficiency gate. In accordance with user decisions, complete GPU training infrastructure will be implemented and verified via measured CUDA warmup and smoke testing, but full six-class training will not be launched until all required landcover classes possess sufficient verified training samples. All historical checkpoints, frozen human reviews, and evaluation splits remain strictly preserved.

</domain>

<decisions>
## Implementation Decisions

### 1. Model Selection & Checkpoint Strategy (TRAIN-03)
- **D-01 (Decoupled Multi-Checkpoint Storage [Option 1C]):** The checkpointing engine saves three distinct model checkpoints per training run under `alpine_explorer/checkpoints/` (or `runs/<run_id>/checkpoints/`):
  1. `best_macro_f1.pt`: Model state with the highest validation Macro-F1 across all evaluated classes.
  2. `best_snow_f1.pt`: Model state with the highest validation Snow-F1 score (critical for mountain safety).
  3. `latest_checkpoint.pt`: Complete training state including model weights, AdamW optimizer state, GradScaler state, epoch metadata, and loss history for seamless crash recovery.  
  — **Reversibility:** reversible — Decouples operating point selection for Phase 8 independent evaluation.
- **D-02 (Historical Checkpoint Immutability):** The historical baseline checkpoint at `alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt` (113,121,306 bytes) remains permanently frozen and read-only. Phase 7 checkpoints write exclusively to new versioned directories.  
  — **Reversibility:** one-way — Core brownfield preservation constraint.

### 2. Class Imbalance, Loss Calibration & Label Sufficiency (TRAIN-02)
- **D-03 (Label-Sufficiency Gate):** A mandatory pre-flight validation gate (`LabelSufficiencyGate`) inspects the training split before any training begins. The current 197 `supervised_train` samples (Munsyari Jan) contain only `snow_ice` (187) and `barren` (10), lacking forest, water, urban, and cloud. Full six-class training must fail clearly and cleanly with an `InsufficientClassLabelsError` detailing missing classes and sample counts, preventing model collapse or degenerate training runs.  
  — **Reversibility:** one-way — Enforces scientific integrity and prevents invalid six-class model optimization.
- **D-04 (Uniform Focal Loss Baseline [Option 2C]):** Loss defaults to unweighted focal loss ($\alpha_c = 1.0$ for all classes, $\gamma = 2.0$). Explicitly prohibits calculating class weights from missing training classes (which causes division-by-zero or infinite weights) and strictly prohibits computing class weights from validation or test splits (which causes distribution leakage).  
  — **Reversibility:** costly — Dictates loss function contract and optimization dynamics.
- **D-05 (Infrastructure Implementation Without Full Training Execution):** The complete GPU training pipeline, data loaders, validation loops, AMP scalers, and metric logging will be implemented, verified, and smoke-tested with synthetic/sub-split tensors, but full six-class training is not launched in Phase 7 until training label sufficiency is resolved.  
  — **Reversibility:** costly — Bounds Phase 7 deliverables to verified training infrastructure.

### 3. VRAM Safety, Batch Sizing & Hardware Guardrails (TRAIN-01)
- **D-06 (Measured CUDA Warmup Protocol [Option 3C]):** Sizing does not assume batch size 16 fits based on forward pass measurements alone (which neglect backward activations and AdamW optimizer states). Instead, the pipeline executes a measured CUDA warmup step executing a complete forward pass, backward pass, and optimizer update across candidate batch sizes (16, 8, 4) to empirically verify peak VRAM fits within 3.5 GB on the 4.0 GB RTX 3050 Laptop GPU.  
  — **Reversibility:** costly — Determines runtime batch configuration and memory stability.
- **D-07 (Prohibition of Routine Cache Emptying):** Routine calls to `torch.cuda.empty_cache()` every 100 steps are explicitly prohibited. Memory stability is achieved through proper batch sizing, gradient accumulation, and PyTorch's native caching allocator, avoiding CUDA synchronization stalls and memory fragmentation.  
  — **Reversibility:** reversible — Performance optimization avoiding synchronization overhead.
- **D-08 (Staged Freezing Memory Safety):** Backbone defaults to `frozen_stages=2` (stages 0 & 1 frozen), fine-tuning stages 2 & 3, LayerNorm, and head (~94.6% trainable params), with optional gradient checkpointing toggle for extra headroom.  
  — **Reversibility:** costly — Fits training activations comfortably within 4.0 GB VRAM.

### 4. Experiment Tracking, Telemetry & Reproducibility (TRAIN-01, TRAIN-03)
- **D-09 (Fully Local Structured Telemetry [Option 4A]):** Structured local run outputs are organized under `alpine_explorer/runs/train_YYYYMMDD_HHMMSS/` containing:
  - `train_config_resolved.yaml`: Exact configuration snapshot with all hyperparameters and git commit hash.
  - `metrics.jsonl`: Streaming machine-readable per-epoch training and validation loss, accuracy, and macro-F1.
  - `training_history.csv`: Human-readable metrics spreadsheet for direct inspection.
  - `training_curve.png`: Automated loss and macro-F1 convergence plots.
  - Optional TensorBoard event logging enabled strictly via `--tensorboard` flag with zero mandatory external SaaS dependencies.  
  — **Reversibility:** reversible — Standardized, self-contained experiment records.
- **D-10 (Deterministic Seeding):** Strict deterministic seed locking (`seed: 42`) across PyTorch (`torch.manual_seed`), CUDA, NumPy, and Python `random` for exact reproducibility.  
  — **Reversibility:** reversible — Scientific reproducibility standard.

### 5. Multi-Modal Feature Routing & Training Baseline
- **D-11 (RGB-Only Controlled Baseline [Option 5B]):** Initial controlled training pipeline operates strictly on RGB bands (`B6/B4/B2` for SuperDove, `B3/B2/B1` for Dove Classic) with `dem=None` and `month=None` by default. Multi-band (4-band, 8-band) and DEM mid-fusion features remain accessible via configuration toggles for comparative experiments in future iterations.  
  — **Reversibility:** costly — Establishes pure spectral baseline before introducing auxiliary priors.
- **D-12 (Morphological Ridge Override Disabled by Default):** Keep `MorphologicalRidgeOverride` disabled by default during initial training passes until independently calibrated and validated in Phase 8.  
  — **Reversibility:** reversible — Prevents unvalidated post-head heuristic shifts during training.

### 6. Scientific Partition & Asset Preservation
- **D-13 (Strict Evaluation Set Preservation):** All 156 locked-test samples (`LOCKED_TEST`) and 157 validation samples (`SUPERVISED_VAL` = 55 historical + 102 Manali March) remain permanently locked under evaluation reservations; zero training occurs on validation or test sets.  
  — **Reversibility:** one-way — Enforces strict scientific isolation and zero data leakage.

### the agent's Discretion
- Downstream planner and researcher have discretion over:
  - Exact class structure and inheritance for `Trainer` and `LabelSufficiencyGate`.
  - Specific PyTorch warmup iteration counts and VRAM measurement polling functions (`torch.cuda.max_memory_allocated`).
  - Unit test fixture designs for synthetic forward/backward smoke tests.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Architecture & Ground Truth Specifications (Phases 1–6)
- `alpine_explorer/core/models/swin_multispectral.py` — Unified `MultispectralSwinTerrainClassifier` with strict raw logits contract, staged freezing, and inference APIs.
- `alpine_explorer/core/models/spectral_adapters.py` — Multispectral $1\times 1$ Conv adapter with step 0 identity.
- `alpine_explorer/core/models/ridge_detector.py` — Replicate-padded Sobel edge detector and morphological ridge override.
- `alpine_explorer/core/terrain_classifier.py` — Backward-compatible facade and `SwinTerrainHead`.
- `alpine_explorer/core/ground_truth_manager.py` — `CanonicalClass` 6-class landcover taxonomy and metadata models.
- `alpine_explorer/data/splits/dataset_splits_v2.json` — Verified two-tiered dataset splits (197 supervised train, 157 supervised val, 156 locked test).

### Loss Functions & Training Baselines
- `alpine_explorer/core/loss.py` — `DynamicFocalLoss` expecting unnormalized raw class logits.
- `alpine_explorer/scratch/phase6_4/train_exp_b.py` — Phase 6.4 Exp B baseline training script (AMP, AdamW, selection score).
- `alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt` — Historical baseline checkpoint (113,121,306 bytes, permanently frozen).
- `alpine_explorer/scratch/phase7/human_review_v2_frozen.csv` — Frozen human review benchmark (SHA256: `f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf`).

### Project Standards & Hardware Boundaries
- `.planning/PROJECT.md` — Core value, hardware boundaries (4.0 GB VRAM RTX 3050 Laptop GPU), and brownfield preservation rules.
- `.planning/REQUIREMENTS.md` — Requirements `TRAIN-01`, `TRAIN-02`, and `TRAIN-03`.
- `.planning/ROADMAP.md` — Phase 7 scope, deliverables, and success criteria.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `DynamicFocalLoss` in `core/loss.py`: Context-aware focal loss ($\gamma=2.0$) with Sobel edge boost, temporal-elevation bias, and hard negative mining.
- `GeospatialPatchDataset` & `geospatial_collate_fn` in `core/geospatial_loader.py`: Proven windowed patch reader supporting multi-scene extraction.
- `train_exp_b.py` in `scratch/phase6_4/`: Working implementation of PyTorch AMP (`GradScaler`), gradient accumulation, gradient clipping (`clip_grad_norm_`), and selection score calculation.

### Established Patterns
- Unnormalized raw logits: All model forward passes strictly return raw logits for focal loss.
- PyTorch AMP FP16: `torch.amp.autocast('cuda')` wrapped around forward and loss calculations.
- Metric calculation: `sklearn.metrics.f1_score(..., average='macro', zero_division=0)`.

### Integration Points
- Input: Ingests `dataset_splits_v2.json` and patches from `GeospatialPatchDataset`.
- Output: Produces versioned checkpoints (`best_macro_f1.pt`, `best_snow_f1.pt`, `latest_checkpoint.pt`) consumed by Phase 8 independent evaluation.

</code_context>

<specifics>
## Specific Ideas

- The `LabelSufficiencyGate` should report an explicit tabular breakdown of available training samples per class compared to a configurable threshold (e.g. minimum 10 samples per class).
- The measured CUDA warmup function should run 3 synthetic forward/backward/step cycles at batch sizes 16, 8, and 4, logging exact peak allocated VRAM.

</specifics>

<deferred>
## Deferred Ideas

- Full 6-class model training: Deferred until training label sufficiency is established across forest, water, urban, and cloud.
- Advanced SSL (Self-Supervised Learning) pre-training on 1,104 `ssl_train_pool` patches: Deferred to future research extension.
- Morphological ridge override calibration: Deferred to Phase 8 independent evaluation.

</deferred>
