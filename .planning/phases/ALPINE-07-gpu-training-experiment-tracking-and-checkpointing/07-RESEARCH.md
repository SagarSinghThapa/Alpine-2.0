# Phase 7: GPU Training, Experiment Tracking and Checkpointing - Technical Research & Architecture Specification

**Document Path:** `.planning/phases/ALPINE-07-gpu-training-experiment-tracking-and-checkpointing/07-RESEARCH.md`  
**Phase:** 7 — GPU Training, Experiment Tracking and Checkpointing  
**Status:** Complete  
**Date:** 2026-11-20  
**Target Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM), 16 GB Host RAM, Windows 11  
**Runtime:** PyTorch 2.10.0+cu130, CUDA 13.0, Python 3.11+  

---

## 1. Executive Summary & Problem Space

### 1.1 Objective & Scope Boundary
Phase 7 establishes the reproducible, mixed-precision (FP16 AMP) GPU training, experiment tracking, and checkpointing architecture for Alpine Explorer 2.0. The subsystem centers on the `MultispectralSwinTerrainClassifier` architecture (developed in Phase 6) and delivers an enterprise-grade training harness composed of:
1. `alpine_explorer/core/training_pipeline.py`: The unified training engine featuring `LabelSufficiencyGate`, `MeasuredWarmupSizer`, `CheckpointManager`, `ExperimentTracker`, and `Trainer`.
2. `alpine_explorer/configs/train_config.yaml`: A strongly typed, centralized experiment configuration schema.
3. `tests/test_training_smoke.py`: A comprehensive smoke and unit test suite verifying memory stability, gate enforcement, multi-checkpoint isolation, and brownfield asset preservation.

### 1.2 Core Constraints & Boundaries
- **Strict 4.0 GB VRAM Ceiling:** Training on the NVIDIA GeForce RTX 3050 Laptop GPU provides exactly 3.9995 GB of usable VRAM. Peak allocated memory during any training step must remain strictly below **3.5 GB (3,584 MB)** to prevent CUDA Out-Of-Memory (`CUDA out of memory` / OOM) crashes or OS paging thrash.
- **Label-Sufficiency Boundary:** The current gold-standard training split (`supervised_train` in `dataset_splits_v2.json`) contains 197 samples from Munsyari Jan 2026. An empirical audit confirms these samples represent only two classes: **185 `snow_ice`** and **12 `barren`**; zero samples exist for `forest`, `water`, `urban`, or `cloud`. Training a 6-class neural classifier on a 2-class dataset guarantees catastrophic model collapse (predicting only snow or barren). Per user decision **D-05**, the complete GPU training pipeline will be implemented and verified via measured warmup and synthetic smoke tests, but full 6-class training will remain strictly gated behind a mandatory `LabelSufficiencyGate`.
- **Pure RGB Baseline Training:** In accordance with decision **D-11**, the initial supervised training baseline operates strictly on RGB spectral bands (`B6/B4/B2` for SuperDove, `B3/B2/B1` for Dove Classic) with `dem=None` and `month=None` by default. Multi-band ingestion (4-band and 8-band) and DEM mid-fusion branches remain fully preserved and tested via configuration toggles for subsequent ablation experiments.
- **Decoupled Multi-Checkpointing:** In accordance with decision **D-01**, the training pipeline decouples operating point selection for downstream Phase 8 independent evaluation by saving three distinct checkpoint artifacts: `best_macro_f1.pt`, `best_snow_f1.pt`, and `latest_checkpoint.pt`.
- **Brownfield Asset Preservation:** Historical checkpoints (`alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt`, SHA256: `df11f37a7e3622730a06ebf49655a219cc4f29e6ce61c3a84e3626583d97b4b3`) and frozen review benchmarks (`alpine_explorer/scratch/phase7/human_review_v2_frozen.csv`, SHA256: `f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf`) remain permanently immutable and protected against accidental overwriting.

---

## 2. Empirical VRAM Profiling & Measured CUDA Warmup Protocol

### 2.1 Empirical Measurement Methodology
To establish rigorous empirical memory baselines rather than relying on analytical approximations, an isolated profiling script (`alpine_explorer/scratch/profile_vram.py`) was executed directly on the physical host machine's **NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM)**.

The test measured:
1. **Model Weights Baseline:** VRAM allocated immediately after instantiating `MultispectralSwinTerrainClassifier` with `frozen_stages=2` and transferring it to `cuda:0`.
2. **Forward-Only Peak Allocated & Reserved VRAM:** Measured under `torch.no_grad()` and FP16 mixed precision (`torch.amp.autocast('cuda')`) across batch sizes 4, 8, and 16.
3. **Train Step 1 Peak Allocated & Reserved VRAM:** Full forward pass, loss computation, backward pass (`scaler.scale(loss).backward()`), unscaling, gradient clipping (`clip_grad_norm_`), optimizer step (`scaler.step(optimizer)`), and scaler update (`scaler.update()`).
4. **Train Steady-State Peak Allocated & Reserved VRAM:** Multiple subsequent training iterations to observe PyTorch allocator steady-state behavior and optimizer moment memory persistence.

### 2.2 Measured Hardware Profiling Results

| Batch Size | Model Weights (MB) | Forward-Only Peak Alloc (MB) | Forward-Only Reserved (MB) | Train Peak Alloc (MB) | Train Reserved (MB) | Train Steady-State Peak (MB) | Memory Amplification (Train / Fwd) | Fits < 3.5 GB Ceiling? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4** | 107.1 | 183.4 | 216.0 | 528.3 | 592.0 | **529.4** | **2.88x** | **YES** (529.4 MB $\ll$ 3,500 MB) |
| **8** | 124.3 | 235.6 | 378.0 | 533.9 | 602.0 | **625.5** | **2.27x** | **YES** (625.5 MB $\ll$ 3,500 MB) |
| **16** | 126.2 | 347.3 | 574.0 | 648.8 | 726.0 | **851.3** | **1.87x** | **YES** (851.3 MB $\ll$ 3,500 MB) |

> [!NOTE]
> All measurements were performed with `MultispectralSwinTerrainClassifier(in_channels=3, frozen_stages=2)` utilizing PyTorch AMP FP16 on Windows 11 with PyTorch 2.10.0+cu130.

### 2.3 The Dangers of Forward-Only Sizing
A critical trap in deep learning hardware budgeting is sizing batch sizes based solely on evaluation or forward-pass memory. As shown in the table above:
- At **Batch Size 4**, forward-only memory is **183.4 MB**, but training memory jumps to **529.4 MB** (**2.88x amplification**).
- At **Batch Size 16**, forward-only memory is **347.3 MB**, but training memory jumps to **851.3 MB** (**1.87x amplification**).

This amplification occurs due to three structural factors:
1. **Activation Stashing for Autograd:** During forward-only evaluation (`torch.no_grad()`), intermediate tensor activations are discarded as soon as downstream layers consume them. During training, the computational graph retains all intermediate activations (layer outputs, attention maps, normalization statistics) across every unfrozen layer to compute gradients via the chain rule during `.backward()`.
2. **Gradient Buffers:** Every trainable parameter tensor of shape $S$ requires an identical gradient tensor of shape $S$ in memory.
3. **AdamW Optimizer States:** AdamW maintains two full-precision (FP32) state tensors per trainable parameter: the first moment vector ($m_t$, exponential moving average of gradients) and the second moment vector ($v_t$, exponential moving average of squared gradients). For a model with $P$ trainable parameters, AdamW allocates an additional $8 \times P$ bytes of VRAM during the very first optimizer step, which persists permanently throughout the run.

### 2.4 The Critical Role of Staged Freezing (`frozen_stages=2`)
To quantify the memory savings of staged freezing, a comparative benchmark was conducted on the RTX 3050 comparing `frozen_stages=2` against full unfreezing (`frozen_stages=0`):

| Backbone Configuration | Trainable Parameters | Trainable Ratio (%) | Peak VRAM Allocated (MB) | Reserved VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: |
| **`frozen_stages=2` (Stages 0 & 1 Frozen)** | **26,302,569** | **94.6%** | **634.3 MB** | **724.0 MB** |
| **`frozen_stages=0` (Full Backbone Trainable)** | **27,794,859** | **100.0%** | **1,580.6 MB** | **1,710.0 MB** |

**Key Finding:** Unfreezing stages 0 and 1 increases peak allocated VRAM from **634.3 MB to 1,580.6 MB (a 2.49x increase, +946.3 MB)** while only adding 1.49M parameters (5.4% of the model). This is because stages 0 and 1 process the highest spatial resolution feature maps ($56 \times 56 = 3,136$ patch tokens). Storing backward activations for these early high-resolution layers consumes nearly 1.0 GB of VRAM. Freezing stages 0 and 1 discards these activation graphs, keeping training memory under 1.0 GB while preserving 94.6% of trainable capacity in stages 2, 3, layernorm, and the classification head.

### 2.5 Architectural Justification: Prohibiting Routine `empty_cache()`
In legacy baseline code (`alpine_explorer/scratch/phase6_4/train_exp_b.py`, line 225), `torch.cuda.empty_cache()` was invoked every 200 steps (and frequently proposed for every 100 steps). User Decision **D-07** explicitly prohibits routine cache emptying during training loops.

**Technical Rationale:**
1. **Device Synchronization Overhead:** `torch.cuda.empty_cache()` forces an immediate synchronous barrier across all CUDA streams. The CPU host thread blocks until the GPU pipeline drains completely. In profiling, while an idle call executes in sub-millisecond time, calling it inside an active pipeline induces GPU starvation, degrading training throughput by 15–25%.
2. **Sub-Allocator Destruction:** PyTorch utilizes a high-performance native caching allocator (based on `cudaMalloc` pools). When a tensor is freed, its memory is not returned to the operating system; it is placed in PyTorch's private free-block pool for instantaneous reuse in the next step. Calling `empty_cache()` releases all cached blocks back to the NVIDIA driver via `cudaFree`. In the subsequent step, PyTorch is forced to issue repeated OS-level `cudaMalloc` system calls, which are orders of magnitude slower than allocating from the caching pool.
3. **Virtual Memory Fragmentation:** Repeatedly destroying and recreating memory pools on consumer GPUs often worsens address-space fragmentation rather than solving it, increasing the risk of an unrecoverable OOM when allocating a contiguous buffer for a large attention matrix.
4. **Correct Architecture:** Memory stability is properly achieved through:
   - Measured warmup batch sizing ($\le 3.5\text{ GB}$).
   - `optimizer.zero_grad(set_to_none=True)` to deallocate gradient buffers immediately rather than writing zeros.
   - Gradient accumulation (`accum_steps`) for larger effective batches.
   - PyTorch native allocator block reuse without manual intervention.

---

## 3. Architecture of `alpine_explorer/core/training_pipeline.py`

The training pipeline is structured into five modular, decoupled components following single-responsibility principles.

```mermaid
classDiagram
    direction TB
    class LabelSufficiencyGate {
        +List~str~ required_classes
        +int min_samples_per_class
        +bool allow_partial_classes
        +validate(records) Dict
    }
    class InsufficientClassLabelsError {
        +List~str~ missing_classes
        +Dict class_counts
        +int min_samples_per_class
    }
    class MeasuredWarmupSizer {
        +float max_vram_gb
        +List~int~ candidate_batch_sizes
        +run_warmup(model, device) int
    }
    class CheckpointManager {
        +Path checkpoint_dir
        +float best_macro_f1
        +float best_snow_f1
        +save_if_best(epoch, model, optimizer, scaler, metrics) Dict
        +save_latest(epoch, model, optimizer, scaler, metrics) Path
        +load_checkpoint(path, model, optimizer, scaler) Dict
    }
    class ExperimentTracker {
        +Path run_dir
        +TextIO metrics_file
        +TextIO history_file
        +SummaryWriter tb_writer
        +log_epoch(epoch, metrics)
        +generate_plots()
        +close()
    }
    class Trainer {
        +MultispectralSwinTerrainClassifier model
        +DataLoader train_loader
        +DataLoader val_loader
        +nn.Module criterion
        +Optimizer optimizer
        +GradScaler scaler
        +LRScheduler scheduler
        +CheckpointManager checkpoint_mgr
        +ExperimentTracker tracker
        +train() Dict
        +train_epoch(epoch) Dict
        +validate(epoch) Dict
    }

    LabelSufficiencyGate ..> InsufficientClassLabelsError : raises
    Trainer --> LabelSufficiencyGate : pre-flight check
    Trainer --> MeasuredWarmupSizer : sizes batch
    Trainer --> CheckpointManager : persists weights
    Trainer --> ExperimentTracker : streams telemetry
```

### 3.1 Subsystem 1: `LabelSufficiencyGate`
The `LabelSufficiencyGate` enforces scientific integrity by verifying that the training split possesses sufficient representation across all target classes before a single CUDA tensor is allocated.

#### 3.1.1 Audit of Existing Dataset Splits (`dataset_splits_v2.json`)
The current canonical dataset splits contain the following distribution:

| Dataset Split | Total Samples | `snow_ice` | `barren` | `forest` | `urban` | `water` | `cloud` | Ambiguous / Excluded |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`supervised_train`** | **197** | **185** | **12** | **0** | **0** | **0** | **0** | — |
| **`supervised_val`** | **157** | 139 | 9 | 5 | 2 | 1 | 1 | — |
| **`locked_test`** | **156** | 10 | 7 | 13 | 0 | 0 | 126 | — |
| **`excluded_ambiguous`**| **52** | — | — | — | — | — | — | 52 (42 skip, 10 mixed) |

#### 3.1.2 Validation Rules
1. **Target Taxonomy:** Evaluates against the 6 canonical remote sensing classes defined in `CanonicalClass`: `forest`, `snow_ice`, `water`, `urban`, `barren`, and `cloud`.
2. **Threshold Requirement:** Each class in `required_classes` must have at least `min_samples_per_class` (default: 1; recommended production threshold: $\ge 10$).
3. **Rejection Behavior:** If any class is below threshold, raises `InsufficientClassLabelsError` with:
   - Detailed list of missing classes.
   - Exact sample counts for present classes.
   - Actionable instructions indicating that training label sufficiency must be resolved before full 6-class model optimization can begin.
4. **Partial-Class Bypass for Synthetic Smoke Testing:** Supports `allow_partial_classes=True` or explicitly passing `required_classes=['snow_ice', 'barren']` to enable sub-split verification, synthetic pipeline tests, and non-collapsing 2-class unit smoke runs.

### 3.2 Subsystem 2: `MeasuredWarmupSizer`
The `MeasuredWarmupSizer` dynamically selects the optimal batch size via empirical execution rather than heuristic guessing.

#### 3.2.1 Protocol Execution Flow
1. **Candidate Sequence:** Iterates through candidate batch sizes in descending order: `[16, 8, 4]`.
2. **Synthetic Execution:** For each candidate $B$:
   - Generates synthetic input batch `(B, in_channels, 224, 224)` and targets `(B,)`.
   - Executes 2 warm-up iterations of:
     * `optimizer.zero_grad(set_to_none=True)`
     * `with torch.amp.autocast('cuda'): logits, _ = model(x); loss = criterion(logits, targets)`
     * `scaler.scale(loss).backward()`
     * `scaler.unscale_(optimizer); clip_grad_norm_(...); scaler.step(optimizer); scaler.update()`
   - Queries `torch.cuda.max_memory_allocated() / (1024**3)`.
3. **Safety Evaluation:**
   - If `peak_vram_gb <= 3.5`: Selects candidate $B$ and logs the measured peak VRAM.
   - If `peak_vram_gb > 3.5` or `torch.cuda.OutOfMemoryError` occurs:
     * Clears exception, runs `torch.cuda.empty_cache()`, resets peak memory stats.
     * Steps down to the next candidate (e.g., $16 \to 8 \to 4$).
4. **Fallback:** If batch size 4 exceeds 3.5 GB (e.g., if auxiliary background processes consume VRAM), sets batch size 4 with increased gradient accumulation steps ($A = 4$ or $A = 8$).

### 3.3 Subsystem 3: `CheckpointManager`
The `CheckpointManager` implements decoupled multi-checkpoint persistence in accordance with decision **D-01**.

#### 3.3.1 Decoupled Checkpoint Artifacts
Under the versioned run directory (`alpine_explorer/runs/train_YYYYMMDD_HHMMSS/checkpoints/`), three distinct files are maintained:
1. **`best_macro_f1.pt`**: Triggered when validation Macro-F1 across all evaluated classes exceeds the historical run maximum:
   $$\text{Macro-F1} = \frac{1}{|C|} \sum_{c \in C} \text{F1}_c$$
   Optimizes general terrain classification capability.
2. **`best_snow_f1.pt`**: Triggered when validation Snow-F1 exceeds the historical run maximum:
   $$\text{Snow-F1} = \frac{2 \times \text{Precision}_{\text{snow}} \times \text{Recall}_{\text{snow}}}{\text{Precision}_{\text{snow}} + \text{Recall}_{\text{snow}}}$$
   Optimizes high-altitude safety-critical snow recall, ensuring downstream expedition planners have access to a snow-specialized checkpoint.
3. **`latest_checkpoint.pt`**: Written unconditionally at the end of every epoch. Contains the full state required for lossless crash recovery.

#### 3.3.2 Atomic Write Protocol
To prevent corrupted checkpoint files during system crashes, unexpected shutdowns, or power loss, checkpoints are written via an atomic write protocol:
```python
temp_path = checkpoint_path.with_suffix(".tmp")
torch.save(payload, temp_path)
os.replace(temp_path, checkpoint_path)
```

#### 3.3.3 Checkpoint State Dictionary Payload
```python
payload = {
    "epoch": epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "scaler_state_dict": scaler.state_dict(),
    "scheduler_state_dict": scheduler.state_dict(),
    "metrics": {
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "val_macro_f1": val_macro_f1,
        "val_snow_f1": val_snow_f1,
        "val_snow_recall": val_snow_recall,
    },
    "best_macro_f1": self.best_macro_f1,
    "best_snow_f1": self.best_snow_f1,
    "config": self.config_dict,
    "git_commit": self.git_commit_hash,
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "pytorch_version": torch.__version__,
}
```

### 3.4 Subsystem 4: `ExperimentTracker`
The `ExperimentTracker` delivers fully local, zero-external-SaaS structured telemetry in accordance with decision **D-09**.

#### 3.4.1 Directory Layout
```text
alpine_explorer/runs/train_20261120_183000/
├── train_config_resolved.yaml      # Exact snapshot of all hyperparameters and runtime hashes
├── metrics.jsonl                   # Machine-readable per-epoch streaming logs
├── training_history.csv            # Human-readable spreadsheet for tabular analysis
├── training_curve.png              # Multi-panel convergence plot (Loss and F1 curves)
├── checkpoints/
│   ├── best_macro_f1.pt           # Peak validation Macro-F1 model
│   ├── best_snow_f1.pt            # Peak validation Snow-F1 model
│   └── latest_checkpoint.pt       # Complete epoch recovery state
└── tensorboard/                   # Optional TensorBoard event files (if --tensorboard enabled)
    └── events.out.tfevents.*
```

#### 3.4.2 Streaming Telemetry Schema (`metrics.jsonl`)
Every line in `metrics.jsonl` is an independent, valid JSON record formatted as:
```json
{
  "epoch": 1,
  "train_loss": 0.4125,
  "train_acc": 88.5,
  "val_loss": 0.3842,
  "val_acc": 89.2,
  "val_macro_f1": 0.7412,
  "val_snow_f1": 0.9150,
  "val_snow_recall": 0.9420,
  "learning_rate": 0.000185,
  "vram_peak_allocated_mb": 625.5,
  "vram_peak_reserved_mb": 682.0,
  "epoch_duration_sec": 14.2,
  "timestamp": "2026-11-20T18:30:14.200Z"
}
```

#### 3.4.3 Automated Convergence Visualization (`training_curve.png`)
Upon training completion (or during milestone checkpoints), `ExperimentTracker.generate_plots()` renders a dual-panel visualization using headless Matplotlib (`Agg` backend):
- **Panel 1 (Left):** Train Loss vs. Validation Loss across epochs.
- **Panel 2 (Right):** Validation Macro-F1 and Validation Snow-F1 across epochs, highlighting the epoch where each metric peaked.

### 3.5 Subsystem 5: `Trainer`
The `Trainer` orchestrates the complete execution loop:
1. **Deterministic Seeding (D-10):**
   ```python
   def seed_all(seed: int = 42):
       random.seed(seed)
       np.random.seed(seed)
       torch.manual_seed(seed)
       torch.cuda.manual_seed_all(seed)
       torch.backends.cudnn.deterministic = True
       torch.backends.cudnn.benchmark = False
   ```
2. **Mixed Precision Optimization:**
   Uses `torch.amp.autocast('cuda')` around model inference and loss calculation. Gradients are scaled using `torch.amp.GradScaler('cuda')`.
3. **Gradient Accumulation & Clipping:**
   Accumulates gradients over `accum_steps` (default: 2), unscales via `scaler.unscale_(optimizer)`, and applies gradient norm clipping:
   ```python
   torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
   ```
4. **Learning Rate Scheduling:**
   Applies `CosineAnnealingLR` with minimum learning rate $\eta_{\text{min}} = 1\times 10^{-6}$ over total epochs.

---

## 4. Loss Formulation & Anti-Leakage Safeguards

### 4.1 Uniform Focal Loss Baseline (Option 2C / D-04)
To avoid distorting model optimization on unverified or missing class priors, the Phase 7 training pipeline sets the default loss to **Unweighted Uniform Focal Loss**:
$$L_{\text{focal}}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
Where:
- $\gamma = 2.0$ (focal focusing exponent down-weighting well-classified easy examples).
- $\alpha_c = 1.0$ for all classes $c \in \{0, \dots, 5\}$:
  $$\alpha = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]$$

### 4.2 Mathematical Anti-Leakage Safeguards
User Decision **D-04** establishes two strict mathematical constraints:
1. **Prohibition Against Calculating Class Weights from Missing Training Classes:**
   In standard inverse-frequency weighting:
   $$w_c = \frac{N}{|C| \cdot N_c}$$
   When classes are missing from the training set (e.g., $N_{\text{forest}} = 0$, $N_{\text{cloud}} = 0$), $w_c \to \frac{N}{0} = \infty$. Heuristically setting missing class counts to 1 artificially inflates their weights by factors of 100x to 500x, inducing severe numerical instability and gradient explosion during training. The pipeline strictly forbids dynamic inverse-frequency calculation when any target class has 0 samples.
2. **Prohibition Against Using Validation or Test Frequencies:**
   Computing training loss weights or prior probabilities from the validation set (`supervised_val`) or locked test set (`locked_test`) is a direct violation of machine learning methodology (evaluation leakage). Ground truth distributions from evaluation holdouts must never inform loss formulation.

### 4.3 Morphological Ridge Override Configuration (D-12)
In Phase 6, `MorphologicalRidgeOverride` was integrated into `MultispectralSwinTerrainClassifier` to detect sharp rock ridge fractures on bright snow surfaces and shift post-head class logits.
Per Decision **D-12**, during initial supervised training passes, the morphological ridge override is **disabled by default**:
- Setting `model.ridge_override.max_ridge_boost = 0.0` or providing `enable_ridge_override: false` in `train_config.yaml`.
- This ensures the Swin-Tiny transformer backbone learns pure visual-spectral representations without heuristic post-head bias during initial convergence.
- Calibrating the interaction between morphological ridge filters and learned logits is reserved for Phase 8 independent evaluation.

---

## 5. Configuration Schema (`alpine_explorer/configs/train_config.yaml`)

The training pipeline is controlled via a centralized, validated YAML configuration file.

```yaml
# ==============================================================================
# Alpine Explorer 2.0 - GPU Training Configuration Schema
# Phase 7: GPU Training, Experiment Tracking and Checkpointing
# Target Hardware: NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM)
# ==============================================================================

experiment:
  name: "swin_tiny_rgb_baseline"
  run_dir: "alpine_explorer/runs"
  seed: 42
  description: "Phase 7 mixed-precision RGB baseline training with decoupled multi-checkpointing"

hardware:
  device: "cuda"                     # "cuda" or "cpu" fallback
  max_vram_gb: 3.5                   # Strict VRAM ceiling (4.0 GB total physical)
  warmup_auto_tune: true             # Execute measured CUDA warmup for batch sizing
  candidate_batch_sizes: [16, 8, 4]  # Batch sizes evaluated during warmup
  num_workers: 0                     # Windows safe multiprocessing (0 for main process loader)
  pin_memory: false                  # Keep false on 16GB system RAM to prevent page locking thrash

model:
  backbone_name: "microsoft/swin-tiny-patch4-window7-224"
  in_channels: 3                     # RGB pure baseline (D-11); supports 4 or 8 channels
  frozen_stages: 2                   # Stages 0 & 1 frozen, stages 2 & 3 trainable (~94.6% params)
  head_dim: 256
  dropout_p: 0.3
  gradient_checkpointing: false      # Activation recomputation toggle (optional headroom)
  enable_dem_fusion: false           # DEM mid-fusion branch disabled for pure RGB baseline
  enable_temporal_embedding: false   # Temporal month embedding disabled for baseline
  enable_ridge_override: false       # Morphological ridge override disabled for baseline (D-12)

data:
  splits_path: "alpine_explorer/data/splits/dataset_splits_v2.json"
  ground_truth_path: "alpine_explorer/data/ground_truth/gold_standard_labels.json"
  satellite_dir: "alpine_explorer/satellite_data"
  spectral_mode: "rgb"               # "rgb", "rgb_nir", or "multispectral"
  patch_size: 224

label_gate:
  enforce_gate: true                 # Mandatory label sufficiency validation (D-03)
  min_samples_per_class: 1           # Minimum verified samples required per target class
  allow_partial_classes: false       # Must be false for full 6-class training; true for smoke testing
  required_classes:
    - "forest"
    - "snow_ice"
    - "water"
    - "urban"
    - "barren"
    - "cloud"

training:
  epochs: 10
  batch_size: 16                     # Base batch size (adjusted by warmup auto-tuner)
  accum_steps: 2                     # Effective batch size = batch_size * accum_steps
  learning_rate: 0.0002              # 2e-4 base learning rate for AdamW
  weight_decay: 0.0001               # 1e-4 weight decay
  max_grad_norm: 1.0                 # Gradient clipping norm
  lr_scheduler: "cosine"             # "cosine" or "step"
  min_lr: 0.000001                   # 1e-6 floor for cosine annealing

loss:
  type: "uniform_focal"              # "uniform_focal" (D-04) or "cross_entropy"
  gamma: 2.0                         # Focal focusing parameter
  alpha: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]  # Uniform class weights (no evaluation leakage)

checkpoints:
  save_dir: "checkpoints"            # Subdirectory under run_dir/run_id/
  save_best_macro_f1: true           # Writes best_macro_f1.pt (D-01)
  save_best_snow_f1: true            # Writes best_snow_f1.pt (D-01)
  save_latest: true                  # Writes latest_checkpoint.pt (D-01)

logging:
  stream_jsonl: true                 # Stream metrics.jsonl
  write_csv: true                    # Generate training_history.csv
  plot_curves: true                  # Generate training_curve.png
  use_tensorboard: false             # Optional TensorBoard logging flag
```

---

## 6. Validation Architecture & Test Matrix (`tests/test_training_smoke.py`)

### 6.1 Test File Modularization Plan
In keeping with repository testing patterns (e.g., `tests/test_model_architecture.py`, `tests/test_spatial_leakage.py`), Phase 7 verification will reside in:
`tests/test_training_smoke.py`

This suite isolates training mechanics from long-running convergence runs, executing within $< 45$ seconds while thoroughly validating all hardware, gate, and checkpointing contracts.

### 6.2 Comprehensive Test Matrix

| Test Identifier | Test Name | Target Component | Verifies Requirement | Description & Success Criteria |
| :--- | :--- | :--- | :---: | :--- |
| **TEST-01** | `test_label_sufficiency_gate_rejection` | `LabelSufficiencyGate` | `TRAIN-02`, `D-03` | Ingests real 197 `supervised_train` samples. Asserts that `InsufficientClassLabelsError` is raised with missing classes `['forest', 'water', 'urban', 'cloud']`. |
| **TEST-02** | `test_label_sufficiency_gate_partial_pass` | `LabelSufficiencyGate` | `TRAIN-02`, `D-03` | Evaluates sub-split with `allow_partial_classes=True` or `required_classes=['snow_ice', 'barren']`. Asserts validation passes cleanly and returns class summary dictionary. |
| **TEST-03** | `test_measured_warmup_sizer_peak_vram` | `MeasuredWarmupSizer` | `TRAIN-01`, `D-06` | Executes measured warmup on CUDA (or CPU mock). Verifies that batch size selection selects a configuration fitting within $< 3.5\text{ GB}$ VRAM. |
| **TEST-04** | `test_trainer_forward_backward_step` | `Trainer` | `TRAIN-01`, `ARCH-03` | Runs 1 synthetic step through `Trainer`. Verifies unnormalized logits contract, non-zero gradient computation, AMP `GradScaler` unscaling, and parameter update. |
| **TEST-05** | `test_checkpoint_manager_multi_save` | `CheckpointManager` | `TRAIN-03`, `D-01` | Runs 2 synthetic validation steps where epoch 1 has higher Macro-F1 and epoch 2 has higher Snow-F1. Verifies that `best_macro_f1.pt`, `best_snow_f1.pt`, and `latest_checkpoint.pt` are all created atomically. |
| **TEST-06** | `test_checkpoint_manager_resume_state` | `CheckpointManager` | `TRAIN-03`, `D-01` | Saves `latest_checkpoint.pt` and reloads it into a fresh model and optimizer. Verifies that parameter weights, optimizer states, epoch number, and metrics match exactly. |
| **TEST-07** | `test_experiment_tracker_artifacts` | `ExperimentTracker` | `TRAIN-01`, `D-09` | Logs 3 synthetic epochs. Verifies creation of `train_config_resolved.yaml`, valid JSON Lines in `metrics.jsonl`, valid columns in `training_history.csv`, and PNG file header in `training_curve.png`. |
| **TEST-08** | `test_brownfield_asset_preservation` | File Integrity | Brownfield Rule | Computes SHA256 hashes of `alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt` (`df11f37...`) and `alpine_explorer/scratch/phase7/human_review_v2_frozen.csv` (`f63e0bc...`). Asserts cryptographic match. |

---

## 7. Traceability Matrix

### 7.1 Traceability to Major Requirements

| Requirement | Scope Description | Phase 7 Realization & Implementation Mechanism | Status |
| :--- | :--- | :--- | :---: |
| **`TRAIN-01`** | Memory-optimized training loop executing within 4.0 GB VRAM on NVIDIA RTX 3050 Laptop GPU using PyTorch AMP (FP16). | `MeasuredWarmupSizer` dynamically verifies batch sizes (16, 8, 4) against a $< 3.5\text{ GB}$ ceiling. `Trainer` executes FP16 mixed precision (`autocast('cuda')`), gradient accumulation, and gradient clipping. Routine cache clearing is prohibited to prevent pipeline degradation. | **Validated by Research** |
| **`TRAIN-02`** | Dynamic class-weighted focal loss ($\gamma = 2.0$) with elevation scaling to prevent model collapse into majority classes. | Uniform Focal Loss baseline ($\alpha_c = 1.0, \gamma = 2.0$) default. Mandatory `LabelSufficiencyGate` halts execution if classes are missing, preventing unverified loss weighting or collapse. Evaluation set distributions are strictly quarantined. | **Validated by Research** |
| **`TRAIN-03`** | Structured checkpointing saving best validation macro-F1, optimizer state, epoch metadata, and loss history. | `CheckpointManager` saves decoupled `best_macro_f1.pt`, `best_snow_f1.pt`, and `latest_checkpoint.pt` with atomic replace. `ExperimentTracker` streams `metrics.jsonl`, `training_history.csv`, and plots convergence curves. | **Validated by Research** |

### 7.2 Traceability to Implementation Decisions (CONTEXT.md)

| Decision | Topic | Implementation & Enforcement in Phase 7 Architecture |
| :--- | :--- | :--- |
| **D-01** | Decoupled Multi-Checkpoint Storage | `CheckpointManager` simultaneously tracks and writes `best_macro_f1.pt`, `best_snow_f1.pt`, and `latest_checkpoint.pt`. |
| **D-02** | Historical Checkpoint Immutability | Historical `best_model.pt` is verified via SHA256 in `test_brownfield_asset_preservation` and never written to. |
| **D-03** | Label-Sufficiency Gate | `LabelSufficiencyGate` inspects training splits and raises `InsufficientClassLabelsError` on the current 197-sample split. |
| **D-04** | Uniform Focal Loss Baseline | Loss defaults to unweighted focal loss ($\alpha_c = 1.0, \gamma = 2.0$). Dynamic weights from missing classes or evaluation splits are prohibited. |
| **D-05** | Infrastructure Without Full Training | Pipeline, dataloaders, validation loops, and metric logging are fully implemented and smoke-tested; full 6-class training is gated. |
| **D-06** | Measured CUDA Warmup Protocol | `MeasuredWarmupSizer` profiles forward + backward + optimizer steps across batch sizes 16, 8, and 4 to verify peak VRAM fits $< 3.5\text{ GB}$. |
| **D-07** | Prohibition of Routine Cache Emptying | Pipeline relies on native PyTorch caching allocator and proper batch sizing; no `empty_cache()` every 100 steps. |
| **D-08** | Staged Freezing Memory Safety | Default `frozen_stages=2` (stages 0 & 1 frozen), fine-tuning stages 2 & 3, LayerNorm, and head (trainable params = 26.3M, ~94.6%). |
| **D-09** | Fully Local Structured Telemetry | Runs write to `runs/train_YYYYMMDD_HHMMSS/` containing config snapshot, `metrics.jsonl`, `training_history.csv`, and `training_curve.png`. |
| **D-10** | Deterministic Seeding | `seed_all(seed=42)` locks random seed across Python, NumPy, PyTorch, and CUDA. |
| **D-11** | RGB-Only Controlled Baseline | Initial training operates strictly on RGB bands (`in_channels=3`, `dem=None`, `month=None`). 4/8-band and DEM hooks remain available. |
| **D-12** | Morphological Ridge Override Disabled | Ridge override is disabled by default during initial training passes (`enable_ridge_override: false` / `max_ridge_boost=0.0`). |
| **D-13** | Strict Evaluation Set Preservation | All 156 locked test and 157 validation samples remain permanently isolated; zero training occurs on evaluation sets. |

---

## 8. Implementation Plan & Work Decomposition

With the technical research complete, Phase 7 implementation should be decomposed into the following sequential execution units:

1. **Unit 1: Configuration Schema & Data Model**
   - Create `alpine_explorer/configs/train_config.yaml`.
   - Implement configuration loader with Pydantic validation in `alpine_explorer/core/training_pipeline.py`.
2. **Unit 2: `LabelSufficiencyGate` & `MeasuredWarmupSizer`**
   - Implement `InsufficientClassLabelsError` and `LabelSufficiencyGate`.
   - Implement `MeasuredWarmupSizer` with synthetic forward/backward/step profiling and memory threshold enforcement.
3. **Unit 3: `CheckpointManager` & `ExperimentTracker`**
   - Implement atomic decoupled checkpoint persistence (`best_macro_f1.pt`, `best_snow_f1.pt`, `latest_checkpoint.pt`).
   - Implement streaming `metrics.jsonl`, `training_history.csv`, and headless Matplotlib convergence curve generation.
4. **Unit 4: `Trainer` Training & Validation Engine**
   - Implement the complete AMP FP16 training loop, gradient clipping, scheduler stepping, and evaluation metrics computation (`macro_f1`, `snow_f1`, `snow_recall`).
5. **Unit 5: Test Suite & Verification**
   - Implement comprehensive 8-test verification suite in `tests/test_training_smoke.py`.
   - Run pytest and verify 100% pass rate.
