# Phase 6: RGB, 4-Band and 8-Band Swin Transformer Model Architecture - Context

**Gathered:** 2026-11-20  
**Status:** Ready for planning  

<domain>
## Phase Boundary

Phase 6 implements a modular, multispectral Swin-Tiny Transformer neural architecture (`alpine_explorer/core/terrain_classifier.py` and modular components) that accepts 3-channel (RGB), 4-channel (multispectral Dove Classic / RGB+NDSI proxy), and 8-channel (PlanetScope SuperDove) satellite imagery patches (224×224). The architecture incorporates learnable $1\times 1$ spectral adapter projections with zero-initialized residuals, a morphological Sobel gradient edge detector for ridge line disambiguation, a DEM mid-fusion encoder with zero-tensor bypass, and dual-level temporal/seasonal priors. In accordance with requirement ARCH-03, `forward()` strictly outputs unnormalized raw class logits (no embedded softmax) compatible with Phase 7 focal loss training within the 4.0 GB VRAM hardware budget of an NVIDIA RTX 3050 Laptop GPU.

</domain>

<decisions>
## Implementation Decisions

### 1. Multispectral Input Adapter Architecture (ARCH-01)
- **D-01 (Dedicated 1x1 Conv Input Adapter):** The model uses a lightweight learnable $1\times 1$ Conv2d adapter mapping any input $C \in \{3, 4, 8\} \to 3$ before the standard Swin patch embedding layer (`Conv2d(3, 96, kernel_size=4, stride=4)`), keeping the pretrained ImageNet Swin backbone completely intact and shared across all sensor modalities.  
  — **Reversibility:** costly — Dictates tensor input interface and backbone patch embedding integration.
- **D-02 (Identity + Residual Zero-Initialization):** For the $1\times 1$ Conv adapter, the primary RGB channels (channels 0, 1, 2) are initialized as an exact identity matrix ($I_3$); auxiliary channels (channels 3..N) are initialized to 0.0 with zero bias. At epoch 0, the model behaves identically to pure RGB pretrained Swin, eliminating initial gradient shock.  
  — **Reversibility:** costly — Impacts training dynamics and convergence in Phase 7.
- **D-03 (Canonical Pre-Sorted Channel Contract):** The model strictly expects input tensors to have primary Red, Green, and Blue bands at channels `[0, 1, 2]`, and auxiliary spectral bands at channels `[3..N]` (as standardized by the Phase 2 `GeospatialPatchDataset` loader).  
  — **Reversibility:** costly — Defines contract between dataset loader and model input.
- **D-04 (Learnable Sigmoid Residual Gate):** Auxiliary spectral contributions are combined via a gated residual connection: $x_{\text{adapted}} = x_{\text{RGB}} + \sigma(\alpha) \cdot \text{Proj}_{1\times 1}(x_{\text{aux}})$, where $\alpha$ is a learnable scalar parameter initialized to $-3.0$ ($\sigma(-3.0) \approx 0.047$).  
  — **Reversibility:** costly — Governs dynamic spectral regulation in ARCH-02.

### 2. Elevation & Ridge Line Edge Detection Integration (ARCH-02)
- **D-05 (Morphological Ridge Override on Post-Head Logits):** A normalized Sobel edge gradient magnitude detector identifies sharp linear terrain fractures. Samples with high edge energy and bright reflectance receive an additive logit boost to `snow_ice` and a penalty to `cloud`, resolving ambiguous ridge snow from diffuse cloud edges.  
  — **Reversibility:** costly — Core mechanism for snow-cloud disambiguation on ridges.
- **D-06 (Zero-Tensor Fallback with Sigmoid Gate Bypass for DEM):** If `dem is None` during forward pass, `DEMPatchEncoder` is bypassed entirely ($0$ added tokens), and `dem_used = False` is recorded in diagnostics. If `dem` is provided, tokens are injected via learnable `dem_gate`.  
  — **Reversibility:** reversible — Ensures robustness during tests and offline inference.
- **D-07 (Bounded Configurable Hyperparameter for Elevation Prior):** The elevation prior weight in `ElevationAwareGate` is maintained as a deterministic, human-auditable configuration scalar (default 0.30 in `config.py`), preventing low-altitude and summer snow hallucinations without destabilizing gradients.  
  — **Reversibility:** reversible — Scientific safeguard against summer valley hallucinations.
- **D-08 (Dual-Level Seasonal Context):** Seasonal context is injected at two complementary levels: (1) learned 96-dim `TemporalEmbedding` token added to Swin patch tokens before self-attention, and (2) integer `month` lookup in `ElevationAwareGate` for post-head logit adjustment. If `month is None`, both degrade to neutral.  
  — **Reversibility:** costly — Influences both feature representations and post-head priors.

### 3. Swin Backbone Freezing Strategy & Memory Budgets
- **D-09 (Configurable Staged Freezing for 4GB VRAM Budget):** The Swin-Tiny backbone defaults to freezing stages 0 & 1 (ImageNet low-level edge/texture features) while leaving stages 2 & 3 (14×14 and 7×7 patch resolution) trainable for satellite morphology (cloud blobs vs ridge shadows), fitting comfortably $< 3.0\text{ GB}$ VRAM on RTX 3050. Parameterized via `frozen_stages: int = 2`.  
  — **Reversibility:** costly — Enforces VRAM safety and parameter budgeting.
- **D-10 (Built-in Gradient Checkpointing Toggle):** Model includes `gradient_checkpointing: bool = False` toggle. When enabled during Phase 7 training, activations in unfrozen Swin stages are recomputed during backward pass, saving ~40% activation memory and preventing OOM at batch sizes 16–32.  
  — **Reversibility:** reversible — Performance toggle for memory optimization.
- **D-11 (Pretrained Weights Loading with Deterministic Mock Fallback):** The model loads `microsoft/swin-tiny-patch4-window7-224` from local HuggingFace cache or Hub; if offline and no cache exists, it logs a warning and falls back to deterministic random weight initialization with identical tensor shapes, ensuring offline test suites and CI never fail.  
  — **Reversibility:** reversible — Developer and CI test robustness.
- **D-12 (Configurable 2-Layer MLP Head with Dropout 0.3):** Classification head retains `LayerNorm(768) -> Linear(768, 256) -> GELU -> Dropout(0.3) -> Linear(256, 6)`, parameterized with `head_dim: int = 256` and `dropout_p: float = 0.3` to regularize against minority class overfitting.  
  — **Reversibility:** costly — Dictates classification capacity and regularization.

### 4. Logit Contract & Diagnostic Output Interface (ARCH-03)
- **D-13 (Strict Raw Logit Contract in Forward):** `forward()` ALWAYS returns unnormalized raw class logits `Tensor[B, 6]` and a diagnostic dictionary `(logits, diagnostics)` with ZERO embedded softmax. Downstream focal loss in Phase 7 operates directly on raw logits without numerical degradation.  
  — **Reversibility:** one-way — Core requirement ARCH-03 and loss function compatibility.
- **D-14 (Dedicated Inference Methods on Model):** The model exposes explicit inference convenience methods: `.predict_proba(...)` returning `F.softmax(logits, dim=1)` probabilities and `.predict(...)` returning argmax canonical class strings.  
  — **Reversibility:** reversible — Clean separation between training and inference API.
- **D-15 (Comprehensive Diagnostic Telemetry):** `forward()` returns a diagnostics dictionary populated with `spectral_gate`, `dem_gate`, `sobel_energy`, `elevation_prior`, and `dem_used` for full auditability during Phase 7 logging and Phase 8 calibration.  
  — **Reversibility:** reversible — Observability contract.
- **D-16 (Programmatic Binding to Phase 4 CanonicalClass Enum):** The model directly binds class indices to `CanonicalClass` from `alpine_explorer.core.ground_truth_manager` (`forest`: 0, `snow_ice`: 1, `water`: 2, `urban`: 3, `barren`: 4, `cloud`: 5), eliminating hardcoded magic numbers.  
  — **Reversibility:** costly — Enforces consistency across ground truth, model, and loss.

### the agent's Discretion
- Downstream planner and researcher have discretion over:
  - Exact file decomposition: whether to keep the enhanced Swin architecture inside `alpine_explorer/core/terrain_classifier.py` or modularize adapters into dedicated modules (e.g. `spectral_adapter.py`, `ridge_detector.py`).
  - Unit test fixture designs and synthetic multi-channel tensor shapes for verification.
  - Mathematical clamping bounds for Sobel ridge intensity normalization.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Architecture & Remote Sensing Specifications (Phases 1–5)
- `alpine_explorer/core/terrain_classifier.py` — Brownfield Swin-Tiny implementation with DEM patch encoder and Sobel edge detector.
- `alpine_explorer/core/loss.py` — FocalLoss and loss functions requiring unnormalized raw class logits.
- `alpine_explorer/core/geospatial_loader.py` — Windowed patch extraction with sensor spectral routing (`B6/B4/B2` SuperDove, `B3/B2/B1` Dove Classic).
- `alpine_explorer/core/ground_truth_manager.py` — Canonical 6-class landcover taxonomy (`CanonicalClass`).
- `alpine_explorer/data/splits/dataset_splits_v2.json` — Verified two-tiered dataset splits from Phase 5.

### Historical Models & Baseline Artifacts
- `alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt` — Historical baseline model checkpoint (113,121,306 bytes, permanently frozen).
- `alpine_explorer/scratch/phase6_4/reports/final_scientific_audit_report.md` — Baseline performance metrics ($\tau^* = 0.34$, 34.62% overall accuracy, 10.59% snow precision).
- `alpine_explorer/scratch/phase6_2_FINAL_PLAN.md` — Original architectural gates and design intentions.

### Project Standards & Requirements
- `.planning/PROJECT.md` — Core value, hardware constraints (RTX 3050 Laptop 4GB VRAM), and brownfield preservation rules.
- `.planning/REQUIREMENTS.md` — Requirements ARCH-01, ARCH-02, and ARCH-03.
- `.planning/ROADMAP.md` — Phase 6 scope, deliverables, and success criteria.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `DEMPatchEncoder` in `terrain_classifier.py`: Proven 3-layer convolutional downsampler converting 1-channel DEM $(B, 1, 224, 224) \to (B, 3136, 96)$ tokens matching Swin patch size 4.
- `SobelEdgeDetector` in `terrain_classifier.py`: Conv2d-based Sobel kernel filters computing gradient magnitude and mean sharpness.
- `ElevationAwareGate` in `terrain_classifier.py`: Soft logit prior modulating snow and cloud logits based on seasonal month and station susceptibility.
- `TemporalEmbedding` in `terrain_classifier.py`: Learned 96-dim month embedding broadcast-added to Swin patch tokens.

### Established Patterns
- `CanonicalClass` enum from `ground_truth_manager.py`: Strict 6-class indexing (`forest`=0, `snow_ice`=1, `water`=2, `urban`=3, `barren`=4, `cloud`=5).
- Pure raw logits output: `forward()` must never apply softmax internally; probability calculation is strictly opt-in or performed in dedicated inference methods.
- Windows multiprocessing and memory safety: GPU tensors must fit within 4.0 GB VRAM with PyTorch AMP FP16.

### Integration Points
- Data Loader: Consumes batches from `GeospatialPatchDataset` via `geospatial_collate_fn`.
- Training Pipeline: Prepares the neural backbone for Phase 7 GPU training with `FocalLoss`.
- Inference Tile Engine: Prepares the model for Phase 8 single-shot evaluation and Phase 9 whole-scene sliding-window inference.

</code_context>

<specifics>
## Specific Ideas

- Ensure model initialization logs parameter counts: total parameters, trainable parameters, and percentage unfrozen.
- Ensure the $1\times 1$ spectral adapter can dynamically adapt to 3, 4, or 8 channels based on input tensor shape `x.shape[1]`.
- Retain Phase 6.4 baseline compatibility while eliminating the legacy `return_logits=False` default that previously introduced softmax into loss inputs.

</specifics>

<deferred>
## Deferred Ideas

- Full self-supervised pre-training (MAE / SimMIM) on the 1,104 `ssl_train_pool` patches (belongs in Phase 7).
- Post-hoc temperature scaling and ECE calculation (belongs in Phase 8).
- Semantic segmentation conversion (explicitly out of scope; project uses patch-level classification).

</deferred>

---

*Phase: 6-RGB, 4-Band and 8-Band Swin Transformer Model Architecture*  
*Context gathered: 2026-11-20*  
