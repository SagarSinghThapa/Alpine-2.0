# Phase 6: RGB, 4-Band and 8-Band Swin Transformer Model Architecture - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-20  
**Phase:** 6-RGB, 4-Band and 8-Band Swin Transformer Model Architecture  
**Areas discussed:** Multispectral Input Adapter Architecture, Elevation & Ridge Line Edge Detection Integration, Swin Backbone Freezing Strategy & Memory Budgets, Logit Contract & Diagnostic Output Interface  

---

## 1. Multispectral Input Adapter Architecture (ARCH-01)

### Q1: Input Channel Ingestion & Pretrained Feature Reuse
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Dedicated Input Projections (1x1 Conv Adapter)** | Learnable 1x1 Conv2d maps any $C \in \{3, 4, 8\} \to 3$ before standard Swin patch embedding, preserving pretrained weights | ✓ |
| Inflated Weight Patch Embed | Replace patch_embed Conv2d ($C \to 96$), initializing channels 0-2 from ImageNet RGB and extra channels from mean weights | |
| Multi-Head Modality Embeddings | Maintain 3 distinct patch_embed modules (`embed_3ch`, `embed_4ch`, `embed_8ch`) selected dynamically by `x.shape[1]` | |

**User's choice:** Dedicated Input Projections (1x1 Conv Adapter).  
**Notes:** Preserves the core ImageNet Swin backbone completely unmodified and shared across sensor types.

### Q2: Adapter Weights Initialization for Multispectral Channels
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Identity + Residual Zero-Init** | RGB channels initialize to identity ($I_3$); extra channels initialize to 0.0, ensuring epoch 0 equals pure RGB with zero initial gradient shock | ✓ |
| Spectral Heuristic Initialization | RGB as identity; extra NIR and Red-Edge channels initialize with small positive weights proportional to NDSI/NDVI ratios | |
| Standard Kaiming/Xavier Initialization | Random uniform initialization across all input channels, learning spectral combination from scratch | |

**User's choice:** Identity + Residual Zero-Init.  
**Notes:** Ensures training starts smoothly from proven RGB baselines before gradually incorporating multispectral bands.

### Q3: Sensor Band Alignment Contract
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Canonical Pre-Sorted Channel Contract** | Model strictly expects channels `[0, 1, 2]` to be primary Red, Green, Blue and `[3..N]` to be auxiliary bands (handled by Phase 2 loader) | ✓ |
| Embedded Spectral Router in Model | Model inspects `sensor_model` metadata and internally re-indexes SuperDove (`B6/B4/B2`) and Dove Classic (`B3/B2/B1`) bands | |
| Sensor-Specific Sub-Adapters | Distinct modular classes (`SuperDoveAdapter`, `DoveClassicAdapter`, `RGBAdapter`) swapped via a `sensor_type` parameter | |

**User's choice:** Canonical Pre-Sorted Channel Contract.  
**Notes:** Clear separation of concerns: dataset loader guarantees spectral alignment; model focuses on representation learning.

### Q4: Dynamic Spectral Gating Mechanism
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Learnable Sigmoid Residual Gate** | $x_{\text{adapted}} = x_{\text{RGB}} + \sigma(\alpha) \cdot \text{Proj}(x_{\text{aux}})$ with $\alpha$ initialized to $-3.0$ (near-zero start), ensuring smooth convergence | ✓ |
| Squeeze-and-Excitation Channel Gate | Dynamic SE block (GAP -> MLP -> Sigmoid) that contextually weights spectral channels per patch based on brightness | |
| Direct Dense Linear Projection | Standard 1x1 Conv2d without residual connection or gating scalar, directly transforming $C \to 3$ channels | |

**User's choice:** Learnable Sigmoid Residual Gate.  
**Notes:** Gives the model explicit control to dial up or down multispectral influence while maintaining baseline stability.

---

## 2. Elevation & Ridge Line Edge Detection Integration (ARCH-02)

### Q5: Sobel Edge Detector Role in Ridge Disambiguation
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Morphological Ridge Override on Post-Head Logits** | Sobel edge detector identifies sharp ridge fractures; high gradient + bright texture boosts snow logit and penalizes cloud logit | ✓ |
| Dual-Channel DEM + Edge Mid-Fusion | Concatenate Sobel edge map with DEM ($B, 2, 224, 224$) into `DEMPatchEncoder`, feeding edge tokens directly into Swin attention windows | |
| Learned Edge Auxiliary Branch | Small CNN head predicting a binary `is_ridge` scalar that modulates classification probabilities | |

**User's choice:** Morphological Ridge Override on Post-Head Logits.  
**Notes:** Direct, auditable mathematical mechanism directly addressing historical Phase 6.4 ridge-snow-to-cloud confusion.

### Q6: DEM Mid-Fusion Missing Data Fallback
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Zero-Tensor Fallback with Sigmoid Gate Bypass** | If `dem is None`, bypass DEM encoder entirely (zero added tokens) and record `dem_used=False` in diagnostics | ✓ |
| Constant Mean Elevation Imputation | Impute synthetic planar DEM at regional mean elevation (e.g. 2,050m for Manali) so the tensor branch always executes | |
| Strict Mandatory Input | DEM is mandatory for all forward passes; raise ValueError if missing | |

**User's choice:** Zero-Tensor Fallback with Sigmoid Gate Bypass.  
**Notes:** High robustness for unit testing and varied deployment environments.

### Q7: Elevation Prior Weight Calibration
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Bounded Configurable Hyperparameter (0.30)** | Deterministic, auditable scalar prior preventing low-altitude/summer snow hallucinations without destabilizing gradients | ✓ |
| Learnable Bounded Parameter | Learnable `nn.Parameter` clamped to $[0.0, 0.5]$ via sigmoid, tuning elevation influence via backpropagation | |
| Hard Rule Disqualification | Hard threshold setting snow logit to $-\infty$ below 1,800m in summer months | |

**User's choice:** Bounded Configurable Hyperparameter (0.30).  
**Notes:** Preserves scientific interpretability and keeps prior influence strictly controlled.

### Q8: Seasonal Context Injection
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Dual-Level Seasonal Context** | Both patch-level 96-dim learned token injection in Swin and integer month lookup in `ElevationAwareGate`, degrading to neutral if None | ✓ |
| Logit-Level Gating Only | Remove patch-level temporal embedding; use month context strictly in post-head `ElevationAwareGate` | |
| Continuous Cyclical Day-of-Year Encoding | Replace discrete month with sin/cos cyclical day-of-year embeddings | |

**User's choice:** Dual-Level Seasonal Context.  
**Notes:** Informs both spatial attention patterns and post-head probability priors.

---

## 3. Swin Backbone Freezing Strategy & Memory Budgets

### Q9: Swin Backbone Freezing & VRAM Budget (4GB RTX 3050)
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Configurable Staged Freezing (Stages 0-1 Frozen, 2-3 Trainable)** | Preserves reusable ImageNet low-level features while fine-tuning cloud/ridge attention, fitting $< 3.0\text{ GB}$ VRAM | ✓ |
| Completely Frozen Backbone (Head-Only Training) | Freeze all 4 Swin stages; train only spectral adapter, DEM encoder, and classification head ($< 1.5\text{ GB}$ VRAM) | |
| Progressive Multi-Stage Unfreezing | Warm up on head-only for $N$ epochs, then progressively unfreeze stages 3 and 2 with layer-wise decaying learning rates | |

**User's choice:** Configurable Staged Freezing (Stages 0-1 Frozen, 2-3 Trainable).  
**Notes:** Balances representation adaptation with strict 4GB VRAM safety.

### Q10: Gradient Checkpointing Toggle
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Built-in Gradient Checkpointing Toggle** | Configurable `gradient_checkpointing` flag saving ~40% activation memory on unfrozen stages for stable batch size 16-32 | ✓ |
| No Checkpointing (Strict Batch Size 16) | Keep checkpointing off to avoid compute recomputation overhead, restricting batch size strictly to 16 | |
| Always-On Gradient Checkpointing | Hardcode gradient checkpointing on all unfrozen Swin transformer blocks unconditionally | |

**User's choice:** Built-in Gradient Checkpointing Toggle.  
**Notes:** Provides a toggle to prevent OOM spikes during training without forcing recomputation during evaluation.

### Q11: Pretrained Weight Loading & Offline Fallback
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Cached Weights with Deterministic Mock Fallback for Tests** | Load from HF hub/cache; fall back gracefully to deterministic random init for offline CI tests | ✓ |
| Strict Network Requirement | Always require HuggingFace Hub online connection; raise `OSError` if unavailable | |
| Bundled Local Checkpoint | Require a local `.pt` weight file path in `alpine_explorer/checkpoints/` before loading | |

**User's choice:** Cached Weights with Deterministic Mock Fallback for Tests.  
**Notes:** Guarantees CI unit tests never stall or fail due to network interruptions.

### Q12: Classification Head Topology & Regularization
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Configurable 2-Layer MLP Head (256 Hidden, Dropout 0.3)** | `LayerNorm -> Linear(768, 256) -> GELU -> Dropout(0.3) -> Linear(256, 6)` regularizing against minority class overfitting | ✓ |
| Direct Single-Layer Linear Projection | `Linear(768, 6)` directly on pooled Swin features for minimal parameter count | |
| Deep 3-Layer MLP with Residual Skip | 768 -> 512 -> 256 -> 6 with residual connections for maximum head capacity | |

**User's choice:** Configurable 2-Layer MLP Head (256 Hidden, Dropout 0.3).  
**Notes:** Retains proven capacity while providing critical dropout regularization for rare classes.

---

## 4. Logit Contract & Diagnostic Output Interface (ARCH-03)

### Q13: Forward Method Return Contract
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Strict Raw Logits by Default (ARCH-03)** | `forward()` ALWAYS returns unnormalized raw logits (`Tensor[B, 6]`, `diagnostics_dict`) with zero embedded softmax | ✓ |
| Structured ModelOutput Dataclass | Return `TerrainClassifierOutput` dataclass containing `.logits` (raw), `.probabilities` (softmax), and `.diagnostics` | |
| Flag-Controlled (`return_probabilities=False`) | Default to raw logits for focal loss, with opt-in flag for inference probabilities | |

**User's choice:** Strict Raw Logits by Default (ARCH-03).  
**Notes:** Eliminates the historical bug where embedded softmax corrupted focal loss calculations.

### Q14: Inference Helper Interface
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Dedicated .predict_proba() and .predict() Methods** | Model exposes explicit methods returning softmax probabilities and canonical class strings | ✓ |
| Separate TerrainInferencePipeline Wrapper | Keep `nn.Module` strictly minimal with only `forward()`; wrap in separate inference pipeline for evaluation/API | |
| Standalone Functional Utilities | Module only has `forward()`; provide standalone utility functions for post-processing | |

**User's choice:** Dedicated `.predict_proba()` and `.predict()` Methods.  
**Notes:** Clean, idiomatic PyTorch API separating training forward passes from inference.

### Q15: Diagnostic Telemetry Content
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Comprehensive Gating Telemetry** | Return `spectral_gate`, `dem_gate`, `sobel_energy`, `elevation_prior`, and `dem_used` in diagnostics for full auditability | ✓ |
| Minimal Telemetry | Return only `spectral_gate` and `dem_gate` scalars in diagnostics | |
| Pure Logits Only | Forward returns only `Tensor[B, 6]`; diagnostics require a separate explicit `inspect()` call | |

**User's choice:** Comprehensive Gating Telemetry.  
**Notes:** Enables full observability during Phase 7 loss tracking and Phase 8 uncertainty calibration.

### Q16: Taxonomy Binding
| Option | Description | Selected |
| :--- | :--- | :---: |
| **Programmatic Binding to CanonicalClass Enum** | Model explicitly binds class indices to Phase 4 `CanonicalClass` enum, eliminating hardcoded magic numbers | ✓ |
| Config-Driven List | Model reads `TERRAIN_CLASSES` list from `alpine_explorer/config.py` at initialization | |
| Unbound Generic N-Class | Model accepts arbitrary `num_classes` integer without domain taxonomy binding | |

**User's choice:** Programmatic Binding to CanonicalClass Enum.  
**Notes:** Guarantees absolute index parity across ground truth, neural network, and focal loss.

---

## the agent's Discretion
- Code modularization structure: whether to keep enhanced Swin architecture inside `alpine_explorer/core/terrain_classifier.py` or modularize adapters into dedicated files.
- Exact unit test fixture designs and tensor dimension mocks for synthetic testing.

## Deferred Ideas
- Pre-training MAE / self-supervised pretraining on 1,104 unlabelled SSL patches (Phase 7).
- Temperature scaling calibration on validation set (Phase 8).
