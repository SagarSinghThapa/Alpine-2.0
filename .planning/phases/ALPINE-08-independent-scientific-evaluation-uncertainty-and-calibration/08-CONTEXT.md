# Phase 8: Independent Scientific Evaluation, Uncertainty and Calibration - Context

**Gathered:** 2026-11-21  
**Status:** Ready for planning  

<domain>
## Phase Boundary

Phase 8 implements the complete scientific evaluation, uncertainty quantification, and probability calibration infrastructure (`alpine_explorer/core/scientific_evaluator.py`, CLI scripts, and reporting artifacts) for mountain terrain classification. The phase delivers validation-only decision threshold optimization, post-hoc temperature scaling calibration, Expected Calibration Error (ECE) and Brier score measurement, and publication-grade reliability diagrams and confusion matrices. The evaluation engine reverifies the historical Phase 6.4 baseline (`scratch/phase6_4/checkpoints_b/best_model.pt`) on the 156-sample locked test split without fabricating nonexistent Phase 7 model results. Strict scientific isolation is enforced: locked test data is never used to select thresholds, calibrate probabilities, or adjust architecture, and previously accessed test data is formally distinguished from future untouched benchmarks. All historical checkpoints, frozen human reviews, and source rasters remain permanently immutable. Full six-class training is not launched.

</domain>

<decisions>
## Implementation Decisions

### 1. Decision Threshold Tuning Strategy (EVAL-01)
- **D-01 (Precision-Constrained Validation Tuning with Infeasibility Flag [Option 1A modified]):**
  Threshold optimization searches candidate snow thresholds $\tau_{\text{snow}} \in [0.10, 0.90]$ (step 0.01) strictly on validation probabilities (`supervised_val`: 157 samples) aiming to satisfy the mountain safety constraint:
  $$\text{Snow Precision} \ge 40\%, \quad \text{Snow Recall} \ge 70\%$$
  If both target constraints cannot simultaneously be satisfied on validation data, the tuner will **NOT force an artificial threshold**. Instead, it flags the constraint as *infeasible* in the output telemetry and falls back to maximizing the unconstrained selection score ($\text{Macro-F1} + 1.5 \times \text{Snow-F1}$), transparently documenting the tradeoff curve.
  — **Reversibility:** costly — Determines the threshold optimization contract and safety fallback logic.
- **D-02 (Strict Prohibition of Test Set Peeking):**
  Zero locked-test samples may be accessed or inspected during threshold selection. Optimal threshold $\tau^*$ is determined strictly on validation data and permanently locked in `calibration_parameters.json` before any test-set evaluation occurs.  
  — **Reversibility:** one-way — Enforces core scientific integrity and prevents evaluation leakage.

### 2. Probability Calibration & Uncertainty Quantification (EVAL-02)
- **D-03 (Post-Hoc Temperature Scaling [Option 2A]):**
  Learns a single temperature parameter $T^* > 0$ on validation logits by minimizing Negative Log-Likelihood (NLL) via gradient descent (`torch.optim.LBFGS` or Adam):
  $$\min_{T > 0} -\sum_{i=1}^{N_{\text{val}}} \log \left( \frac{\exp(z_{i, y_i} / T)}{\sum_c \exp(z_{i, c} / T)} \right)$$
  Calculates pre- and post-calibration metrics: Expected Calibration Error (ECE) with $M=15$ equal-width bins, Maximum Calibration Error (MCE), and Brier score ($B = \frac{1}{N} \sum_i \sum_c (p_{ic} - y_{ic})^2$).  
  — **Reversibility:** reversible — Calibrates prediction confidence for downstream human-in-the-loop safety decisions.
- **D-04 (Publication-Quality Reliability Diagrams):**
  Generates dual-panel reliability diagrams (accuracy vs confidence with gap shading and sample count histogram) before and after temperature scaling, providing clear visual auditability of probability overconfidence.  
  — **Reversibility:** reversible — Visual audit artifact.

### 3. Benchmarking Scope & Baseline Re-verification (EVAL-03)
- **D-05 (Historical Phase 6.4 Baseline Re-verification [Option 3B modified]):**
  The evaluation engine rigorously reverifies the historical Phase 6.4 baseline checkpoint (`scratch/phase6_4/checkpoints_b/best_model.pt`, SHA256: `df11f37...`) on the 156-sample locked test split (`gui_tasks_v2.csv` / `dataset_splits_v2.json`) using the newly standardized `ScientificEvaluator`. Validates exact reproduction of historical metrics:
  $$\text{Accuracy} = 34.62\%, \quad \text{Macro-F1} = 0.1326, \quad \text{Snow Precision} = 10.59\%, \quad \text{Snow Recall} = 90.00\%, \quad \text{Cloud Precision} = 70.3\%$$
  Audits the historical failure mode (74 cloud patches mispredicted as snow).  
  — **Reversibility:** one-way — Anchors scientific comparison to verified ground-truth numbers.
- **D-06 (No Evaluation of Nonexistent Checkpoints):**
  Because Phase 7's `LabelSufficiencyGate` correctly blocked six-class model training on the incomplete 197-sample Munsyari Jan split, Phase 8 will **NOT evaluate nonexistent Phase 7 model checkpoints** or fabricate new-model metrics.  
  — **Reversibility:** one-way — Prohibits phantom benchmarking.
- **D-07 (Conditional Comparative Reporting):**
  Comparative reporting in `alpine_explorer/reports/scientific_evaluation_report.md` is strictly conditional: it fully documents the verified Phase 6.4 baseline and failure analysis, but generates model-vs-model delta tables if and only if a valid trained checkpoint is present on disk.  
  — **Reversibility:** reversible — Ensures transparent, honest scientific communication.

### 4. Reporting Deliverables & Visual Artifacts (EVAL-03)
- **D-08 (Publication-Grade Deliverables [Option 4A]):**
  Outputs:
  - `alpine_explorer/core/scientific_evaluator.py`: Complete evaluation, threshold tuning, and temperature scaling engine.
  - `alpine_explorer/reports/scientific_evaluation_report.md`: Formal markdown evaluation audit report.
  - `alpine_explorer/reports/test_metrics.json`: Comprehensive machine-readable metrics payload.
  - `alpine_explorer/reports/calibration_parameters.json`: Saved locked threshold $\tau^*$ and temperature $T^*$.
  - Figures in `alpine_explorer/reports/figures/`:
    - `confusion_matrix_baseline.png`: Normalized confusion matrix of baseline performance.
    - `reliability_diagram.png`: Reliability diagrams and confidence histograms before and after temperature scaling.
    - `threshold_pr_curve.png`: Snow precision and recall as a function of threshold $\tau_{\text{snow}}$.  
  — **Reversibility:** reversible — Standardized artifact package.

### 5. Scientific Protocol & Single-Shot Evaluation Integrity
- **D-09 (Two-Stage Decoupled Evaluation Workflow [Option 5A]):**
  The evaluation CLI explicitly separates validation tuning from test evaluation into two distinct commands/stages:
  1. `tune_and_calibrate`: Consumes validation split only, tunes $\tau^*$ and $T^*$, and saves `calibration_parameters.json`.
  2. `evaluate_locked_test`: Consumes `calibration_parameters.json` and executes a **single, uniterated forward pass** on the 156 locked test samples. Reruns with modified thresholds are flagged as exploratory post-hoc ablations.  
  — **Reversibility:** one-way — Protects against iterative test-set snooping.
- **D-10 (Test Data Exposure History Documentation):**
  The audit report and documentation must explicitly distinguish previously accessed test data (the 156 samples from `gui_tasks_v2.csv` used as the historical benchmark) from a genuinely untouched future test set, maintaining total transparency about data provenance.  
  — **Reversibility:** one-way — Essential scientific disclosure for publication.

### 6. Brownfield Preservation & Execution Boundaries
- **D-11 (Brownfield Asset Immutability):**
  All historical checkpoints (`scratch/phase6_4/checkpoints_b/best_model.pt`), frozen review CSVs (`scratch/phase7/human_review_v2_frozen.csv`), and source GeoTIFF rasters remain cryptographically untouched.  
  — **Reversibility:** one-way — Core project preservation mandate.
- **D-12 (Full Training Prohibition):**
  Complete evaluation and calibration infrastructure is constructed, unit-tested, and verified on baseline and synthetic test fixtures without launching full six-class GPU training.  
  — **Reversibility:** one-way — Respects label-sufficiency boundary established in Phase 7.

### the agent's Discretion
- Exact optimization algorithm for temperature scaling (`scipy.optimize.minimize_scalar` or PyTorch L-BFGS).
- Matplotlib styling, color palettes, and formatting details for publication figures.
- Unit test fixture design for synthetic calibration curves and threshold sweeps.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Historical Baselines & Audit Reports
- `alpine_explorer/scratch/phase6_4/reports/final_scientific_audit_report.md` — Authoritative Phase 6.4 baseline metrics (34.62% acc, 0.1326 macro-F1, 10.59% snow precision, $\tau^* = 0.34$, 74 cloud false positives).
- `alpine_explorer/scratch/phase6_4/reports/locked_test_results.json` — Machine-readable Phase 6.4 locked test results.
- `alpine_explorer/scratch/phase6_4/reports/validation_threshold_tuning.json` — Phase 6.4 validation threshold search log.
- `alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt` — Historical baseline model checkpoint (113,121,306 bytes, SHA256: `df11f37...`).
- `alpine_explorer/scratch/phase6_4/evaluate_locked_test.py` — Historical evaluation script and dataset loader.

### Architecture & Ground Truth Contracts (Phases 1–7)
- `alpine_explorer/core/models/swin_multispectral.py` — Unified `MultispectralSwinTerrainClassifier` with strict unnormalized raw logit contract.
- `alpine_explorer/core/terrain_classifier.py` — Backward-compatible facade exposing `SwinTerrainHead`.
- `alpine_explorer/core/ground_truth_manager.py` — `CanonicalClass` 6-class landcover taxonomy and metadata models.
- `alpine_explorer/data/splits/dataset_splits_v2.json` — Two-tiered splits (157 `supervised_val`, 156 `locked_test`).
- `alpine_explorer/core/training_pipeline.py` — `CheckpointManager`, `LabelSufficiencyGate`, and `ExperimentTracker`.

### Project Requirements & Hardware Boundaries
- `.planning/PROJECT.md` — Core value, hardware boundaries, and brownfield preservation rules.
- `.planning/REQUIREMENTS.md` — Requirements `EVAL-01`, `EVAL-02`, and `EVAL-03`.
- `.planning/ROADMAP.md` — Phase 8 scope, deliverables, and success criteria.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `evaluate_locked_test.py` in `scratch/phase6_4/`: Working implementation of windowed GeoTIFF patch extraction for test samples, confusion matrix calculation, and threshold evaluation.
- `SwinTerrainHead` in `core/terrain_classifier.py`: Compatible neural backbone executing forward pass with raw logits or probabilities.
- `CanonicalClass` in `core/ground_truth_manager.py`: Strict mapping for confusion matrix labels (`forest`=0, `snow_ice`=1, `water`=2, `urban`=3, `barren`=4, `cloud`=5).

### Established Patterns
- Single-shot test evaluation: Never loop over test set to optimize hyperparameters.
- Clean separation between validation tuning ($\tau^*, T^*$) and test-set verification.
- Headless matplotlib plotting (`matplotlib.use('Agg')`) for publication-grade visualizations.

### Integration Points
- Input: Ingests `dataset_splits_v2.json`, `gold_standard_labels.json`, and satellite GeoTIFFs via `GeospatialPatchDataset` or windowed readers.
- Output: Produces `scientific_evaluation_report.md` and `test_metrics.json` consumed by project stakeholders and Phase 9/10 downstream systems.

</code_context>

<specifics>
## Specific Ideas

- The `ThresholdTuner` should return a structured `ThresholdTuningResult` containing:
  - `optimal_snow_threshold`: float
  - `target_constraints_met`: bool
  - `validation_macro_f1`: float
  - `validation_snow_precision`: float
  - `validation_snow_recall`: float
  - `sweep_records`: list of evaluation records across candidate thresholds
- The `TemperatureScaler` should output:
  - `optimal_temperature`: float ($T^*$)
  - `uncalibrated_ece`: float
  - `calibrated_ece`: float
  - `uncalibrated_brier`: float
  - `calibrated_brier`: float
  - `reliability_diagram_bins`: bin-level confidence and accuracy arrays

</specifics>

<deferred>
## Deferred Ideas

- Model-vs-model comparative benchmarking: Deferred until a new six-class model is trained following dataset label expansion.
- Full 6-class training execution: Deferred until training label sufficiency is resolved.
- Monte Carlo dropout spatial uncertainty maps: Deferred to Phase 9 whole-scene inference.

</deferred>
