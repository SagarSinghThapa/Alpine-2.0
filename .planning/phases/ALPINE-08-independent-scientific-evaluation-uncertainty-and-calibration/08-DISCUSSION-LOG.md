# Phase 8: Independent Scientific Evaluation, Uncertainty and Calibration - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-21  
**Phase:** 8-Independent Scientific Evaluation, Uncertainty and Calibration  
**Areas discussed:** Decision Threshold Tuning Strategy, Probability Calibration & Uncertainty Quantification, Comparative Benchmarking Scope, Reporting Deliverables & Visual Artifacts, Scientific Protocol & Single-Shot Integrity  

---

## 1. Decision Threshold Tuning Strategy (EVAL-01)

| Option | Description | Selected |
| :--- | :--- | :---: |
| **Precision-Constrained Tuning with Infeasibility Flag (1A modified)** | Search $\tau_{\text{snow}} \in [0.10, 0.90]$ strictly on validation probabilities aiming for Snow Precision $\ge 40\%$ and Recall $\ge 70\%$; flag as infeasible if unattainable without forcing an artificial threshold | ✓ |
| **Unconstrained Composite Sweep (1B)** | Sweep $\tau_{\text{snow}}$ to maximize $\text{Macro-F1} + 1.5 \times \text{Snow-F1}$ without explicit precision constraints (Phase 6.4 replication) | |
| **Pure Softmax Argmax Baseline (1C)** | Default $\text{argmax}_c P(c)$ with no threshold shifts | |

**User's choice:** Option 1A modified.  
**Notes:** Threshold tuning is performed strictly on validation holdout probabilities (`supervised_val`: 157 samples). If both precision $\ge 40\%$ and recall $\ge 70\%$ cannot simultaneously be achieved on validation data, the tuner will explicitly report the constraint as *infeasible* rather than forcing a threshold, and fall back to the unconstrained selection score. Zero locked-test data may be used to select thresholds.

---

## 2. Probability Calibration & Uncertainty Quantification (EVAL-02)

| Option | Description | Selected |
| :--- | :--- | :---: |
| **Post-Hoc Temperature Scaling + 15-Bin ECE & Reliability Diagrams (2A)** | Learn single temperature scalar $T^*$ via NLL minimization; compute 15-bin ECE, MCE, Brier score, and generate dual-panel reliability diagrams | ✓ |
| **Diagonal Vector Scaling (2B)** | Learn class-specific diagonal vector $W \in \mathbb{R}^6$ and bias $b$ on validation logits | |
| **Isotonic Regression per Class (2C)** | Fit non-parametric isotonic regression curves per class | |

**User's choice:** Option 2A.  
**Notes:** Provides principled, distribution-preserving calibration on validation logits, generating publication-quality reliability diagrams with confidence histograms and error gap shading.

---

## 3. Comparative Benchmarking Scope (EVAL-03)

| Option | Description | Selected |
| :--- | :--- | :---: |
| **Dual-Model Comparative Audit (3A)** | Evaluate both historical Phase 6.4 baseline and Phase 7 trained model side-by-side | |
| **Historical Baseline Re-verification Only (3B modified)** | Re-verify historical Phase 6.4 baseline without inventing new-model results; make comparative reports conditional on actual trained checkpoints | ✓ |
| **Ablation Multi-Model Suite (3C)** | Evaluate Phase 6.4 baseline, Phase 7 models with/without temperature scaling, and ridge override ablations | |

**User's choice:** Option 3B modified.  
**Notes:** 
- Phase 7 implemented the training infrastructure but did NOT train a new six-class model because the label-sufficiency gate correctly blocked training.
- Build and test complete evaluation and calibration infrastructure, but reverify the historical Phase 6.4 baseline without inventing new-model results.
- Do NOT evaluate nonexistent Phase 7 checkpoints. Comparative reports must be conditional on actual trained checkpoints existing on disk.

---

## 4. Reporting Deliverables & Visual Artifacts (EVAL-03)

| Option | Description | Selected |
| :--- | :--- | :---: |
| **Publication-Grade Markdown Report + Dual Figures + JSON (4A)** | Structured markdown report (`scientific_evaluation_report.md`), machine-readable `test_metrics.json`, and figures in `reports/figures/` (confusion matrices, reliability diagrams, PR tradeoff curve) | ✓ |
| **Minimalist Text & JSON Only (4B)** | Output only `test_metrics.json` and terminal console table | |
| **Standalone Interactive HTML Dashboard (4C)** | Single-file interactive HTML dashboard with Plotly charts | |

**User's choice:** Option 4A.  
**Notes:** 100% local, self-contained scientific artifacts. Outputs formal markdown audit report, machine-readable metrics JSON, and publication-quality figures.

---

## 5. Scientific Protocol & Single-Shot Evaluation Integrity

| Option | Description | Selected |
| :--- | :--- | :---: |
| **Two-Stage Decoupled Evaluation CLI (5A)** | Separate commands for Stage 1 (`tune_and_calibrate` on validation) and Stage 2 (`evaluate_locked_test` on locked test); reruns flagged as exploratory | ✓ |
| **Single End-to-End Orchestrated Pass (5B)** | Unified script automatically running validation tuning then immediately evaluating locked test in one pass | |

**User's choice:** Option 5A.  
**Notes:** Strictly prevents iterative test-set snooping. Zero locked-test results may be used to select thresholds, calibrate probabilities, or tune model architecture. Preserve historical evaluation results and formally distinguish previously accessed test data from a genuinely untouched future test set.

---

## 6. Summary of User-Mandated Safeguards

1. Build and test the complete evaluation and calibration infrastructure.
2. Re-verify the historical Phase 6.4 baseline without inventing new-model results.
3. Implement validation-only threshold tuning. If snow precision $\ge 40\%$ and recall $\ge 70\%$ cannot both be achieved, report the constraint as infeasible rather than forcing a threshold.
4. Implement temperature scaling, ECE, MCE, Brier score, and reliability diagrams.
5. Preserve historical evaluation results and distinguish previously accessed test data from a genuinely untouched future test set.
6. Do not evaluate nonexistent Phase 7 checkpoints.
7. Make comparative reports conditional on actual trained checkpoints.
8. Do not use locked-test results to select thresholds, calibrate probabilities, or tune model architecture.
9. Preserve all historical checkpoints, frozen human labels, and source imagery.
10. Do not launch full six-class training.

---

## the agent's Discretion

- Choice between `scipy.optimize.minimize_scalar` and PyTorch L-BFGS for temperature optimization.
- Matplotlib styling, aspect ratio, and typography for publication figures.
- Synthetic fixture design for unit testing calibration and threshold modules.

## Deferred Ideas

- Model-vs-model comparative delta audit: Deferred until a new six-class model is trained following dataset label expansion.
- Full 6-class training execution: Deferred until training label sufficiency is established across all 6 landcover classes.
- Monte Carlo spatial uncertainty mapping: Deferred to Phase 9 whole-scene sliding-window inference.
