# Phase 8: Independent Scientific Evaluation, Uncertainty and Calibration - Validation Strategy

**Document Status:** Locked  
**Phase:** ALPINE-08-independent-scientific-evaluation-uncertainty-and-calibration  
**Date:** 2026-11-21  
**Requirements Covered:** `EVAL-01`, `EVAL-02`, `EVAL-03`  
**Decisions Enforced:** `D-01` through `D-12`  

---

## 1. Validation Architecture & Modularization

The evaluation, calibration, and reporting system for Phase 8 is organized into modular components under `alpine_explorer/core/scientific_evaluator.py`, CLI runner scripts, and automated test suites:

```
alpine_explorer/
├── core/
│   └── scientific_evaluator.py       # ThresholdTuner, TemperatureScaler, ScientificEvaluator, EvaluationReporter
├── reports/
│   ├── scientific_evaluation_report.md # Formal audit report with historical baseline re-verification
│   ├── test_metrics.json             # Machine-readable evaluation and calibration metrics
│   ├── calibration_parameters.json   # Locked validation threshold tau* and temperature T*
│   └── figures/
│       ├── confusion_matrix_baseline.png # Normalized multi-class confusion matrix
│       ├── reliability_diagram.png       # 15-bin reliability diagram before and after temperature scaling
│       └── threshold_pr_curve.png        # Precision-Recall tradeoff curve as a function of tau_snow
scripts/
└── evaluate_model.py                 # Two-stage CLI runner (tune_and_calibrate, evaluate_locked_test)
tests/
├── test_evaluator_components.py      # Wave 1 unit tests: ThresholdTuner and TemperatureScaler
└── test_evaluator.py                 # Wave 2 comprehensive test matrix (TEST-01 to TEST-09)
```

---

## 2. Comprehensive Test Matrix (`tests/test_evaluator.py`)

The automated test suite evaluates 9 critical criteria across threshold optimization, calibration correctness, single-shot evaluation integrity, and baseline reproduction:

| Test ID | Test Name | Target Component | Verifies Requirement | Description & Success Criteria |
| :---: | :--- | :--- | :---: | :--- |
| **TEST-01** | `test_threshold_tuner_feasible` | `ThresholdTuner` | `EVAL-01`, `D-01` | Evaluates synthetic validation probabilities where $\tau=0.45$ yields Precision $\ge 40\%$ and Recall $\ge 70\%$. Asserts `target_constraints_met is True`, `infeasibility_flag is False`, and $\tau^* = 0.45$. |
| **TEST-02** | `test_threshold_tuner_infeasible_fallback` | `ThresholdTuner` | `EVAL-01`, `D-01` | Evaluates synthetic validation probabilities where snow precision cannot exceed $25\%$. Asserts `target_constraints_met is False`, `infeasibility_flag is True`, falls back to maximizing selection score, and logs tradeoff. |
| **TEST-03** | `test_threshold_tuner_anti_collapse` | `ThresholdTuner` | `EVAL-01`, `D-01` | Candidate threshold forces $> 50\%$ of predictions into snow when true prevalence is $< 20\%$. Asserts threshold is flagged as collapsed and rejected from candidate pool. |
| **TEST-04** | `test_temperature_scaling_nll_minimization` | `TemperatureScaler` | `EVAL-02`, `D-03` | Evaluates overconfident synthetic logits. Asserts optimal temperature $T^* > 1.0$ is found and $\mathcal{L}_{\text{NLL}}(T^*) < \mathcal{L}_{\text{NLL}}(1.0)$. |
| **TEST-05** | `test_ece_mce_brier_analytical_parity` | `TemperatureScaler` | `EVAL-02`, `D-03` | Evaluates handcrafted 4-sample probability matrix against analytically precalculated ground truth. Asserts calculated 15-bin ECE, MCE, and Brier scores match analytical values within $10^{-6}$. |
| **TEST-06** | `test_checkpoint_loading_strict_false` | `ScientificEvaluator` | `EVAL-03`, `D-05` | Loads historical baseline `best_model.pt` with `strict=False` into model architecture. Asserts checkpoint loads cleanly without missing key errors. |
| **TEST-07** | `test_baseline_reproduction_smoke` | `ScientificEvaluator` | `EVAL-03`, `D-05` | Evaluates historical `best_model.pt` on the 156 locked test samples with $\tau^* = 0.34$. Asserts exact reproduction: $\text{Acc} = 34.62\% \pm 0.1\%$, $\text{Macro-F1} = 0.1326 \pm 0.001$, $\text{Snow Recall} = 90.00\%$, $\text{Snow Precision} = 10.59\%$, $\text{Cloud Precision} = 70.31\%$. |
| **TEST-08** | `test_two_stage_isolation_contract` | CLI / Engine | `EVAL-01`, `D-09` | Executes Stage 1 (`tune_and_calibrate`), then Stage 2 (`evaluate_locked_test`). Asserts Stage 1 outputs valid `calibration_parameters.json` and Stage 2 evaluates test set without modifying calibration parameters. |
| **TEST-09** | `test_brownfield_asset_preservation` | File Integrity | Brownfield Rule | Verifies cryptographic SHA256 hashes of `scratch/phase6_4/checkpoints_b/best_model.pt` (`df11f37...`) and `scratch/phase7/human_review_v2_frozen.csv` (`f63e0bc...`). Asserts cryptographic match. |

---

## 3. Scientific Integrity & Data Provenance Rules

- **Zero Test Set Peeking:** Zero locked-test samples may be accessed during threshold tuning or temperature calibration. Tuning occurs strictly on `supervised_val` (157 samples) and is locked in `calibration_parameters.json` before test inference.
- **Single-Shot Evaluation Contract:** The 156 locked test samples are evaluated in a single, uniterated pass. Manual threshold adjustments are flagged as `EXPLORATORY_POST_HOC_ABLATION_UNLOCKED`.
- **No Evaluation of Nonexistent Checkpoints:** Because Phase 7's `LabelSufficiencyGate` correctly blocked six-class model training on the incomplete 197-sample split, Phase 8 strictly prohibits evaluating nonexistent Phase 7 checkpoints or fabricating synthetic model metrics. Comparative reporting is strictly conditional on actual trained checkpoints existing on disk.
- **Two-Tier Test Data Provenance Disclosure:**
  - *Tier 1 (Benchmark Verification Set):* The 156 patches from `gui_tasks_v2.csv` (`manali_aug26_composite.tif`) used to re-verify Phase 6.4 baseline metrics.
  - *Tier 2 (Untouched Generalization Holdouts):* Future satellite acquisitions reserved for subsequent project milestones to validate true out-of-domain generalization.
- **Brownfield Immutability:** Historical checkpoint `scratch/phase6_4/checkpoints_b/best_model.pt` (113,121,306 bytes) and frozen reviews remain read-only. Full six-class training is not launched.

---

## 4. Acceptance Criteria & Quality Gates

1. **Baseline Reproduction:** Historical Phase 6.4 metrics reproduced with exact parity on the 156-sample locked test split: $34.62\%$ accuracy, $0.1326$ macro-F1, $90.0\%$ snow recall, $10.59\%$ snow precision, $70.31\%$ cloud precision.
2. **Calibration Correctness:** Temperature scaling optimizes $T^*$ via NLL minimization; 15-bin ECE, MCE, and Brier scores calculated pre- and post-calibration.
3. **Threshold Infeasibility Handling:** `ThresholdTuner` cleanly flags infeasibility if Snow Precision $\ge 40\%$ and Recall $\ge 70\%$ cannot both be achieved on validation data, falling back to selection score optimization without forcing artificial thresholds.
4. **Publication Deliverables:** `scientific_evaluation_report.md`, `test_metrics.json`, `calibration_parameters.json`, and 3 figures in `alpine_explorer/reports/figures/` generated.
5. **Pass Rate:** 100% of tests in `tests/test_evaluator.py` and `tests/test_evaluator_components.py` pass.
6. **Zero Regression:** All existing 122 tests across the repository continue to pass.
