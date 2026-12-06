"""
Comprehensive Validation Test Suite for Phase 8.

Verifies all 9 requirements (TEST-01 to TEST-09) from 08-VALIDATION.md:
- TEST-01: test_threshold_tuner_feasible (EVAL-01, D-01)
- TEST-02: test_threshold_tuner_infeasible_fallback (EVAL-01, D-01)
- TEST-03: test_threshold_tuner_anti_collapse (EVAL-01, D-01)
- TEST-04: test_temperature_scaling_nll_minimization (EVAL-02, D-03)
- TEST-05: test_ece_mce_brier_analytical_parity (EVAL-02, D-03)
- TEST-06: test_checkpoint_loading_strict_false (EVAL-03, D-05)
- TEST-07: test_baseline_reproduction_smoke (EVAL-03, D-05)
- TEST-08: test_two_stage_isolation_contract (EVAL-01, D-09)
- TEST-09: test_brownfield_asset_preservation (Brownfield Mandate, D-11)
"""

import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn

from alpine_explorer.config import TERRAIN_CLASSES
from alpine_explorer.core.scientific_evaluator import (
    ThresholdTuner,
    ThresholdTuningResult,
    TemperatureScaler,
    CalibrationMetrics,
    ScientificEvaluator,
    EvaluationReporter,
)


# ─────────────────────────────────────────────────────────────────────────────
# TEST-01: Feasible Threshold Tuning
# ─────────────────────────────────────────────────────────────────────────────
def test_threshold_tuner_feasible():
    """
    TEST-01 (EVAL-01, D-01): Verifies tau* selection when target constraints
    (Precision >= 40%, Recall >= 70%) are met on validation data.
    """
    N = 20
    # 4 snow (class 1), 8 forest (class 0), 8 cloud (class 5)
    y = np.array([1, 1, 1, 1] + [0] * 8 + [5] * 8)
    probs = np.zeros((N, 6))

    # 4 snow samples: 3 have snow prob 0.45, 1 has 0.20
    probs[:4, 1] = np.array([0.45, 0.45, 0.45, 0.20])
    probs[:4, 0] = 1.0 - probs[:4, 1]

    # 8 forest samples
    probs[4:12, 0] = 0.80
    probs[4:12, 1] = 0.05
    probs[4:12, 2] = 0.15

    # 8 cloud samples: 2 have snow prob 0.45, 6 have snow prob 0.44
    probs[12:14, 5] = 0.55
    probs[12:14, 1] = 0.45
    probs[14:20, 5] = 0.56
    probs[14:20, 1] = 0.44

    tuner = ThresholdTuner(target_precision=0.40, target_recall=0.70)
    result = tuner.tune(probs, y)

    assert result.target_constraints_met is True
    assert result.infeasibility_flag is False
    assert result.fallback_applied is False
    assert abs(result.optimal_snow_threshold - 0.45) < 1e-4
    assert result.validation_snow_recall >= 0.70
    assert result.validation_snow_precision >= 0.40


# ─────────────────────────────────────────────────────────────────────────────
# TEST-02: Infeasible Fallback Threshold Tuning
# ─────────────────────────────────────────────────────────────────────────────
def test_threshold_tuner_infeasible_fallback():
    """
    TEST-02 (EVAL-01, D-01): Verifies that when constraints cannot be satisfied,
    infeasibility_flag is set to True, target_constraints_met is False, fallback_applied is True,
    and selection falls back to unconstrained selection score (Macro-F1 + 1.5 * Snow-F1).
    """
    N = 40
    y = np.array([1, 1] + [0] * 20 + [5] * 18)
    probs = np.zeros((N, 6))

    # 2 true snow samples have snow prob 0.85
    probs[:2, 1] = 0.85
    probs[:2, 0] = 0.15

    # 6 false positive samples from forest and cloud that ALSO have snow prob 0.85
    probs[2:8, 1] = 0.85
    probs[2:8, 0] = 0.15

    probs[8:22, 0] = 0.90
    probs[8:22, 1] = 0.05
    probs[8:22, 2] = 0.05

    probs[22:40, 5] = 0.90
    probs[22:40, 1] = 0.05
    probs[22:40, 4] = 0.05

    tuner = ThresholdTuner(target_precision=0.40, target_recall=0.70)
    result = tuner.tune(probs, y)

    assert result.target_constraints_met is False
    assert result.infeasibility_flag is True
    assert result.fallback_applied is True
    assert result.optimal_snow_threshold > 0.0

    non_collapsed = [r for r in result.sweep_summary if not r["is_collapsed"]]
    max_score = max(r["selection_score"] for r in non_collapsed)
    selected_record = next(r for r in non_collapsed if abs(r["threshold"] - result.optimal_snow_threshold) < 1e-4)
    assert abs(selected_record["selection_score"] - max_score) < 1e-4


# ─────────────────────────────────────────────────────────────────────────────
# TEST-03: Anti-Collapse Guard
# ─────────────────────────────────────────────────────────────────────────────
def test_threshold_tuner_anti_collapse():
    """
    TEST-03 (EVAL-01, D-01): Verifies anti-collapse guard rejects candidates that predict
    > 50% majority class when true prevalence is < 20%.
    """
    N = 100
    y = np.array([1] * 5 + [0] * 95)
    probs = np.zeros((N, 6))

    # 60 samples have snow prob 0.35 (so for tau <= 0.35, 60% of predictions are snow)
    probs[:60, 1] = 0.35
    probs[:60, 0] = 0.65

    probs[60:, 0] = 0.95
    probs[60:, 1] = 0.05

    tuner = ThresholdTuner(min_threshold=0.10, max_threshold=0.90, step=0.05)
    result = tuner.tune(probs, y)

    for record in result.sweep_summary:
        if record["threshold"] <= 0.35:
            assert record["is_collapsed"] is True
            assert record["is_feasible"] is False

    assert result.optimal_snow_threshold > 0.35


# ─────────────────────────────────────────────────────────────────────────────
# TEST-04: Temperature Scaling NLL Minimization
# ─────────────────────────────────────────────────────────────────────────────
def test_temperature_scaling_nll_minimization():
    """
    TEST-04 (EVAL-02, D-03): Verifies temperature scaler finds T* > 1.0 on overconfident
    synthetic logits and strictly reduces Negative Log-Likelihood (NLL).
    """
    np.random.seed(42)
    N = 100
    labels = np.array([0] * 80 + [1] * 20)
    logits = np.zeros((N, 2))
    logits[:, 0] = 10.0
    logits[:, 1] = 0.0

    scaler = TemperatureScaler(num_bins=15)
    metrics = scaler.fit(logits, labels)

    assert metrics.optimal_temperature > 1.0
    assert metrics.calibrated_nll < metrics.uncalibrated_nll
    assert abs(scaler.optimal_temperature - metrics.optimal_temperature) < 1e-6

    cal_probs = scaler.calibrate_logits(logits)
    assert np.allclose(cal_probs.sum(axis=1), 1.0)
    uncal_probs = scaler.calibrate_logits(logits, temperature=1.0)
    assert np.mean(np.max(cal_probs, axis=1)) < np.mean(np.max(uncal_probs, axis=1))


# ─────────────────────────────────────────────────────────────────────────────
# TEST-05: ECE, MCE, and Brier Analytical Parity
# ─────────────────────────────────────────────────────────────────────────────
def test_ece_mce_brier_analytical_parity():
    """
    TEST-05 (EVAL-02, D-03): Handcrafted 4-sample probability matrix with analytically
    precalculated 15-bin ECE, MCE, and Brier score.
    """
    probs = np.array([
        [0.85, 0.15],
        [0.85, 0.15],
        [0.10, 0.90],
        [0.45, 0.55],
    ])
    labels = np.array([0, 1, 1, 0])

    scaler = TemperatureScaler(num_bins=15)
    ece, mce, bin_dict = scaler.compute_ece_mce(probs, labels)
    brier = scaler.compute_brier_score(probs, labels)

    expected_ece = 0.3375
    expected_mce = 0.55
    expected_brier = 0.52875

    assert abs(ece - expected_ece) < 1e-6, f"ECE {ece} != {expected_ece}"
    assert abs(mce - expected_mce) < 1e-6, f"MCE {mce} != {expected_mce}"
    assert abs(brier - expected_brier) < 1e-6, f"Brier {brier} != {expected_brier}"


# ─────────────────────────────────────────────────────────────────────────────
# TEST-06: Historical Checkpoint Loading with strict=False
# ─────────────────────────────────────────────────────────────────────────────
def test_checkpoint_loading_strict_false():
    """
    TEST-06 (EVAL-03, D-05): Verifies that ScientificEvaluator loads historical
    best_model.pt with strict=False without raising missing key exceptions for newly
    added Phase 6 adapter and Sobel buffers.
    """
    ckpt_path = "alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt"
    assert os.path.exists(ckpt_path), f"Checkpoint not found at {ckpt_path}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    evaluator = ScientificEvaluator(device=device)
    model = evaluator.load_model_checkpoint(ckpt_path)

    assert isinstance(model, nn.Module)
    assert model.training is False


# ─────────────────────────────────────────────────────────────────────────────
# TEST-07: Historical Baseline Reproduction Parity
# ─────────────────────────────────────────────────────────────────────────────
def test_baseline_reproduction_smoke():
    """
    TEST-07 (EVAL-03, D-05): Evaluates historical best_model.pt on the 156-sample
    locked test split with tau* = 0.34 and asserts exact numerical parity with
    historical Phase 6.4 baseline metrics:
      - Overall Accuracy = 34.62% (+-0.1%)
      - Macro-F1 = 0.1326 (+-0.001)
      - Snow Recall = 90.00%
      - Snow Precision = 10.59%
      - Cloud Precision = 70.31%
      - 74 cloud false positives classified as snow
    """
    ckpt_path = "alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt"
    splits_path = "alpine_explorer/data/splits/dataset_splits_v2.json"
    gt_path = "alpine_explorer/data/ground_truth/gold_standard_labels.json"

    assert os.path.exists(ckpt_path)
    assert os.path.exists(splits_path)
    assert os.path.exists(gt_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    evaluator = ScientificEvaluator(device=device)
    model = evaluator.load_model_checkpoint(ckpt_path)

    metrics = evaluator.evaluate_split(
        split_name="locked_test",
        splits_path=splits_path,
        ground_truth_path=gt_path,
        model=model,
        threshold=0.34,
        temperature=1.0,
        batch_size=16,
    )

    assert metrics["total_samples"] == 156
    assert abs(metrics["overall_accuracy"] - 0.3462) < 0.001, f"Accuracy {metrics['overall_accuracy']} != 0.3462"
    assert abs(metrics["macro_f1"] - 0.1326) < 0.001, f"Macro-F1 {metrics['macro_f1']} != 0.1326"
    assert abs(metrics["snow_recall"] - 0.9000) < 0.001, f"Snow Recall {metrics['snow_recall']} != 0.9000"
    assert abs(metrics["snow_precision"] - 0.1059) < 0.001, f"Snow Precision {metrics['snow_precision']} != 0.1059"
    assert abs(metrics["cloud_precision"] - 0.7031) < 0.001, f"Cloud Precision {metrics['cloud_precision']} != 0.7031"
    # In Phase 6.4, 85/156 (54.5%) predictions in snow due to 74 cloud false positives
    # caused is_collapsed to be True in locked_test_results.json
    assert metrics["is_collapsed"] is True

    cm = np.array(metrics["confusion_matrix"])
    cloud_idx = TERRAIN_CLASSES.index("cloud")
    snow_idx = TERRAIN_CLASSES.index("snow_ice")
    assert cm[cloud_idx, snow_idx] == 74, f"Cloud FP as snow: {cm[cloud_idx, snow_idx]} != 74"


# ─────────────────────────────────────────────────────────────────────────────
# TEST-08: Two-Stage Isolation Contract
# ─────────────────────────────────────────────────────────────────────────────
def test_two_stage_isolation_contract(tmp_path):
    """
    TEST-08 (EVAL-01, D-09): Executes Stage 1 (tune_and_calibrate) on validation data only,
    producing locked parameters. Then executes Stage 2 (evaluate_locked_test) on locked test
    data, asserting parameter isolation (locked parameters remain unchanged).
    """
    ckpt_path = "alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt"
    splits_path = "alpine_explorer/data/splits/dataset_splits_v2.json"
    gt_path = "alpine_explorer/data/ground_truth/gold_standard_labels.json"
    param_file = tmp_path / "calibration_parameters.json"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    evaluator = ScientificEvaluator(device=device)
    model = evaluator.load_model_checkpoint(ckpt_path)

    # Stage 1: Validation-only extraction and tuning
    val_logits, val_labels, _ = evaluator.extract_split_logits_and_labels("val", splits_path, gt_path, model)
    scaler = TemperatureScaler(num_bins=15)
    calib_metrics = scaler.fit(val_logits, val_labels)
    cal_probs = scaler.calibrate_logits(val_logits, temperature=calib_metrics.optimal_temperature)

    tuner = ThresholdTuner(target_precision=0.40, target_recall=0.70)
    tuning_result = tuner.tune(cal_probs, val_labels)

    tuner.save_parameters(
        tuning_result,
        param_file,
        extra_metadata={
            "optimal_temperature": calib_metrics.optimal_temperature,
            "calibrated_ece": calib_metrics.calibrated_ece,
        },
    )

    assert param_file.exists()
    with open(param_file, "r", encoding="utf-8") as f:
        locked_params_before = json.load(f)

    # Stage 2: Locked test single-shot evaluation using locked parameters
    locked_tau = float(locked_params_before["optimal_snow_threshold"])
    locked_temp = float(locked_params_before["optimal_temperature"])

    test_metrics = evaluator.evaluate_split(
        split_name="locked_test",
        splits_path=splits_path,
        ground_truth_path=gt_path,
        model=model,
        threshold=locked_tau,
        temperature=locked_temp,
    )

    assert test_metrics["total_samples"] == 156

    # Verify calibration parameters file was NOT modified by test evaluation
    with open(param_file, "r", encoding="utf-8") as f:
        locked_params_after = json.load(f)

    assert locked_params_before == locked_params_after


# ─────────────────────────────────────────────────────────────────────────────
# TEST-09: Brownfield Asset Immutability Preservation
# ─────────────────────────────────────────────────────────────────────────────
def test_brownfield_asset_preservation():
    """
    TEST-09 (Brownfield Preservation, D-11): Cryptographic verification that
    historical assets (Phase 6.4 best_model.pt and Phase 7 frozen review CSV)
    remain permanently untouched.
    """
    def compute_sha256(filepath: str) -> str:
        h = hashlib.sha256()
        with open(filepath, "rb") as f:
            while chunk := f.read(8192 * 1024):
                h.update(chunk)
        return h.hexdigest()

    ckpt_path = "alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt"
    frozen_csv_path = "alpine_explorer/scratch/phase7/human_review_v2_frozen.csv"

    assert os.path.exists(ckpt_path), f"Checkpoint not found: {ckpt_path}"
    assert os.path.exists(frozen_csv_path), f"Frozen CSV not found: {frozen_csv_path}"

    expected_ckpt_sha = "df11f37a7e3622730a06ebf49655a219cc4f29e6ce61c3a84e3626583d97b4b3"
    expected_csv_sha = "f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf"

    actual_ckpt_sha = compute_sha256(ckpt_path)
    actual_csv_sha = compute_sha256(frozen_csv_path)

    assert actual_ckpt_sha == expected_ckpt_sha, f"best_model.pt SHA256 altered: {actual_ckpt_sha}"
    assert actual_csv_sha == expected_csv_sha, f"human_review_v2_frozen.csv SHA256 altered: {actual_csv_sha}"
