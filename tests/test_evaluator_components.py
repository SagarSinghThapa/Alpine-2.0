"""
Unit tests for ThresholdTuner and TemperatureScaler components.

Verifies:
1. test_threshold_tuner_feasible (TEST-01)
2. test_threshold_tuner_infeasible_fallback (TEST-02)
3. test_threshold_tuner_anti_collapse (TEST-03)
4. test_temperature_scaling_nll_minimization (TEST-04)
5. test_ece_mce_brier_analytical_parity (TEST-05)
6. test_calibration_parameters_serialization (TEST-06)
"""

import json
from pathlib import Path
import numpy as np
import pytest

from alpine_explorer.core.scientific_evaluator import (
    ThresholdTuner,
    ThresholdTuningResult,
    TemperatureScaler,
    CalibrationMetrics,
)


def test_threshold_tuner_feasible():
    """
    TEST-01: Verifies tau* selection when target constraints (Precision >= 40%, Recall >= 70%)
    are met on validation data.
    """
    N = 20
    # 4 snow (class 1), 8 forest (class 0), 8 cloud (class 5)
    # Snow true prevalence = 4/20 = 20%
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


def test_threshold_tuner_infeasible_fallback():
    """
    TEST-02: Verifies that when constraints cannot be satisfied (e.g. max snow precision <= 25%),
    infeasibility_flag is set to True, target_constraints_met is False, fallback_applied is True,
    and selection falls back to unconstrained selection score (Macro-F1 + 1.5 * Snow-F1).
    """
    N = 40
    # 2 true snow samples (index 1), 38 non-snow (e.g. 20 forest (0), 18 cloud (5))
    y = np.array([1, 1] + [0] * 20 + [5] * 18)
    probs = np.zeros((N, 6))

    # 2 true snow samples have snow prob 0.85
    probs[:2, 1] = 0.85
    probs[:2, 0] = 0.15

    # 6 false positive samples from forest and cloud that ALSO have snow prob 0.85
    # (So at any tau <= 0.85, TP=2, FP>=6 -> Prec = 2/8 = 25% <= 25% < 40%)
    probs[2:8, 1] = 0.85
    probs[2:8, 0] = 0.15

    # Remaining non-snow have very low snow prob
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

    # Confirm maximum selection score was selected from non-collapsed candidates
    non_collapsed = [r for r in result.sweep_summary if not r["is_collapsed"]]
    max_score = max(r["selection_score"] for r in non_collapsed)
    selected_record = next(r for r in non_collapsed if abs(r["threshold"] - result.optimal_snow_threshold) < 1e-4)
    assert abs(selected_record["selection_score"] - max_score) < 1e-4


def test_threshold_tuner_anti_collapse():
    """
    TEST-03: Verifies anti-collapse guard rejects candidates that predict > 50% majority class
    when true prevalence is < 20%.
    """
    N = 100
    # True prevalence: 5 snow (5%), 95 forest (95%)
    y = np.array([1] * 5 + [0] * 95)
    probs = np.zeros((N, 6))

    # 60 samples have snow prob 0.35 (so for tau <= 0.35, 60% of predictions are snow!)
    probs[:60, 1] = 0.35
    probs[:60, 0] = 0.65

    # 40 samples have snow prob 0.05
    probs[60:, 0] = 0.95
    probs[60:, 1] = 0.05

    tuner = ThresholdTuner(min_threshold=0.10, max_threshold=0.90, step=0.05)
    result = tuner.tune(probs, y)

    # For any tau <= 0.35, snow is predicted for 60 samples (60% > 50%), while true prevalence is 5% < 20%
    # These must all be marked is_collapsed = True and NOT selected as optimal
    for record in result.sweep_summary:
        if record["threshold"] <= 0.35:
            assert record["is_collapsed"] is True
            assert record["is_feasible"] is False

    assert result.optimal_snow_threshold > 0.35


def test_temperature_scaling_nll_minimization():
    """
    TEST-04: Verifies temperature scaler finds T* > 1.0 on overconfident synthetic logits
    and strictly reduces Negative Log-Likelihood (NLL).
    """
    np.random.seed(42)
    N = 100
    # 80 class 0, 20 class 1
    labels = np.array([0] * 80 + [1] * 20)
    # Model is overconfident: assigns large logit 10.0 to class 0
    logits = np.zeros((N, 2))
    logits[:, 0] = 10.0
    logits[:, 1] = 0.0

    scaler = TemperatureScaler(num_bins=15)
    metrics = scaler.fit(logits, labels)

    assert metrics.optimal_temperature > 1.0
    assert metrics.calibrated_nll < metrics.uncalibrated_nll
    assert abs(scaler.optimal_temperature - metrics.optimal_temperature) < 1e-6

    # Verify calibrate_logits uses optimal temperature
    cal_probs = scaler.calibrate_logits(logits)
    assert np.allclose(cal_probs.sum(axis=1), 1.0)
    # Since T* > 1.0, maximum confidence should be lower than uncalibrated confidence
    uncal_probs = scaler.calibrate_logits(logits, temperature=1.0)
    assert np.mean(np.max(cal_probs, axis=1)) < np.mean(np.max(uncal_probs, axis=1))


def test_ece_mce_brier_analytical_parity():
    """
    TEST-05: Handcrafted 4-sample probability matrix with analytically precalculated
    15-bin ECE, MCE, and Brier score. Asserts calculated metrics match analytical values
    within 10^-6 tolerance.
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


def test_calibration_parameters_serialization(tmp_path):
    """
    TEST-06: Verifies saving calibration parameters to JSON and reloading preserves
    numerical parity of T* and tau*.
    """
    probs = np.array([[0.2, 0.8], [0.7, 0.3]])
    labels = np.array([1, 0])
    logits = np.array([[1.0, 4.0], [3.0, 1.0]])

    tuner = ThresholdTuner(snow_idx=1)
    tuning_res = tuner.tune(probs, labels)

    scaler = TemperatureScaler(num_bins=15)
    calib_metrics = scaler.fit(logits, labels)

    param_file = tmp_path / "calibration_parameters.json"
    tuner.save_parameters(
        tuning_result=tuning_res,
        filepath=param_file,
        extra_metadata={
            "optimal_temperature": calib_metrics.optimal_temperature,
            "calibrated_ece": calib_metrics.calibrated_ece,
            "calibrated_brier": calib_metrics.calibrated_brier,
        },
    )

    assert param_file.exists()
    with open(param_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "optimal_snow_threshold" in data
    assert "optimal_temperature" in data
    assert "target_constraints_met" in data
    assert "infeasibility_flag" in data
    assert abs(data["optimal_snow_threshold"] - tuning_res.optimal_snow_threshold) < 1e-6
    assert abs(data["optimal_temperature"] - calib_metrics.optimal_temperature) < 1e-6
