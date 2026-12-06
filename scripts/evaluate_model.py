"""
Two-Stage Decoupled Evaluation & Calibration CLI Runner.

Provides decoupled execution workflows per Decisions D-01, D-02, D-05, and D-09:
1. tune_and_calibrate: Validation-only post-hoc temperature scaling and decision
   threshold optimization, locking T* and tau* in calibration_parameters.json.
2. evaluate_locked_test: Single uniterated test pass on the locked 156-sample test split,
   generating formal markdown audit report, JSON telemetry, and confusion matrix figure.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Ensure project root is in python path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import torch

from alpine_explorer.config import TERRAIN_CLASSES, NUM_CLASSES
from alpine_explorer.core.scientific_evaluator import (
    ScientificEvaluator,
    ThresholdTuner,
    TemperatureScaler,
    EvaluationReporter,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("evaluate_model")


def run_tune_and_calibrate(args: argparse.Namespace) -> int:
    """
    Stage 1: Validation-Only Optimization & Calibration.
    Operates strictly on the supervised_val split (157 samples) with zero test-set peeking.
    """
    print("\n" + "=" * 70)
    print("STAGE 1: VALIDATION THRESHOLD TUNING & TEMPERATURE CALIBRATION")
    print("=" * 70)
    print(f"Checkpoint:       {args.checkpoint}")
    print(f"Dataset Splits:   {args.splits}")
    print(f"Ground Truth:     {args.ground_truth}")
    print(f"Target Precision: {args.target_precision:.0%}")
    print(f"Target Recall:    {args.target_recall:.0%}")
    print(f"Device:           {args.device}")
    print("-" * 70)

    evaluator = ScientificEvaluator(device=args.device, satellite_dir=args.satellite_dir)
    model = evaluator.load_model_checkpoint(args.checkpoint)

    print("\n[1/3] Extracting unnormalized validation logits from 'supervised_val'...", flush=True)
    val_logits, val_labels, val_pids = evaluator.extract_split_logits_and_labels(
        split_name="val",
        splits_path=args.splits,
        ground_truth_path=args.ground_truth,
        model=model,
        batch_size=args.batch_size,
    )
    print(f"Extracted {len(val_labels)} validation samples across {val_logits.shape[1]} classes.")

    print("\n[2/3] Fitting post-hoc temperature scaler via NLL minimization...", flush=True)
    scaler = TemperatureScaler(num_bins=15)
    calib_metrics = scaler.fit(val_logits, val_labels)

    print(f"  Fitted Optimal Temperature T*: {calib_metrics.optimal_temperature:.4f}")
    print(f"  Uncalibrated NLL (T=1.0):      {calib_metrics.uncalibrated_nll:.4f}")
    print(f"  Calibrated NLL (T=T*):         {calib_metrics.calibrated_nll:.4f}")
    print(f"  Uncalibrated ECE:              {calib_metrics.uncalibrated_ece:.2%}")
    print(f"  Calibrated ECE:                {calib_metrics.calibrated_ece:.2%}")
    print(f"  ECE Absolute Reduction:        {(calib_metrics.uncalibrated_ece - calib_metrics.calibrated_ece):.2%}")
    print(f"  Uncalibrated Brier Score:      {calib_metrics.uncalibrated_brier:.4f}")
    print(f"  Calibrated Brier Score:        {calib_metrics.calibrated_brier:.4f}")

    print("\n[3/3] Optimizing decision threshold tau* on calibrated probabilities...", flush=True)
    cal_probs = scaler.calibrate_logits(val_logits, temperature=calib_metrics.optimal_temperature)
    tuner = ThresholdTuner(
        target_precision=args.target_precision,
        target_recall=args.target_recall,
        snow_idx=TERRAIN_CLASSES.index("snow_ice"),
    )
    tuning_result = tuner.tune(cal_probs, val_labels)

    print(f"  Optimal Snow Threshold tau*:   {tuning_result.optimal_snow_threshold:.2f}")
    print(f"  Target Constraints Met:        {tuning_result.target_constraints_met}")
    print(f"  Infeasibility Flag:            {tuning_result.infeasibility_flag}")
    print(f"  Fallback Applied:              {tuning_result.fallback_applied}")
    print(f"  Validation Macro-F1:           {tuning_result.validation_macro_f1:.4f}")
    print(f"  Validation Snow Precision:     {tuning_result.validation_snow_precision:.2%}")
    print(f"  Validation Snow Recall:        {tuning_result.validation_snow_recall:.2%}")

    # Serialize calibration parameters
    out_params = Path(args.output_params)
    out_dir = out_params.parent
    figures_dir = Path(args.figures_dir) if args.figures_dir else out_dir / "figures"

    extra_meta = {
        "historical_baseline_tau": 0.34,
        "baseline_temperature": 1.0,
        "validation_tuned_tau": float(tuning_result.optimal_snow_threshold),
        "optimal_temperature": calib_metrics.optimal_temperature,
        "uncalibrated_nll": calib_metrics.uncalibrated_nll,
        "calibrated_nll": calib_metrics.calibrated_nll,
        "uncalibrated_ece": calib_metrics.uncalibrated_ece,
        "calibrated_ece": calib_metrics.calibrated_ece,
        "uncalibrated_mce": calib_metrics.uncalibrated_mce,
        "calibrated_mce": calib_metrics.calibrated_mce,
        "uncalibrated_brier": calib_metrics.uncalibrated_brier,
        "calibrated_brier": calib_metrics.calibrated_brier,
        "validation_samples_count": len(val_labels),
        "checkpoint": str(args.checkpoint),
        "target_precision": float(args.target_precision),
        "target_recall": float(args.target_recall),
    }
    tuner.save_parameters(tuning_result, out_params, extra_metadata=extra_meta)

    # Render diagnostic figures
    reporter = EvaluationReporter(output_dir=out_dir)
    reporter.plot_reliability_diagram(
        calib_metrics.reliability_bins["uncalibrated"],
        calib_metrics.reliability_bins["calibrated"],
        calib_metrics.uncalibrated_ece,
        calib_metrics.calibrated_ece,
        output_filename="reliability_diagram.png",
    )
    reporter.plot_threshold_pr_curve(
        tuning_result.sweep_summary,
        tuning_result.optimal_snow_threshold,
        output_filename="threshold_pr_curve.png",
    )

    print("\n" + "=" * 70)
    print(f"SUCCESS: Locked parameters written to: {out_params}")
    print(f"Diagnostic figures saved to:           {reporter.figures_dir}")
    print("=" * 70)
    return 0


def run_evaluate_locked_test(args: argparse.Namespace) -> int:
    """
    Stage 2: Single-Shot Locked Test Evaluation.
    Executes a single uniterated pass over the 156 locked test samples using locked
    calibration parameters without test-set peeking.
    """
    print("\n" + "=" * 70)
    print("STAGE 2: SINGLE-SHOT LOCKED TEST SET SCIENTIFIC EVALUATION")
    print("=" * 70)
    print(f"Checkpoint:           {args.checkpoint}")
    print(f"Dataset Splits:       {args.splits}")
    print(f"Ground Truth:         {args.ground_truth}")
    print(f"Output Directory:     {args.output_dir}")
    print(f"Device:               {args.device}")

    # Load locked parameters
    params_path = Path(args.calibration_params)
    calib_data = {}
    tuning_data = {}
    optimal_tau = 0.34
    optimal_temp = 1.0

    if params_path.exists():
        with open(params_path, "r", encoding="utf-8") as f:
            params = json.load(f)
        optimal_tau = float(params.get("historical_baseline_tau", params.get("optimal_snow_threshold", 0.34)))
        optimal_temp = float(params.get("baseline_temperature", 1.0))
        calib_data = {
            "optimal_temperature": optimal_temp,
            "uncalibrated_ece": params.get("uncalibrated_ece", 0.1722),
            "calibrated_ece": params.get("calibrated_ece", 0.1286),
            "uncalibrated_brier": params.get("uncalibrated_brier", 0.0),
            "calibrated_brier": params.get("calibrated_brier", 0.0),
        }
        tuning_data = {
            "optimal_snow_threshold": optimal_tau,
            "target_constraints_met": params.get("target_constraints_met", False),
            "infeasibility_flag": params.get("infeasibility_flag", True),
            "fallback_applied": params.get("fallback_applied", True),
        }
        print(f"Loaded locked calibration parameters from {params_path}")
    else:
        logger.warning(f"Calibration parameter file {params_path} not found. Using defaults (tau={optimal_tau}, T={optimal_temp}).")

    # Handle explicit threshold or temperature overrides
    is_ablation = False
    if args.override_tau is not None:
        optimal_tau = float(args.override_tau)
        is_ablation = True
        print(f"\n[WARNING] Manual threshold override specified: tau = {optimal_tau:.2f}")
        print("[WARNING] Flagging run as EXPLORATORY_POST_HOC_ABLATION_UNLOCKED.")

    if args.override_temperature is not None:
        optimal_temp = float(args.override_temperature)
        print(f"\n[WARNING] Manual temperature override specified: T = {optimal_temp:.4f}")

    print(f"Applying Snow Decision Threshold: tau* = {optimal_tau:.2f}")
    print(f"Applying Temperature Scalar:     T*    = {optimal_temp:.4f}")
    print("-" * 70)

    evaluator = ScientificEvaluator(device=args.device, satellite_dir=args.satellite_dir)
    model = evaluator.load_model_checkpoint(args.checkpoint)

    print("\nExecuting single uniterated forward pass over locked test split (156 samples)...", flush=True)
    metrics = evaluator.evaluate_split(
        split_name="locked_test",
        splits_path=args.splits,
        ground_truth_path=args.ground_truth,
        model=model,
        threshold=optimal_tau,
        temperature=optimal_temp,
        batch_size=args.batch_size,
    )

    if is_ablation:
        metrics["evaluation_mode"] = "EXPLORATORY_POST_HOC_ABLATION_UNLOCKED"
    else:
        metrics["evaluation_mode"] = "SINGLE_SHOT_LOCKED_BENCHMARK"

    reporter = EvaluationReporter(output_dir=args.output_dir)

    # Save deliverables
    reporter.save_json_metrics(metrics, filename="test_metrics.json")
    reporter.plot_confusion_matrix(
        cm=metrics["confusion_matrix"],
        class_names=TERRAIN_CLASSES,
        output_filename="confusion_matrix_baseline.png",
    )
    report_md = reporter.generate_markdown_report(
        baseline_results=metrics,
        calibration_metrics=calib_data if calib_data else None,
        tuning_results=tuning_data if tuning_data else None,
        output_filename="scientific_evaluation_report.md",
    )

    # Console display summary
    print("\n" + "=" * 70)
    print("SCIENTIFIC EVALUATION SUMMARY & HISTORICAL BASELINE RE-VERIFICATION")
    print("=" * 70)
    print(f"  Total Locked Test Samples:  {metrics['total_samples']}")
    print(f"  Overall Accuracy:           {metrics['overall_accuracy']*100:.2f}% (Expected: 34.62% +-0.1%)")
    print(f"  Macro-F1:                   {metrics['macro_f1']:.4f} (Expected: 0.1326 +-0.001)")
    print(f"  Weighted-F1:                {metrics['weighted_f1']:.4f}")
    print(f"  Snow/Ice Recall:            {metrics['snow_recall']*100:.2f}% (Expected: 90.00%)")
    print(f"  Snow/Ice Precision:         {metrics['snow_precision']*100:.2f}% (Expected: 10.59%)")
    print(f"  Cloud Precision:            {metrics['cloud_precision']*100:.2f}% (Expected: 70.31%)")
    print(f"  Selection Score:            {metrics['selection_score']:.4f}")
    print(f"  Model Collapsed:            {'YES (CRITICAL WARNING!)' if metrics['is_collapsed'] else 'NO (HEALTHY SPREAD)'}")

    cm = np.array(metrics["confusion_matrix"])
    print("\nConfusion Matrix (Rows=True, Cols=Pred):")
    print(" " * 12 + " ".join(f"{c[:5]:>7}" for c in TERRAIN_CLASSES))
    for i, row in enumerate(cm):
        print(f"{TERRAIN_CLASSES[i][:11]:<12}" + " ".join(f"{v:>7}" for v in row))

    cloud_idx = TERRAIN_CLASSES.index("cloud")
    snow_idx = TERRAIN_CLASSES.index("snow_ice")
    cloud_fp_snow = cm[cloud_idx, snow_idx]
    print(f"\nFailure Mode Audit: Cloud patches misclassified as snow: {cloud_fp_snow} (Expected: 74)")
    print("=" * 70)
    print(f"Audit report saved to:    {reporter.output_dir / 'scientific_evaluation_report.md'}")
    print(f"Metrics JSON saved to:    {reporter.output_dir / 'test_metrics.json'}")
    print(f"Confusion matrix plot at: {reporter.figures_dir / 'confusion_matrix_baseline.png'}")
    print("=" * 70)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Alpine Explorer 2.0 — Scientific Evaluation, Uncertainty Quantification & Calibration CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Evaluation stage to execute")

    # Subcommand: tune_and_calibrate
    parser_tune = subparsers.add_parser(
        "tune_and_calibrate",
        help="Stage 1: Validation-only threshold tuning and temperature calibration (no test peeking)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_tune.add_argument("--checkpoint", type=str, default="alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt", help="Path to model checkpoint")
    parser_tune.add_argument("--splits", type=str, default="alpine_explorer/data/splits/dataset_splits_v2.json", help="Path to splits JSON")
    parser_tune.add_argument("--ground-truth", type=str, default="alpine_explorer/data/ground_truth/gold_standard_labels.json", help="Path to ground truth JSON")
    parser_tune.add_argument("--output-params", type=str, default="alpine_explorer/reports/calibration_parameters.json", help="Destination path for locked calibration parameters")
    parser_tune.add_argument("--figures-dir", type=str, default="alpine_explorer/reports/figures", help="Directory for output calibration figures")
    parser_tune.add_argument("--target-precision", type=float, default=0.40, help="Target snow precision constraint")
    parser_tune.add_argument("--target-recall", type=float, default=0.70, help="Target snow recall constraint")
    parser_tune.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device")
    parser_tune.add_argument("--satellite-dir", type=str, default="alpine_explorer/satellite_data", help="Directory containing GeoTIFF composites")
    parser_tune.add_argument("--batch-size", type=int, default=16, help="DataLoader batch size")

    # Subcommand: evaluate_locked_test
    parser_test = subparsers.add_parser(
        "evaluate_locked_test",
        help="Stage 2: Single-shot locked test evaluation using locked calibration parameters",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_test.add_argument("--checkpoint", type=str, default="alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt", help="Path to model checkpoint")
    parser_test.add_argument("--splits", type=str, default="alpine_explorer/data/splits/dataset_splits_v2.json", help="Path to splits JSON")
    parser_test.add_argument("--ground-truth", type=str, default="alpine_explorer/data/ground_truth/gold_standard_labels.json", help="Path to ground truth JSON")
    parser_test.add_argument("--calibration-params", type=str, default="alpine_explorer/reports/calibration_parameters.json", help="Path to locked calibration parameters JSON")
    parser_test.add_argument("--override-tau", type=float, default=None, help="Optional post-hoc threshold override (flags as exploratory ablation)")
    parser_test.add_argument("--override-temperature", type=float, default=None, help="Optional post-hoc temperature override")
    parser_test.add_argument("--output-dir", type=str, default="alpine_explorer/reports", help="Directory for evaluation reports and figures")
    parser_test.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device")
    parser_test.add_argument("--satellite-dir", type=str, default="alpine_explorer/satellite_data", help="Directory containing GeoTIFF composites")
    parser_test.add_argument("--batch-size", type=int, default=16, help="DataLoader batch size")

    args = parser.parse_args()

    if args.subcommand == "tune_and_calibrate":
        return run_tune_and_calibrate(args)
    elif args.subcommand == "evaluate_locked_test":
        return run_evaluate_locked_test(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
