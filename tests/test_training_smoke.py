"""
Comprehensive Smoke Verification Suite for Phase 7 GPU Training Infrastructure.

Evaluates all 8 architectural criteria from 07-VALIDATION.md:
TEST-01: test_label_sufficiency_gate_rejection
TEST-02: test_label_sufficiency_gate_partial_pass
TEST-03: test_measured_warmup_sizer_peak_vram
TEST-04: test_trainer_forward_backward_step
TEST-05: test_checkpoint_manager_multi_save
TEST-06: test_checkpoint_manager_resume_state
TEST-07: test_experiment_tracker_artifacts
TEST-08: test_brownfield_asset_preservation
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Dict

import pytest
import torch
import torch.nn as nn
import yaml

from alpine_explorer.core.training_pipeline import (
    CheckpointManager,
    ExperimentTracker,
    InsufficientClassLabelsError,
    LabelSufficiencyGate,
    MeasuredWarmupSizer,
    Trainer,
    load_train_config,
    seed_all,
)


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


# ─────────────────────────────────────────────────────────────────────────────
# TEST-01: Label-Sufficiency Gate Strict Rejection (TRAIN-02, D-03)
# ─────────────────────────────────────────────────────────────────────────────

def test_label_sufficiency_gate_rejection(repo_root: Path):
    """
    TEST-01: Ingests real 197 supervised_train samples from dataset_splits_v2.json.
    Asserts InsufficientClassLabelsError is raised with missing classes
    ['forest', 'water', 'urban', 'cloud'] and sample counts for present classes.
    """
    splits_file = repo_root / "alpine_explorer" / "data" / "splits" / "dataset_splits_v2.json"
    gt_file = repo_root / "alpine_explorer" / "data" / "ground_truth" / "gold_standard_labels.json"

    assert splits_file.exists(), f"Missing split file: {splits_file}"
    assert gt_file.exists(), f"Missing ground truth file: {gt_file}"

    gate = LabelSufficiencyGate(min_samples_per_class=10, allow_partial_classes=False)
    counts = gate.inspect_split(
        splits_data=splits_file,
        split_name="supervised_train",
        ground_truth_data=gt_file,
    )

    # In 197 Munsyari Jan split: 185 snow_ice, 12 barren, 0 other classes
    assert counts.get("snow_ice", 0) == 185
    assert counts.get("barren", 0) == 12
    assert sum(counts.values()) == 197

    with pytest.raises(InsufficientClassLabelsError) as exc_info:
        gate.validate(counts)

    err = exc_info.value
    assert set(err.missing_classes) == {"forest", "water", "urban", "cloud"}
    assert err.min_samples_per_class == 10
    assert err.total_samples == 197
    assert err.class_counts == counts
    assert "Label-Sufficiency Gate Blocked Training" in str(err)


# ─────────────────────────────────────────────────────────────────────────────
# TEST-02: Label-Sufficiency Gate Partial Pass (TRAIN-02, D-03)
# ─────────────────────────────────────────────────────────────────────────────

def test_label_sufficiency_gate_partial_pass(repo_root: Path):
    """
    TEST-02: Evaluates sub-split with allow_partial_classes=True or
    required_classes=['snow_ice', 'barren'].
    Asserts validation passes cleanly and returns dictionary containing counts
    for snow_ice (185) and barren (12).
    """
    splits_file = repo_root / "alpine_explorer" / "data" / "splits" / "dataset_splits_v2.json"

    # Bypass via allow_partial_classes=True
    gate_partial = LabelSufficiencyGate(min_samples_per_class=10, allow_partial_classes=True)
    counts = gate_partial.inspect_split(splits_data=splits_file, split_name="supervised_train")

    summary = gate_partial.validate(counts)
    assert summary["valid"] is True
    assert summary["partial"] is True
    assert summary["present_classes"] == {"snow_ice": 185, "barren": 12}
    assert set(summary["missing_classes"]) == {"forest", "water", "urban", "cloud"}
    assert summary["total_samples"] == 197

    # Bypass via explicit required_classes restriction
    gate_restricted = LabelSufficiencyGate(
        min_samples_per_class=10,
        allow_partial_classes=False,
        required_classes=["snow_ice", "barren"],
    )
    summary_restricted = gate_restricted.validate(counts)
    assert summary_restricted["valid"] is True
    assert summary_restricted["partial"] is False
    assert len(summary_restricted["missing_classes"]) == 0
    assert summary_restricted["present_classes"] == {"snow_ice": 185, "barren": 12}


# ─────────────────────────────────────────────────────────────────────────────
# TEST-03: Measured CUDA Warmup Sizer Peak VRAM (TRAIN-01, D-06)
# ─────────────────────────────────────────────────────────────────────────────

def test_measured_warmup_sizer_peak_vram():
    """
    TEST-03: Executes measured warmup on CUDA (or CPU fallback).
    Verifies that candidate batch sizes (16, 8, 4) are tested through full
    forward + backward + optimizer steps and the selected batch size fits
    comfortably within the safety ceiling (< 3.5 GB VRAM).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sizer = MeasuredWarmupSizer(
        candidate_batch_sizes=[16, 8, 4],
        safety_threshold_gb=3.5,
        device=device,
    )

    # Lightweight CNN test model
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(16, 6),
    )

    results = sizer.select_optimal_batch_size(model=model, in_channels=3, patch_size=224)

    assert "selected_batch_size" in results
    assert results["selected_batch_size"] in [16, 8, 4]
    assert results["safety_threshold_gb"] == 3.5

    for bs in [16, 8, 4]:
        assert bs in results["candidate_results"]
        bs_stats = results["candidate_results"][bs]
        assert bs_stats["fits"] is True
        # Verify measured peak VRAM is well below 3,500 MB
        assert bs_stats["train_peak_mb"] < 3500.0


# ─────────────────────────────────────────────────────────────────────────────
# TEST-04: Trainer Forward / Backward Optimization Step (TRAIN-01, ARCH-03)
# ─────────────────────────────────────────────────────────────────────────────

def test_trainer_forward_backward_step(tmp_path: Path):
    """
    TEST-04: Runs 1 step of Trainer.train_step() on synthetic batch (2, 3, 224, 224).
    Verifies finite loss, unnormalized logits contract, non-zero gradient computation,
    AMP GradScaler integration, and parameter updates.
    """
    cfg = load_train_config(
        overrides={
            "data": {"allow_partial_classes": True},
            "training": {"batch_size": 2, "epochs": 1},
        }
    )

    trainer = Trainer(config=cfg, run_dir=tmp_path / "trainer_smoke")

    # Capture trainable parameter before step
    trainable_params = [p for p in trainer.model.parameters() if p.requires_grad]
    assert len(trainable_params) > 0, "Model must have trainable parameters"
    param_before = trainable_params[-1].detach().clone()

    synth_batch = {
        "pixel_values": torch.randn(2, 3, 224, 224),
        "labels": torch.tensor([1, 0]),
    }

    # Execute training step with zero_grad=True
    loss = trainer.train_step(synth_batch, zero_grad=True)

    # 1. Loss finite
    assert math.isfinite(loss), f"Loss must be finite, got {loss}"

    # 2. Raw unnormalized logits contract (ARCH-03: zero embedded softmax)
    assert trainer.last_logits is not None
    assert trainer.last_logits.shape == (2, 6)
    # Raw logits do not sum to 1.0
    sums = trainer.last_logits.sum(dim=-1)
    assert not torch.allclose(sums, torch.ones_like(sums)), "ARCH-03 violation: logits appear normalized"

    # 3. Non-zero gradient computation & clipping
    assert trainer.last_grad_norm > 0.0, "Gradient norm should be non-zero after backward"
    assert trainer.has_gradients is True, "Model should have computed gradients"

    # 4. Parameter update verification
    param_after = trainable_params[-1].detach()
    assert not torch.equal(param_before, param_after), "Weights must be updated after optimizer step"

    # 5. AMP Scaler verification
    assert trainer.scaler is not None


# ─────────────────────────────────────────────────────────────────────────────
# TEST-05: Checkpoint Manager Atomic Multi-Save (TRAIN-03, D-01)
# ─────────────────────────────────────────────────────────────────────────────

def test_checkpoint_manager_multi_save(tmp_path: Path):
    """
    TEST-05: Simulates 2 validation epochs where epoch 1 has higher Macro-F1
    and epoch 2 has higher Snow-F1. Verifies that best_macro_f1.pt, best_snow_f1.pt,
    and latest_checkpoint.pt are all created atomically without collisions.
    """
    ckpt_dir = tmp_path / "checkpoints_multi"
    cm = CheckpointManager(checkpoint_dir=ckpt_dir, save_top_k=3)

    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    # Epoch 1: High Macro-F1 (0.88), Low Snow-F1 (0.60)
    metrics_e1 = {"val_macro_f1": 0.88, "val_snow_f1": 0.60, "val_loss": 0.45}
    paths_e1 = cm.save_checkpoint(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        epoch=1,
        metrics=metrics_e1,
        is_best_macro=True,
        is_best_snow=False,
    )

    assert (ckpt_dir / "latest_checkpoint.pt").exists()
    assert (ckpt_dir / "best_macro_f1.pt").exists()
    assert not (ckpt_dir / "best_snow_f1.pt").exists()
    assert "latest" in paths_e1
    assert "best_macro" in paths_e1

    # Epoch 2: Low Macro-F1 (0.80), High Snow-F1 (0.95)
    metrics_e2 = {"val_macro_f1": 0.80, "val_snow_f1": 0.95, "val_loss": 0.38}
    paths_e2 = cm.save_checkpoint(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        epoch=2,
        metrics=metrics_e2,
        is_best_macro=False,
        is_best_snow=True,
    )

    assert (ckpt_dir / "latest_checkpoint.pt").exists()
    assert (ckpt_dir / "best_macro_f1.pt").exists()
    assert (ckpt_dir / "best_snow_f1.pt").exists()
    assert "latest" in paths_e2
    assert "best_snow" in paths_e2

    # Verify no temporary files remain
    assert len(list(ckpt_dir.glob("*.tmp"))) == 0


# ─────────────────────────────────────────────────────────────────────────────
# TEST-06: Checkpoint Manager State Resume Parity (TRAIN-03, D-01)
# ─────────────────────────────────────────────────────────────────────────────

def test_checkpoint_manager_resume_state(tmp_path: Path):
    """
    TEST-06: Saves checkpoint and reloads into a fresh model and optimizer.
    Verifies parameter weights, optimizer states, epoch number, and metrics match exactly.
    """
    ckpt_dir = tmp_path / "ckpts_resume"
    cm = CheckpointManager(checkpoint_dir=ckpt_dir)

    model_src = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 6))
    optim_src = torch.optim.Adam(model_src.parameters(), lr=1e-3)

    # Step original model
    x = torch.randn(4, 8)
    loss = model_src(x).sum()
    loss.backward()
    optim_src.step()

    metrics = {"val_macro_f1": 0.912, "val_snow_f1": 0.954}
    cm.save_checkpoint(model=model_src, optimizer=optim_src, epoch=5, metrics=metrics)

    # Instantiate fresh model
    model_dst = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 6))
    optim_dst = torch.optim.Adam(model_dst.parameters(), lr=1e-3)

    assert not torch.equal(model_src[0].weight, model_dst[0].weight)

    meta = cm.load_checkpoint(
        checkpoint_path=ckpt_dir / "latest_checkpoint.pt",
        model=model_dst,
        optimizer=optim_dst,
    )

    assert meta["epoch"] == 5
    assert meta["metrics"]["val_macro_f1"] == 0.912
    assert meta["metrics"]["val_snow_f1"] == 0.954

    # Verify exact parameter equality
    for p_src, p_dst in zip(model_src.parameters(), model_dst.parameters()):
        assert torch.equal(p_src, p_dst)


# ─────────────────────────────────────────────────────────────────────────────
# TEST-07: Experiment Tracker Telemetry Artifacts (TRAIN-01, D-09)
# ─────────────────────────────────────────────────────────────────────────────

def test_experiment_tracker_artifacts(tmp_path: Path):
    """
    TEST-07: Logs 3 synthetic epochs through ExperimentTracker.
    Verifies that train_config_resolved.yaml, metrics.jsonl, training_history.csv,
    and training_curve.png are valid, non-empty files with correct headers.
    """
    run_dir = tmp_path / "run_telemetry"
    cfg = load_train_config()
    tracker = ExperimentTracker(run_dir=run_dir, config=cfg)

    # 1. Config file check
    resolved_cfg = run_dir / "train_config_resolved.yaml"
    assert resolved_cfg.exists()
    with open(resolved_cfg, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
        assert loaded["model"]["num_classes"] == 6

    # 2. Log 3 epochs
    for epoch in range(1, 4):
        tracker.log_epoch(
            epoch=epoch,
            train_metrics={"loss": 0.6 - 0.1 * epoch, "acc": 65.0 + 5.0 * epoch},
            val_metrics={
                "loss": 0.55 - 0.08 * epoch,
                "acc": 68.0 + 4.0 * epoch,
                "macro_f1": 0.60 + 0.06 * epoch,
                "snow_f1": 0.70 + 0.07 * epoch,
                "snow_recall": 0.75 + 0.05 * epoch,
            },
            peak_vram_mb=650.0 + 10.0 * epoch,
        )

    # 3. JSONL verification
    jsonl_file = run_dir / "metrics.jsonl"
    assert jsonl_file.exists()
    with open(jsonl_file, "r", encoding="utf-8") as f:
        lines = [json.loads(line.strip()) for line in f if line.strip()]
    assert len(lines) == 3
    assert lines[0]["epoch"] == 1
    assert lines[2]["epoch"] == 3
    assert lines[2]["val_macro_f1"] == pytest.approx(0.78, abs=1e-3)

    # 4. CSV verification
    csv_file = run_dir / "training_history.csv"
    assert csv_file.exists()
    with open(csv_file, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 4  # Header + 3 epochs
    assert rows[0] == ExperimentTracker.CSV_HEADER
    assert int(rows[1][0]) == 1
    assert int(rows[3][0]) == 3

    # 5. Convergence plot verification
    plot_file = tracker.plot_convergence("training_curve.png")
    assert plot_file is not None
    assert plot_file.exists()
    assert plot_file.stat().st_size > 1000

    with open(plot_file, "rb") as f:
        header = f.read(8)
    assert header == b"\x89PNG\r\n\x1a\n"

    tracker.close()


# ─────────────────────────────────────────────────────────────────────────────
# TEST-08: Brownfield Asset Immutability (Brownfield Rule)
# ─────────────────────────────────────────────────────────────────────────────

def test_brownfield_asset_preservation(repo_root: Path):
    """
    TEST-08: Cryptographic SHA256 integrity verification ensuring that historical
    Phase 6.4 baseline model and frozen human review v2 benchmark remain 100%
    byte-unmodified.
    """
    def compute_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    # 1. Historical Phase 6.4 baseline model checkpoint
    ckpt_b = repo_root / "alpine_explorer" / "scratch" / "phase6_4" / "checkpoints_b" / "best_model.pt"
    assert ckpt_b.exists(), f"Historical checkpoint not found at {ckpt_b}"
    assert ckpt_b.stat().st_size == 113_121_306
    assert compute_sha256(ckpt_b) == "df11f37a7e3622730a06ebf49655a219cc4f29e6ce61c3a84e3626583d97b4b3"

    # 2. Frozen human review v2 benchmark
    frozen_csv = repo_root / "alpine_explorer" / "scratch" / "phase7" / "human_review_v2_frozen.csv"
    assert frozen_csv.exists(), f"Frozen review file not found at {frozen_csv}"
    assert compute_sha256(frozen_csv) == "f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf"
