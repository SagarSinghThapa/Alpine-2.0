"""
Unit test suite for Phase 7 Wave 1 GPU training components.

Verifies:
1. Training configuration loading, defaults, validation, and overrides.
2. LabelSufficiencyGate strict rejection of incomplete splits and partial pass mode.
3. MeasuredWarmupSizer empirical forward/backward/step profiling and memory tracking.
4. CheckpointManager decoupled atomic multi-checkpoint persistence (macro, snow, latest).
5. CheckpointManager state reload parity across models, optimizers, and scalers.
6. ExperimentTracker 100% local artifact generation (YAML, JSONL, CSV, and PNG).
7. Strict cryptographic immutability of brownfield historical assets.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Dict

import pytest
import torch
import torch.nn as nn
import yaml

from alpine_explorer.core.training_pipeline import (
    CheckpointManager,
    ExperimentTracker,
    HardwareConfig,
    InsufficientClassLabelsError,
    LabelSufficiencyGate,
    MeasuredWarmupSizer,
    ModelConfig,
    TrainConfig,
    TrainingConfig,
    load_train_config,
    seed_all,
)


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


# ─────────────────────────────────────────────────────────────────────────────
# 1. Config Loading & Defaults
# ─────────────────────────────────────────────────────────────────────────────

def test_config_loading_and_defaults(repo_root: Path):
    """
    Verify load_train_config populates all default hyperparameters from train_config.yaml,
    validates data types with Pydantic, and handles recursive overrides correctly.
    """
    config_path = repo_root / "alpine_explorer" / "configs" / "train_config.yaml"
    cfg = load_train_config(config_path=config_path)

    # Model defaults
    assert cfg.model.backbone_name == "microsoft/swin-tiny-patch4-window7-224"
    assert cfg.model.num_classes == 6
    assert cfg.model.in_channels == 3
    assert cfg.model.frozen_stages == 2
    assert cfg.model.head_dim == 256
    assert cfg.model.dropout_p == 0.3
    assert cfg.model.gradient_checkpointing is False
    assert cfg.model.enable_ridge_override is False

    # Training defaults
    assert cfg.training.epochs == 20
    assert cfg.training.batch_size == 16
    assert cfg.training.accum_steps == 1
    assert cfg.training.learning_rate_head == 1e-4
    assert cfg.training.learning_rate_backbone == 1e-5
    assert cfg.training.weight_decay == 0.01
    assert cfg.training.max_grad_norm == 1.0
    assert cfg.training.amp_enabled is True
    assert cfg.training.seed == 42

    # Hardware & loss defaults
    assert cfg.hardware.target_device == "cuda"
    assert cfg.hardware.vram_safety_threshold_gb == 3.5
    assert cfg.hardware.candidate_batch_sizes == [16, 8, 4]
    assert cfg.loss.type == "focal"
    assert cfg.loss.gamma == 2.0
    assert cfg.loss.class_weights == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    # Verify seed_all
    seed_all(42)

    # Verify overrides
    overrides = {
        "training": {"epochs": 50, "batch_size": 8},
        "model": {"dropout_p": 0.5, "frozen_stages": 1},
    }
    cfg_overridden = load_train_config(config_path=config_path, overrides=overrides)
    assert cfg_overridden.training.epochs == 50
    assert cfg_overridden.training.batch_size == 8
    assert cfg_overridden.model.dropout_p == 0.5
    assert cfg_overridden.model.frozen_stages == 1
    assert cfg_overridden.training.seed == 42


# ─────────────────────────────────────────────────────────────────────────────
# 2. Label Sufficiency Gate Rejection
# ─────────────────────────────────────────────────────────────────────────────

def test_label_sufficiency_gate_rejection(repo_root: Path):
    """
    Verify real 197-sample Munsyari Jan training split raises InsufficientClassLabelsError
    with missing classes ['forest', 'water', 'urban', 'cloud'] and accurate sample counts.
    """
    splits_file = repo_root / "alpine_explorer" / "data" / "splits" / "dataset_splits_v2.json"
    gt_file = repo_root / "alpine_explorer" / "data" / "ground_truth" / "gold_standard_labels.json"

    assert splits_file.exists()
    assert gt_file.exists()

    gate = LabelSufficiencyGate(min_samples_per_class=10, allow_partial_classes=False)
    counts = gate.inspect_split(splits_data=splits_file, split_name="supervised_train", ground_truth_data=gt_file)

    # Empirical dataset split counts: 185 snow_ice, 12 barren, 0 other classes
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
# 3. Label Sufficiency Gate Partial Pass
# ─────────────────────────────────────────────────────────────────────────────

def test_label_sufficiency_gate_partial_pass(repo_root: Path):
    """
    Verify split passes when allow_partial_classes=True or when required_classes
    matches the present classes ['snow_ice', 'barren'].
    """
    splits_file = repo_root / "alpine_explorer" / "data" / "splits" / "dataset_splits_v2.json"
    gate_partial = LabelSufficiencyGate(min_samples_per_class=10, allow_partial_classes=True)
    counts = gate_partial.inspect_split(splits_data=splits_file, split_name="supervised_train")

    summary = gate_partial.validate(counts)
    assert summary["valid"] is True
    assert summary["partial"] is True
    assert set(summary["missing_classes"]) == {"forest", "water", "urban", "cloud"}
    assert summary["present_classes"] == {"snow_ice": 185, "barren": 12}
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


# ─────────────────────────────────────────────────────────────────────────────
# 4. Measured Warmup Sizer Execution
# ─────────────────────────────────────────────────────────────────────────────

def test_measured_warmup_sizer_execution():
    """
    Verify MeasuredWarmupSizer executes synthetic forward, backward, and optimizer updates
    without throwing exceptions and returns peak memory allocations for candidate batch sizes.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sizer = MeasuredWarmupSizer(
        candidate_batch_sizes=[16, 8, 4],
        safety_threshold_gb=3.5,
        device=device,
    )

    # Lightweight convolutional model with 6 classes for fast testing
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(16, 6),
    )

    # Capture initial weights to verify non-destructive profiling
    initial_weights = model[4].weight.detach().cpu().clone()

    results = sizer.select_optimal_batch_size(model=model, in_channels=3, patch_size=224)

    assert "selected_batch_size" in results
    assert results["selected_batch_size"] in [16, 8, 4]
    assert results["device"] == device

    for bs in [16, 8, 4]:
        assert bs in results["candidate_results"]
        bs_res = results["candidate_results"][bs]
        assert bs_res["fits"] is True
        assert "forward_peak_mb" in bs_res
        assert "train_peak_mb" in bs_res
        if device == "cuda":
            assert bs_res["train_peak_mb"] > 0.0

    # Ensure model weights remain identical after profiling
    restored_weights = model[4].weight.detach().cpu()
    assert torch.equal(initial_weights, restored_weights)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Checkpoint Manager Atomic Multi-Save
# ─────────────────────────────────────────────────────────────────────────────

def test_checkpoint_manager_atomic_multi_save(tmp_path: Path):
    """
    Verify CheckpointManager saves all 3 files (best_macro_f1.pt, best_snow_f1.pt, latest_checkpoint.pt)
    atomically without file corruption or collisions.
    """
    checkpoint_dir = tmp_path / "checkpoints"
    cm = CheckpointManager(checkpoint_dir=checkpoint_dir, save_top_k=3)

    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    # Epoch 1: High Macro-F1, low Snow-F1
    metrics_e1 = {"val_macro_f1": 0.88, "val_snow_f1": 0.65, "val_loss": 0.40}
    paths_e1 = cm.save_checkpoint(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        epoch=1,
        metrics=metrics_e1,
        is_best_macro=True,
        is_best_snow=False,
    )

    assert (checkpoint_dir / "latest_checkpoint.pt").exists()
    assert (checkpoint_dir / "best_macro_f1.pt").exists()
    assert not (checkpoint_dir / "best_snow_f1.pt").exists()
    assert "latest" in paths_e1
    assert "best_macro" in paths_e1

    # Epoch 2: Low Macro-F1, high Snow-F1
    metrics_e2 = {"val_macro_f1": 0.82, "val_snow_f1": 0.94, "val_loss": 0.35}
    paths_e2 = cm.save_checkpoint(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        epoch=2,
        metrics=metrics_e2,
        is_best_macro=False,
        is_best_snow=True,
    )

    assert (checkpoint_dir / "latest_checkpoint.pt").exists()
    assert (checkpoint_dir / "best_macro_f1.pt").exists()
    assert (checkpoint_dir / "best_snow_f1.pt").exists()
    assert "latest" in paths_e2
    assert "best_snow" in paths_e2

    # Verify no temporary files remain
    tmp_files = list(checkpoint_dir.glob("*.tmp"))
    assert len(tmp_files) == 0

    # Verify safety guard against modifying historical checkpoint path
    with pytest.raises(ValueError, match="permanently read-only"):
        CheckpointManager(checkpoint_dir="alpine_explorer/scratch/phase6_4/checkpoints_b")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Checkpoint Manager State Reload Parity
# ─────────────────────────────────────────────────────────────────────────────

def test_checkpoint_manager_state_reload_parity(tmp_path: Path):
    """
    Verify saving a checkpoint and reloading it into a fresh model restores all
    parameter tensors with exact mathematical parity (torch.equal).
    """
    checkpoint_dir = tmp_path / "ckpts_parity"
    cm = CheckpointManager(checkpoint_dir=checkpoint_dir)

    # Create original model and alter weights via optimization step
    model_orig = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 6))
    optimizer_orig = torch.optim.Adam(model_orig.parameters(), lr=1e-3)

    x = torch.randn(4, 8)
    loss = model_orig(x).sum()
    loss.backward()
    optimizer_orig.step()

    metrics = {"val_macro_f1": 0.895, "val_snow_f1": 0.932}
    cm.save_checkpoint(model=model_orig, optimizer=optimizer_orig, epoch=7, metrics=metrics)

    # Fresh uninitialized model
    model_new = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 6))
    optimizer_new = torch.optim.Adam(model_new.parameters(), lr=1e-3)

    # Parameters should differ before load
    assert not torch.equal(model_orig[0].weight, model_new[0].weight)

    # Restore from checkpoint
    metadata = cm.load_checkpoint(
        checkpoint_path=checkpoint_dir / "latest_checkpoint.pt",
        model=model_new,
        optimizer=optimizer_new,
    )

    assert metadata["epoch"] == 7
    assert metadata["metrics"]["val_macro_f1"] == 0.895
    assert metadata["metrics"]["val_snow_f1"] == 0.932

    # Verify 100% parameter equality across all modules
    for p_orig, p_new in zip(model_orig.parameters(), model_new.parameters()):
        assert torch.equal(p_orig, p_new)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Experiment Tracker Artifact Generation
# ─────────────────────────────────────────────────────────────────────────────

def test_experiment_tracker_artifact_generation(tmp_path: Path):
    """
    Log 3 epochs through ExperimentTracker; verify train_config_resolved.yaml,
    metrics.jsonl, training_history.csv, and training_curve.png are valid, non-empty files.
    """
    run_dir = tmp_path / "run_telemetry"
    cfg = load_train_config()
    tracker = ExperimentTracker(run_dir=run_dir, config=cfg)

    # 1. Config file check
    resolved_config = run_dir / "train_config_resolved.yaml"
    assert resolved_config.exists()
    with open(resolved_config, "r", encoding="utf-8") as f:
        loaded_cfg = yaml.safe_load(f)
        assert loaded_cfg["model"]["num_classes"] == 6

    # 2. Log 3 epochs
    for epoch in range(1, 4):
        tracker.log_epoch(
            epoch=epoch,
            train_metrics={"loss": 0.5 - 0.1 * epoch, "acc": 70.0 + 5.0 * epoch},
            val_metrics={
                "loss": 0.45 - 0.08 * epoch,
                "acc": 72.0 + 4.0 * epoch,
                "macro_f1": 0.65 + 0.05 * epoch,
                "snow_f1": 0.75 + 0.06 * epoch,
                "snow_recall": 0.80 + 0.04 * epoch,
            },
            peak_vram_mb=620.0 + 5.0 * epoch,
        )

    # 3. JSONL verification
    jsonl_file = run_dir / "metrics.jsonl"
    assert jsonl_file.exists()
    with open(jsonl_file, "r", encoding="utf-8") as f:
        lines = [json.loads(line.strip()) for line in f if line.strip()]
    assert len(lines) == 3
    assert lines[0]["epoch"] == 1
    assert lines[2]["epoch"] == 3
    assert lines[2]["val_macro_f1"] == pytest.approx(0.80, abs=1e-3)

    # 4. CSV verification
    csv_file = run_dir / "training_history.csv"
    assert csv_file.exists()
    with open(csv_file, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
    assert len(reader) == 4  # Header + 3 epochs
    assert reader[0] == ExperimentTracker.CSV_HEADER
    assert int(reader[1][0]) == 1
    assert int(reader[3][0]) == 3

    # 5. Convergence plot verification
    plot_file = tracker.plot_convergence("training_curve.png")
    assert plot_file is not None
    assert plot_file.exists()
    assert plot_file.stat().st_size > 1000

    # Verify PNG magic header
    with open(plot_file, "rb") as f:
        header = f.read(8)
    assert header == b"\x89PNG\r\n\x1a\n"

    tracker.close()


# ─────────────────────────────────────────────────────────────────────────────
# 8. Brownfield Asset Immutability
# ─────────────────────────────────────────────────────────────────────────────

def test_brownfield_asset_immutability(repo_root: Path):
    """
    Cryptographic SHA256 integrity test ensuring historical Phase 6.4 baseline model
    and frozen human review v2 benchmark remain 100% byte-unmodified.
    """
    def compute_file_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    # 1. Historical Phase 6.4 baseline model checkpoint
    ckpt_b = repo_root / "alpine_explorer" / "scratch" / "phase6_4" / "checkpoints_b" / "best_model.pt"
    assert ckpt_b.exists(), f"Missing historical checkpoint at {ckpt_b}"
    assert ckpt_b.stat().st_size == 113_121_306
    assert compute_file_sha256(ckpt_b) == "df11f37a7e3622730a06ebf49655a219cc4f29e6ce61c3a84e3626583d97b4b3"

    # 2. Frozen human review v2 benchmark
    frozen_csv = repo_root / "alpine_explorer" / "scratch" / "phase7" / "human_review_v2_frozen.csv"
    assert frozen_csv.exists(), f"Missing frozen review file at {frozen_csv}"
    assert compute_file_sha256(frozen_csv) == "f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf"
