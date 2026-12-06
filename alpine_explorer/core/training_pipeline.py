"""
Foundational GPU Training Infrastructure for Alpine Explorer 2.0.

Provides strongly typed configuration schema, scientific label-sufficiency gates,
empirical measured warmup VRAM profiling, decoupled atomic checkpointing, and
fully local experiment telemetry tracking.
"""

from __future__ import annotations

import copy
import csv
from datetime import datetime, timezone
import gc
import json
import logging
import os
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Ensure alpine_explorer package root is on sys.path
_pkg_root = str(Path(__file__).resolve().parent.parent)
if _pkg_root not in sys.path:
    sys.path.insert(0, _pkg_root)

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
import torch
import torch.nn as nn
import yaml

from alpine_explorer.core.ground_truth_manager import CanonicalClass

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Pydantic Configuration Models (Task 1)
# ─────────────────────────────────────────────────────────────────────────────

class ModelConfig(BaseModel):
    """Configuration for Swin-Tiny backbone, classifier head, and routing."""
    model_config = ConfigDict(extra="allow")

    backbone_name: str = "microsoft/swin-tiny-patch4-window7-224"
    num_classes: int = 6
    in_channels: int = 3
    frozen_stages: int = 2
    head_dim: int = 256
    dropout_p: float = 0.3
    gradient_checkpointing: bool = False
    enable_ridge_override: bool = False
    enable_dem: bool = False
    enable_month: bool = False


class TrainingConfig(BaseModel):
    """Hyperparameters and execution parameters for model optimization."""
    model_config = ConfigDict(extra="allow")

    epochs: int = 20
    batch_size: int = 16
    accum_steps: int = 1
    learning_rate_head: float = 1e-4
    learning_rate_backbone: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    amp_enabled: bool = True
    seed: int = 42


class HardwareConfig(BaseModel):
    """Hardware target, VRAM safety thresholds, and worker configuration."""
    model_config = ConfigDict(extra="allow")

    target_device: str = "cuda"
    vram_safety_threshold_gb: float = 3.5
    candidate_batch_sizes: List[int] = Field(default_factory=lambda: [16, 8, 4])
    num_workers: int = 0


class LossConfig(BaseModel):
    """Loss formulation, focusing parameter, and hard negative penalty."""
    model_config = ConfigDict(extra="allow")

    type: str = "focal"
    gamma: float = 2.0
    class_weights: List[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    auto_class_weights: bool = False
    hnm_penalty: float = 5.0
    edge_boost: float = 1.5


class DataConfig(BaseModel):
    """Dataset split paths, class sample thresholds, and evaluation boundaries."""
    model_config = ConfigDict(extra="allow")

    splits_path: str = "alpine_explorer/data/splits/dataset_splits_v2.json"
    ground_truth_path: Optional[str] = "alpine_explorer/data/ground_truth/gold_standard_labels.json"
    min_samples_per_class: int = 10
    allow_partial_classes: bool = False


class LoggingConfig(BaseModel):
    """Run artifact directory, checkpoint retention, and telemetry options."""
    model_config = ConfigDict(extra="allow")

    output_dir: str = "alpine_explorer/runs"
    save_top_k: int = 3
    use_tensorboard: bool = False
    plot_convergence: bool = True


class TrainConfig(BaseModel):
    """Root configuration schema for Alpine Explorer 2.0 GPU training."""
    model_config = ConfigDict(extra="allow")

    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def _deep_merge_dict(target: Dict[str, Any], source: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge source dictionary into target dictionary."""
    for key, value in source.items():
        if isinstance(value, dict) and key in target and isinstance(target[key], dict):
            _deep_merge_dict(target[key], value)
        else:
            target[key] = value
    return target


def load_train_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> TrainConfig:
    """
    Load, parse, and validate training configuration from YAML.
    
    Parameters
    ----------
    config_path : Optional[Union[str, Path]]
        Path to YAML configuration file. If None, resolves default train_config.yaml.
    overrides : Optional[Dict[str, Any]]
        Optional dictionary of hyperparameter overrides applied recursively.
        
    Returns
    -------
    TrainConfig
        Validated Pydantic configuration instance.
    """
    raw_data: Dict[str, Any] = {}

    if config_path is None:
        # Search candidate paths
        candidate_paths = [
            Path("alpine_explorer/configs/train_config.yaml"),
            Path(__file__).resolve().parent.parent / "configs" / "train_config.yaml",
            Path(__file__).resolve().parent / "train_config.yaml",
        ]
        for candidate in candidate_paths:
            if candidate.exists():
                config_path = candidate
                break

    if config_path is not None:
        p = Path(config_path)
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
                if isinstance(loaded, dict):
                    raw_data = loaded

    if overrides:
        _deep_merge_dict(raw_data, overrides)

    return TrainConfig(**raw_data)


def seed_all(seed: int = 42) -> None:
    """
    Lock random seeds across Python random, NumPy, PyTorch CPU/CUDA, and cuDNN.
    Enforces deterministic algorithm execution for scientific reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────────────────────────────────────
# 2. Label Sufficiency Gate (Task 2)
# ─────────────────────────────────────────────────────────────────────────────

class InsufficientClassLabelsError(RuntimeError):
    """
    Raised when target dataset split lacks verified representation for all
    required classes, preventing degenerate or collapsed multi-class optimization.
    """
    def __init__(
        self,
        missing_classes: Sequence[str],
        class_counts: Dict[str, int],
        min_samples_per_class: int = 10,
        total_samples: int = 0,
        message: Optional[str] = None,
    ) -> None:
        self.missing_classes = list(missing_classes)
        self.class_counts = class_counts
        self.min_samples_per_class = min_samples_per_class
        self.total_samples = total_samples or sum(class_counts.values())

        if message is None:
            message = (
                f"Label-Sufficiency Gate Blocked Training: Total verified samples: {self.total_samples}. "
                f"Present classes: {self.class_counts}. Missing classes: {self.missing_classes}. "
                f"Minimum required threshold: >= {self.min_samples_per_class} verified samples per class. "
                "Training a 6-class neural classifier on an incomplete split guarantees catastrophic "
                "model collapse or degenerate optimization. Training label sufficiency must be resolved "
                "across all canonical classes before full multi-class training can begin."
            )
        super().__init__(message)


class LabelSufficiencyGate:
    """
    Pre-flight scientific safety gate inspecting dataset split representation.
    Guarantees that all required landcover classes are adequately represented before training.
    """
    def __init__(
        self,
        min_samples_per_class: int = 10,
        allow_partial_classes: bool = False,
        required_classes: Optional[List[str]] = None,
    ) -> None:
        self.min_samples_per_class = min_samples_per_class
        self.allow_partial_classes = allow_partial_classes
        if required_classes is None:
            self.required_classes = [c.value for c in CanonicalClass]
        else:
            self.required_classes = list(required_classes)

    def inspect_split(
        self,
        splits_data: Union[Dict[str, Any], str, Path],
        split_name: str = "supervised_train",
        ground_truth_data: Optional[Union[Dict[str, Any], List[Dict[str, Any]], str, Path]] = None,
    ) -> Dict[str, int]:
        """
        Analyze class distribution in target split by cross-referencing split patch IDs
        with ground-truth observation records.
        """
        # If splits_data is already a precomputed counts dictionary: {class_name: count}
        if isinstance(splits_data, dict) and all(isinstance(v, int) for v in splits_data.values()):
            return dict(splits_data)

        # 1. Load split manifest
        if isinstance(splits_data, (str, Path)):
            with open(splits_data, "r", encoding="utf-8") as f:
                split_manifest = json.load(f)
        else:
            split_manifest = splits_data

        # Resolve target patch IDs from split manifest
        patch_ids: set[str] = set()
        if "supervised_splits" in split_manifest:
            sup_splits = split_manifest["supervised_splits"]
            split_key_map = {
                "supervised_train": "train",
                "train": "train",
                "supervised_val": "val",
                "val": "val",
                "locked_test": "locked_test",
                "excluded_ambiguous": "excluded_ambiguous",
            }
            key = split_key_map.get(split_name, split_name)
            patch_ids = set(sup_splits.get(key, []))
        elif split_name in split_manifest and isinstance(split_manifest[split_name], list):
            patch_ids = set(split_manifest[split_name])

        # 2. Resolve ground truth records
        records: List[Dict[str, Any]] = []
        if ground_truth_data is None:
            candidate_gt_paths = [
                Path("alpine_explorer/data/ground_truth/gold_standard_labels.json"),
                Path(__file__).resolve().parent.parent / "data" / "ground_truth" / "gold_standard_labels.json",
            ]
            for candidate in candidate_gt_paths:
                if candidate.exists():
                    with open(candidate, "r", encoding="utf-8") as f:
                        records = json.load(f)
                    break
        elif isinstance(ground_truth_data, (str, Path)):
            with open(ground_truth_data, "r", encoding="utf-8") as f:
                records = json.load(f)
        elif isinstance(ground_truth_data, list):
            records = ground_truth_data
        elif isinstance(ground_truth_data, dict):
            if "records" in ground_truth_data and isinstance(ground_truth_data["records"], list):
                records = ground_truth_data["records"]
            else:
                # Dict mapping patch_id -> label or record
                counts: Dict[str, int] = {}
                for pid, val in ground_truth_data.items():
                    if not patch_ids or pid in patch_ids:
                        lbl = val.get("canonical_label") if isinstance(val, dict) else str(val)
                        if lbl:
                            counts[lbl] = counts.get(lbl, 0) + 1
                return counts

        # 3. Tally counts for patches in target split
        counts: Dict[str, int] = {}
        for rec in records:
            pid = rec.get("patch_id")
            if pid in patch_ids:
                lbl = rec.get("canonical_label")
                if lbl:
                    counts[lbl] = counts.get(lbl, 0) + 1

        return counts

    def validate(self, class_counts: Dict[str, int]) -> Dict[str, Any]:
        """
        Validate class representation against threshold.
        Raises InsufficientClassLabelsError when criteria are not satisfied.
        """
        missing_classes = [
            c for c in self.required_classes
            if class_counts.get(c, 0) < self.min_samples_per_class
        ]
        present_classes = {
            c: count for c, count in class_counts.items()
            if count >= self.min_samples_per_class
        }
        total_samples = sum(class_counts.values())

        if missing_classes and not self.allow_partial_classes:
            raise InsufficientClassLabelsError(
                missing_classes=missing_classes,
                class_counts=class_counts,
                min_samples_per_class=self.min_samples_per_class,
                total_samples=total_samples,
            )

        return {
            "valid": True,
            "partial": bool(missing_classes),
            "present_classes": present_classes,
            "missing_classes": missing_classes,
            "class_counts": class_counts,
            "total_samples": total_samples,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Measured Warmup Sizer (Task 2)
# ─────────────────────────────────────────────────────────────────────────────

class MeasuredWarmupSizer:
    """
    Empirical GPU memory profiler.
    Tests candidate batch sizes via complete forward, backward, and optimizer updates
    under mixed precision (FP16 AMP) to verify that peak VRAM fits within safety thresholds.
    """
    def __init__(
        self,
        candidate_batch_sizes: Optional[List[int]] = None,
        safety_threshold_gb: float = 3.5,
        device: str = "cuda",
    ) -> None:
        self.candidate_batch_sizes = candidate_batch_sizes or [16, 8, 4]
        self.safety_threshold_gb = safety_threshold_gb
        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested for MeasuredWarmupSizer but unavailable. Falling back to CPU.")
            self.device = "cpu"
        else:
            self.device = device

    def profile_batch_size(
        self,
        model: nn.Module,
        batch_size: int,
        in_channels: int = 3,
        patch_size: int = 224,
    ) -> Tuple[bool, float, float]:
        """
        Profile peak allocated memory for a given batch size during full optimization step.
        
        Returns
        -------
        Tuple[bool, float, float]
            (fits, forward_peak_mb, train_peak_mb)
        """
        is_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        dev = torch.device(self.device)

        # Preserve original training mode and state dict to prevent parameter corruption
        was_training = model.training
        orig_device = next(model.parameters()).device if list(model.parameters()) else torch.device("cpu")
        state_backup = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model = model.to(dev)
        model.train()

        # Infer number of target classes
        num_classes = getattr(model, "num_classes", 6)

        try:
            # 1. Synthetic dummy inputs & targets
            x = torch.randn(batch_size, in_channels, patch_size, patch_size, device=dev)
            y = torch.randint(0, num_classes, (batch_size,), device=dev)

            # Temporary optimizer & loss function for profiling
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            if not trainable_params:
                trainable_params = list(model.parameters())
            optimizer = torch.optim.AdamW(trainable_params, lr=1e-4)
            criterion = nn.CrossEntropyLoss()
            scaler = torch.amp.GradScaler("cuda", enabled=is_cuda) if is_cuda else None

            if is_cuda:
                torch.cuda.reset_peak_memory_stats(dev)

            # 2. Forward pass under AMP
            with torch.amp.autocast(device_type="cuda" if is_cuda else "cpu", enabled=is_cuda):
                out = model(x)
                logits = out[0] if isinstance(out, tuple) else out
                loss = criterion(logits, y)

            forward_peak_mb = (torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if is_cuda else 0.0

            # 3. Backward pass
            if scaler is not None and is_cuda:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            train_peak_mb = (torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if is_cuda else 0.0

            # 4. Optimizer update step
            if scaler is not None and is_cuda:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if is_cuda:
                train_peak_mb = max(train_peak_mb, torch.cuda.max_memory_allocated(dev) / (1024 * 1024))

            fits = (train_peak_mb <= self.safety_threshold_gb * 1024) if is_cuda else True

            # Cleanup synthetic tensors
            del x, y, out, logits, loss, optimizer, criterion, scaler

            return fits, forward_peak_mb, train_peak_mb

        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower():
                logger.warning("CUDA OOM encountered during batch size %d profiling: %s", batch_size, e)
                gc.collect()
                if is_cuda:
                    torch.cuda.empty_cache()
                return False, 0.0, 0.0
            raise
        finally:
            # Restore model to original weights, device, and train/eval mode
            model.load_state_dict(state_backup)
            model.to(orig_device)
            model.train(was_training)

    def select_optimal_batch_size(
        self,
        model: nn.Module,
        in_channels: int = 3,
        patch_size: int = 224,
    ) -> Dict[str, Any]:
        """
        Evaluate candidate batch sizes in descending order and select the largest
        batch size fitting safely within safety_threshold_gb.
        """
        candidate_results: Dict[int, Dict[str, Any]] = {}
        selected_batch_size: Optional[int] = None

        # Test in descending order (e.g. 16 -> 8 -> 4)
        for bs in sorted(self.candidate_batch_sizes, reverse=True):
            fits, fwd_mb, train_mb = self.profile_batch_size(
                model=model,
                batch_size=bs,
                in_channels=in_channels,
                patch_size=patch_size,
            )
            candidate_results[bs] = {
                "fits": fits,
                "forward_peak_mb": round(fwd_mb, 2),
                "train_peak_mb": round(train_mb, 2),
            }
            if fits and selected_batch_size is None:
                selected_batch_size = bs

        if selected_batch_size is None:
            # Fallback to smallest candidate if none fit strictly
            selected_batch_size = min(self.candidate_batch_sizes)
            logger.warning(
                "No candidate batch size fit strictly under %.2f GB. Falling back to minimum %d.",
                self.safety_threshold_gb,
                selected_batch_size,
            )

        return {
            "selected_batch_size": selected_batch_size,
            "candidate_results": candidate_results,
            "safety_threshold_gb": self.safety_threshold_gb,
            "device": self.device,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 4. Decoupled Checkpoint Manager (Task 3)
# ─────────────────────────────────────────────────────────────────────────────

class CheckpointManager:
    """
    Decoupled multi-checkpoint manager ensuring atomic persistence.
    Saves best_macro_f1.pt, best_snow_f1.pt, and latest_checkpoint.pt atomically
    using temporary files and atomic replacements.
    """
    def __init__(
        self,
        checkpoint_dir: Union[str, Path],
        save_top_k: int = 3,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_top_k = save_top_k

        # Safety guard: Strictly protect brownfield historical checkpoint directory
        normalized_str = str(self.checkpoint_dir).replace("\\", "/").rstrip("/")
        if normalized_str.endswith("scratch/phase6_4/checkpoints_b"):
            raise ValueError(
                "Historical checkpoint directory 'scratch/phase6_4/checkpoints_b' is permanently "
                "read-only and protected against modification."
            )

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_macro_f1: float = -1.0
        self.best_snow_f1: float = -1.0

    @staticmethod
    def _atomic_torch_save(obj: Any, target_path: Path) -> Path:
        """Save PyTorch object atomically via temporary file and atomic replace."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = target_path.with_suffix(".tmp")
        torch.save(obj, temp_path)
        os.replace(temp_path, target_path)
        return target_path

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scaler: Optional[Any] = None,
        epoch: int = 0,
        metrics: Optional[Dict[str, float]] = None,
        is_best_macro: bool = False,
        is_best_snow: bool = False,
        scheduler: Optional[Any] = None,
        extra_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """
        Persist model state and optimization states atomically.
        Always updates latest_checkpoint.pt.
        Updates best_macro_f1.pt when is_best_macro is True.
        Updates best_snow_f1.pt when is_best_snow is True.
        """
        metrics = metrics or {}
        macro_f1 = metrics.get("val_macro_f1", metrics.get("macro_f1", 0.0))
        snow_f1 = metrics.get("val_snow_f1", metrics.get("snow_f1", 0.0))

        if macro_f1 > self.best_macro_f1:
            self.best_macro_f1 = float(macro_f1)
        if snow_f1 > self.best_snow_f1:
            self.best_snow_f1 = float(snow_f1)

        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None and hasattr(scaler, "state_dict") else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None and hasattr(scheduler, "state_dict") else None,
            "metrics": metrics,
            "best_macro_f1": self.best_macro_f1,
            "best_snow_f1": self.best_snow_f1,
            "extra_config": extra_config,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pytorch_version": torch.__version__,
        }

        saved_paths: Dict[str, str] = {}

        # 1. Always save latest_checkpoint.pt
        latest_path = self._atomic_torch_save(payload, self.checkpoint_dir / "latest_checkpoint.pt")
        saved_paths["latest"] = str(latest_path)

        # 2. Decoupled best_macro_f1.pt
        if is_best_macro:
            macro_path = self._atomic_torch_save(payload, self.checkpoint_dir / "best_macro_f1.pt")
            saved_paths["best_macro"] = str(macro_path)

        # 3. Decoupled best_snow_f1.pt
        if is_best_snow:
            snow_path = self._atomic_torch_save(payload, self.checkpoint_dir / "best_snow_f1.pt")
            saved_paths["best_snow"] = str(snow_path)

        return saved_paths

    def load_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scaler: Optional[Any] = None,
        scheduler: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Load checkpoint payload and restore model, optimizer, and scaler states.
        
        Returns
        -------
        Dict[str, Any]
            Restored metadata dictionary (epoch, metrics, best_macro_f1, best_snow_f1, timestamp).
        """
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {path}")

        payload = torch.load(path, map_location="cpu", weights_only=False)

        model.load_state_dict(payload["model_state_dict"])

        if optimizer is not None and payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])

        if scaler is not None and payload.get("scaler_state_dict") is not None and hasattr(scaler, "load_state_dict"):
            scaler.load_state_dict(payload["scaler_state_dict"])

        if scheduler is not None and payload.get("scheduler_state_dict") is not None and hasattr(scheduler, "load_state_dict"):
            scheduler.load_state_dict(payload["scheduler_state_dict"])

        return {
            "epoch": payload.get("epoch", 0),
            "metrics": payload.get("metrics", {}),
            "best_macro_f1": payload.get("best_macro_f1", 0.0),
            "best_snow_f1": payload.get("best_snow_f1", 0.0),
            "timestamp": payload.get("timestamp"),
        }


# ─────────────────────────────────────────────────────────────────────────────
# 5. Local Experiment Tracker (Task 3)
# ─────────────────────────────────────────────────────────────────────────────

class ExperimentTracker:
    """
    100% local, zero-external-SaaS telemetry and artifact tracker.
    Produces train_config_resolved.yaml, streaming metrics.jsonl, tabular
    training_history.csv, and headless Matplotlib training_curve.png convergence plots.
    """
    CSV_HEADER = [
        "Epoch",
        "Train_Loss",
        "Train_Acc",
        "Val_Loss",
        "Val_Acc",
        "Val_Macro_F1",
        "Val_Snow_F1",
        "Val_Snow_Recall",
        "Selection_Score",
        "Peak_VRAM_MB",
    ]

    def __init__(
        self,
        run_dir: Union[str, Path],
        config: Optional[TrainConfig] = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.history: List[Dict[str, Any]] = []

        # 1. Persist resolved configuration snapshot
        if self.config is not None:
            cfg_dict = self.config.model_dump() if hasattr(self.config, "model_dump") else dict(self.config)
            with open(self.run_dir / "train_config_resolved.yaml", "w", encoding="utf-8") as f:
                yaml.dump(cfg_dict, f, default_flow_style=False, sort_keys=False)

        # 2. Initialize metrics.jsonl
        self.jsonl_path = self.run_dir / "metrics.jsonl"
        if not self.jsonl_path.exists():
            self.jsonl_path.touch()

        # 3. Initialize training_history.csv
        self.csv_path = self.run_dir / "training_history.csv"
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(self.CSV_HEADER)

        # 4. Optional TensorBoard SummaryWriter
        self.tb_writer = None
        if self.config and getattr(self.config.logging, "use_tensorboard", False):
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_writer = SummaryWriter(log_dir=str(self.run_dir / "tensorboard"))
            except Exception as e:
                logger.warning("TensorBoard requested but failed to initialize: %s", e)

    def log_epoch(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        peak_vram_mb: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Record per-epoch telemetry to metrics.jsonl, training_history.csv, and TensorBoard.
        """
        train_loss = train_metrics.get("loss", train_metrics.get("train_loss", 0.0))
        train_acc = train_metrics.get("acc", train_metrics.get("train_acc", 0.0))
        val_loss = val_metrics.get("loss", val_metrics.get("val_loss", 0.0))
        val_acc = val_metrics.get("acc", val_metrics.get("val_acc", 0.0))
        val_macro_f1 = val_metrics.get("macro_f1", val_metrics.get("val_macro_f1", 0.0))
        val_snow_f1 = val_metrics.get("snow_f1", val_metrics.get("val_snow_f1", 0.0))
        val_snow_recall = val_metrics.get("snow_recall", val_metrics.get("val_snow_recall", 0.0))
        selection_score = val_metrics.get(
            "selection_score", 0.5 * val_macro_f1 + 0.5 * val_snow_f1
        )

        record = {
            "epoch": int(epoch),
            "train_loss": round(float(train_loss), 6),
            "train_acc": round(float(train_acc), 4),
            "val_loss": round(float(val_loss), 6),
            "val_acc": round(float(val_acc), 4),
            "val_macro_f1": round(float(val_macro_f1), 4),
            "val_snow_f1": round(float(val_snow_f1), 4),
            "val_snow_recall": round(float(val_snow_recall), 4),
            "selection_score": round(float(selection_score), 4),
            "peak_vram_mb": round(float(peak_vram_mb), 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        # Append to metrics.jsonl
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        # Append to training_history.csv
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                record["epoch"],
                record["train_loss"],
                record["train_acc"],
                record["val_loss"],
                record["val_acc"],
                record["val_macro_f1"],
                record["val_snow_f1"],
                record["val_snow_recall"],
                record["selection_score"],
                record["peak_vram_mb"],
            ])

        self.history.append(record)

        # TensorBoard scalar logging
        if self.tb_writer is not None:
            self.tb_writer.add_scalar("Loss/train", train_loss, epoch)
            self.tb_writer.add_scalar("Loss/val", val_loss, epoch)
            self.tb_writer.add_scalar("Accuracy/train", train_acc, epoch)
            self.tb_writer.add_scalar("Accuracy/val", val_acc, epoch)
            self.tb_writer.add_scalar("F1/val_macro", val_macro_f1, epoch)
            self.tb_writer.add_scalar("F1/val_snow", val_snow_f1, epoch)
            self.tb_writer.add_scalar("Recall/val_snow", val_snow_recall, epoch)
            self.tb_writer.add_scalar("Selection/score", selection_score, epoch)
            self.tb_writer.add_scalar("Hardware/peak_vram_mb", peak_vram_mb, epoch)

        return record

    def plot_convergence(self, output_filename: str = "training_curve.png") -> Optional[Path]:
        """
        Generate headless 2-panel convergence plot (Loss and F1 metrics).
        Saves PNG to run directory.
        """
        # Ensure history is populated from metrics.jsonl if empty
        if not self.history and self.jsonl_path.exists():
            with open(self.jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.history.append(json.loads(line))

        if not self.history:
            logger.warning("No metrics logged; skipping plot_convergence.")
            return None

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs = [r["epoch"] for r in self.history]
        train_losses = [r["train_loss"] for r in self.history]
        val_losses = [r["val_loss"] for r in self.history]
        val_macro_f1s = [r["val_macro_f1"] for r in self.history]
        val_snow_f1s = [r["val_snow_f1"] for r in self.history]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Panel 1: Loss curves
        ax1.plot(epochs, train_losses, label="Train Loss", marker="o", color="#1f77b4", linewidth=2)
        ax1.plot(epochs, val_losses, label="Val Loss", marker="s", color="#ff7f0e", linewidth=2)
        ax1.set_title("Training & Validation Loss", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Epoch", fontsize=10)
        ax1.set_ylabel("Loss", fontsize=10)
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(loc="upper right")

        # Panel 2: F1 Metric curves
        ax2.plot(epochs, val_macro_f1s, label="Val Macro-F1", marker="o", color="#2ca02c", linewidth=2)
        ax2.plot(epochs, val_snow_f1s, label="Val Snow-F1", marker="^", color="#9467bd", linewidth=2)
        ax2.set_title("Validation Macro-F1 & Snow-F1", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Epoch", fontsize=10)
        ax2.set_ylabel("F1 Score", fontsize=10)
        ax2.set_ylim(-0.05, 1.05)
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend(loc="lower right")

        plt.tight_layout()
        output_path = self.run_dir / output_filename
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

        return output_path

    def close(self) -> None:
        """Close telemetry handles and TensorBoard writer."""
        if self.tb_writer is not None:
            self.tb_writer.flush()
            self.tb_writer.close()
            self.tb_writer = None


# ─────────────────────────────────────────────────────────────────────────────
# 6. Trainer Execution Engine (Task 1)
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Production PyTorch mixed-precision (FP16 AMP) GPU training and validation engine.
    
    Orchestrates MultispectralSwinTerrainClassifier optimization, pre-flight label gating,
    empirical CUDA warmup batch sizing, decoupled multi-checkpoint persistence,
    and structured local telemetry tracking on NVIDIA RTX 3050 (4.0 GB VRAM).
    """

    def __init__(
        self,
        config: Optional[TrainConfig] = None,
        model: Optional[nn.Module] = None,
        train_dataset: Optional[Any] = None,
        val_dataset: Optional[Any] = None,
        run_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        # 1. Resolve configuration
        self.config = config if config is not None else load_train_config()

        # 2. Set deterministic seed (D-10)
        seed_all(self.config.training.seed)

        # 3. Resolve device
        target_device = self.config.hardware.target_device.lower()
        if target_device.startswith("cuda") and torch.cuda.is_available():
            self.device = torch.device(target_device)
        else:
            self.device = torch.device("cpu")

        # 4. Initialize LabelSufficiencyGate (D-03)
        self.label_gate = LabelSufficiencyGate(
            min_samples_per_class=self.config.data.min_samples_per_class,
            allow_partial_classes=self.config.data.allow_partial_classes,
        )

        # 5. Initialize MeasuredWarmupSizer (D-06)
        self.warmup_sizer = MeasuredWarmupSizer(
            candidate_batch_sizes=self.config.hardware.candidate_batch_sizes,
            safety_threshold_gb=self.config.hardware.vram_safety_threshold_gb,
            device=str(self.device),
        )

        # 6. Initialize telemetry run directory & decoupled CheckpointManager (D-01, D-09)
        if run_dir is not None:
            self.run_dir = Path(run_dir)
        else:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            self.run_dir = Path(self.config.logging.output_dir) / f"train_{timestamp}"

        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=self.run_dir / "checkpoints",
            save_top_k=self.config.logging.save_top_k,
        )
        self.tracker = ExperimentTracker(run_dir=self.run_dir, config=self.config)

        # 7. Instantiate Model (D-08, D-11, D-12)
        if model is not None:
            self.model = model
        else:
            from alpine_explorer.core.models.swin_multispectral import MultispectralSwinTerrainClassifier
            self.model = MultispectralSwinTerrainClassifier(
                backbone_name=self.config.model.backbone_name,
                num_classes=self.config.model.num_classes,
                in_channels=self.config.model.in_channels,
                frozen_stages=self.config.model.frozen_stages,
                head_dim=self.config.model.head_dim,
                dropout_p=self.config.model.dropout_p,
                gradient_checkpointing=self.config.model.gradient_checkpointing,
            )

        # Disable morphological ridge override if requested (D-12)
        if not self.config.model.enable_ridge_override and hasattr(self.model, "ridge_override"):
            self.model.ridge_override.max_ridge_boost = 0.0

        self.model.to(self.device)

        # 8. Instantiate Loss Criterion (D-04)
        from alpine_explorer.core.loss import DynamicFocalLoss
        self.criterion = DynamicFocalLoss(
            gamma=self.config.loss.gamma,
            alpha=self.config.loss.class_weights,
            edge_boost=self.config.loss.edge_boost,
            hnm_penalty=self.config.loss.hnm_penalty,
        )
        self.criterion.to(self.device)

        # 9. Configure Optimizer with Layer-Wise Learning Rates
        backbone_params: List[nn.Parameter] = []
        head_params: List[nn.Parameter] = []

        if hasattr(self.model, "backbone") and hasattr(self.model.backbone, "named_parameters"):
            for name, param in self.model.backbone.named_parameters():
                if not param.requires_grad:
                    continue
                if "layernorm" in name.lower():
                    head_params.append(param)
                else:
                    backbone_params.append(param)

            backbone_ids = {id(p) for p in backbone_params}.union({id(p) for p in head_params})
            for param in self.model.parameters():
                if param.requires_grad and id(param) not in backbone_ids:
                    head_params.append(param)
        else:
            head_params = [p for p in self.model.parameters() if p.requires_grad]

        param_groups = []
        if head_params:
            param_groups.append({
                "params": head_params,
                "lr": self.config.training.learning_rate_head,
                "weight_decay": self.config.training.weight_decay,
            })
        if backbone_params:
            param_groups.append({
                "params": backbone_params,
                "lr": self.config.training.learning_rate_backbone,
                "weight_decay": self.config.training.weight_decay,
            })
        if not param_groups:
            param_groups = [{
                "params": list(self.model.parameters()),
                "lr": self.config.training.learning_rate_head,
                "weight_decay": self.config.training.weight_decay,
            }]

        self.optimizer = torch.optim.AdamW(param_groups)

        # 10. Configure AMP GradScaler
        scaler_device = "cuda" if self.device.type == "cuda" else "cpu"
        self.scaler = torch.amp.GradScaler(
            scaler_device,
            enabled=(self.config.training.amp_enabled and self.device.type == "cuda"),
        )

        # 11. Configure LR Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, self.config.training.epochs),
            eta_min=1e-6,
        )

        # 12. Datasets & State Tracking
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.last_logits: Optional[torch.Tensor] = None
        self.last_loss: float = 0.0
        self.last_grad_norm: float = 0.0
        self.has_gradients: bool = False

    def pre_flight_check(
        self,
        split_data: Optional[Union[Dict[str, Any], str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Validate training dataset split representation prior to tensor allocation.
        Raises InsufficientClassLabelsError when target classes lack verified samples.
        """
        if split_data is None:
            split_data = self.config.data.splits_path

        class_counts = self.label_gate.inspect_split(
            splits_data=split_data,
            split_name="supervised_train",
            ground_truth_data=self.config.data.ground_truth_path,
        )
        return self.label_gate.validate(class_counts)

    def run_warmup_sizing(self) -> int:
        """
        Empirically measure peak VRAM across candidate batch sizes (16, 8, 4)
        and update training batch size.
        """
        results = self.warmup_sizer.select_optimal_batch_size(
            model=self.model,
            in_channels=self.config.model.in_channels,
            patch_size=224,
        )
        optimal_bs = results["selected_batch_size"]
        self.config.training.batch_size = optimal_bs
        logger.info(
            "Measured warmup completed. Selected batch size: %d across candidates %s",
            optimal_bs,
            results["candidate_results"],
        )
        return optimal_bs

    def train_step(
        self,
        batch: Union[Dict[str, Any], Tuple[torch.Tensor, ...], Sequence[torch.Tensor]],
        zero_grad: bool = True,
    ) -> float:
        """
        Execute single forward, loss, backward, gradient unscaling, norm clipping,
        and optimizer update step under mixed precision (FP16 AMP).
        
        Routine calls to torch.cuda.empty_cache() are strictly prohibited (D-07).
        """
        # 1. Parse batch inputs
        dem = None
        month = None
        if isinstance(batch, dict):
            pixel_values = batch.get("pixel_values")
            if pixel_values is None:
                pixel_values = batch.get("image") or batch.get("images")
            labels = batch.get("labels")
            if labels is None:
                labels = batch.get("label") or batch.get("targets") or batch.get("target")
            dem = batch.get("dem")
            month = batch.get("month")
        elif isinstance(batch, (list, tuple)):
            pixel_values = batch[0]
            labels = batch[1]
            dem = batch[2] if len(batch) > 2 else None
            month = batch[3] if len(batch) > 3 else None
        else:
            raise TypeError(f"Unsupported batch type: {type(batch)}")

        if pixel_values is None or labels is None:
            raise ValueError("Batch must provide both pixel values and labels.")

        pixel_values = pixel_values.to(self.device)
        labels = labels.to(self.device)
        if dem is not None and isinstance(dem, torch.Tensor):
            dem = dem.to(self.device)
        if month is not None and isinstance(month, torch.Tensor):
            month = month.to(self.device)

        # 2. RGB-only slicing if in_channels == 3
        if self.config.model.in_channels == 3 and pixel_values.shape[1] > 3:
            pixel_values = pixel_values[:, :3]

        self.model.train()
        device_type = "cuda" if self.device.type == "cuda" else "cpu"
        amp_enabled = self.config.training.amp_enabled and self.device.type == "cuda"

        # 3. Forward pass under AMP
        with torch.amp.autocast(device_type=device_type, enabled=amp_enabled):
            if hasattr(self.model, "forward") and "dem" in self.model.forward.__code__.co_varnames:
                out = self.model(pixel_values, dem=dem, month=month)
            else:
                out = self.model(pixel_values)

            logits = out[0] if isinstance(out, tuple) else out
            self.last_logits = logits.detach()

            crit_out = self.criterion(logits, labels)
            raw_loss = crit_out[0] if isinstance(crit_out, tuple) else crit_out
            loss = raw_loss / max(1, self.config.training.accum_steps)

        # 4. Backward pass & optimizer step
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        if self.scaler is not None and amp_enabled:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_params,
                self.config.training.max_grad_norm,
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_params,
                self.config.training.max_grad_norm,
            )
            self.optimizer.step()

        self.last_loss = float(raw_loss.item())
        self.last_grad_norm = float(grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm)
        self.has_gradients = any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in trainable_params)

        if zero_grad:
            self.optimizer.zero_grad(set_to_none=True)

        return self.last_loss

    def validate(self, val_loader: Any) -> Dict[str, float]:
        """
        Evaluate model on validation dataset, calculating loss, accuracy, Macro-F1,
        Snow-F1, Snow Recall, and anti-collapse selection score.
        """
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        all_preds: List[int] = []
        all_labels: List[int] = []

        device_type = "cuda" if self.device.type == "cuda" else "cpu"
        amp_enabled = self.config.training.amp_enabled and self.device.type == "cuda"

        with torch.no_grad():
            for batch in val_loader:
                dem = None
                month = None
                if isinstance(batch, dict):
                    pv = batch.get("pixel_values")
                    if pv is None:
                        pv = batch.get("image") or batch.get("images")
                    lbl = batch.get("labels")
                    if lbl is None:
                        lbl = batch.get("label") or batch.get("targets") or batch.get("target")
                    dem = batch.get("dem")
                    month = batch.get("month")
                elif isinstance(batch, (list, tuple)):
                    pv = batch[0]
                    lbl = batch[1]
                    dem = batch[2] if len(batch) > 2 else None
                    month = batch[3] if len(batch) > 3 else None
                else:
                    continue

                if pv is None or lbl is None:
                    continue

                pv = pv.to(self.device)
                lbl = lbl.to(self.device)
                if dem is not None and isinstance(dem, torch.Tensor):
                    dem = dem.to(self.device)
                if month is not None and isinstance(month, torch.Tensor):
                    month = month.to(self.device)

                if self.config.model.in_channels == 3 and pv.shape[1] > 3:
                    pv = pv[:, :3]

                with torch.amp.autocast(device_type=device_type, enabled=amp_enabled):
                    if hasattr(self.model, "forward") and "dem" in self.model.forward.__code__.co_varnames:
                        out = self.model(pv, dem=dem, month=month)
                    else:
                        out = self.model(pv)

                    logits = out[0] if isinstance(out, tuple) else out
                    crit_out = self.criterion(logits, lbl)
                    loss = crit_out[0] if isinstance(crit_out, tuple) else crit_out

                total_loss += float(loss.item()) * pv.size(0)
                total_samples += pv.size(0)
                preds = logits.argmax(dim=-1)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_labels.extend(lbl.cpu().numpy().tolist())

        if total_samples == 0:
            return {
                "val_loss": 0.0,
                "val_acc": 0.0,
                "val_macro_f1": 0.0,
                "val_snow_f1": 0.0,
                "val_snow_recall": 0.0,
                "selection_score": -1.0,
            }

        val_loss = total_loss / total_samples
        correct = sum(p == l for p, l in zip(all_preds, all_labels))
        val_acc = 100.0 * correct / total_samples

        from sklearn.metrics import f1_score
        val_macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))

        snow_idx = 1  # CanonicalClass.SNOW_ICE index
        per_class_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)
        val_snow_f1 = float(per_class_f1[snow_idx]) if len(per_class_f1) > snow_idx else 0.0

        snow_mask = (np.array(all_labels) == snow_idx)
        if snow_mask.sum() > 0:
            val_snow_recall = float(((snow_mask) & (np.array(all_preds) == snow_idx)).sum() / snow_mask.sum())
        else:
            val_snow_recall = 0.0

        # Anti-collapse filter: Check if any predicted class > 50% while true count < 20%
        num_classes = self.config.model.num_classes
        pred_counts = np.bincount(all_preds, minlength=num_classes)
        true_counts = np.bincount(all_labels, minlength=num_classes)
        is_collapsed = any(
            (pred_counts[c] / len(all_preds) > 0.50 and true_counts[c] / len(all_labels) < 0.20)
            for c in range(num_classes)
        )

        selection_score = (val_macro_f1 + 1.5 * val_snow_f1) if not is_collapsed else -1.0

        return {
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "val_snow_f1": round(val_snow_f1, 4),
            "val_snow_recall": round(val_snow_recall, 4),
            "selection_score": round(selection_score, 4),
        }

    def train_epoch(
        self,
        epoch: int,
        train_loader: Any,
        val_loader: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Orchestrate a single training epoch across steps, validation evaluation,
        atomic decoupled multi-checkpointing, and telemetry tracking.
        """
        self.model.train()
        running_loss = 0.0
        total_samples = 0
        correct = 0

        for batch in train_loader:
            loss = self.train_step(batch)
            bs = (
                batch["pixel_values"].size(0)
                if isinstance(batch, dict) and "pixel_values" in batch
                else batch[0].size(0) if isinstance(batch, (list, tuple))
                else 1
            )
            running_loss += loss * bs
            total_samples += bs

            if self.last_logits is not None:
                preds = self.last_logits.argmax(dim=-1)
                lbls = (
                    batch["labels"] if isinstance(batch, dict) and "labels" in batch
                    else batch["label"] if isinstance(batch, dict) and "label" in batch
                    else batch[1] if isinstance(batch, (list, tuple))
                    else None
                )
                if lbls is not None:
                    lbls = lbls.to(preds.device)
                    correct += (preds == lbls).sum().item()

        train_loss = running_loss / max(total_samples, 1)
        train_acc = 100.0 * correct / max(total_samples, 1)

        self.scheduler.step()

        val_metrics: Dict[str, float] = {}
        if val_loader is not None:
            val_metrics = self.validate(val_loader)

        # CheckpointManager persistence (D-01)
        macro_f1 = val_metrics.get("val_macro_f1", 0.0)
        snow_f1 = val_metrics.get("val_snow_f1", 0.0)
        is_best_macro = macro_f1 > self.checkpoint_manager.best_macro_f1
        is_best_snow = snow_f1 > self.checkpoint_manager.best_snow_f1

        saved_ckpts = self.checkpoint_manager.save_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            scaler=self.scaler,
            scheduler=self.scheduler,
            epoch=epoch,
            metrics=val_metrics,
            is_best_macro=is_best_macro,
            is_best_snow=is_best_snow,
        )

        # ExperimentTracker telemetry (D-09)
        peak_vram = (
            (torch.cuda.max_memory_allocated(self.device) / (1024 * 1024))
            if self.device.type == "cuda"
            else 0.0
        )
        telemetry = self.tracker.log_epoch(
            epoch=epoch,
            train_metrics={"train_loss": train_loss, "train_acc": train_acc},
            val_metrics=val_metrics,
            peak_vram_mb=peak_vram,
        )
        if self.config.logging.plot_convergence:
            self.tracker.plot_convergence()

        return {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_metrics": val_metrics,
            "saved_checkpoints": saved_ckpts,
            "telemetry": telemetry,
        }

    def train(
        self,
        train_loader: Optional[Any] = None,
        val_loader: Optional[Any] = None,
        epochs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Execute full multi-epoch training pipeline.
        """
        total_epochs = epochs or self.config.training.epochs
        if train_loader is None:
            raise ValueError("train_loader must be provided for full training.")

        epoch_results = []
        for epoch in range(1, total_epochs + 1):
            res = self.train_epoch(epoch=epoch, train_loader=train_loader, val_loader=val_loader)
            epoch_results.append(res)

        return {
            "total_epochs": total_epochs,
            "best_macro_f1": self.checkpoint_manager.best_macro_f1,
            "best_snow_f1": self.checkpoint_manager.best_snow_f1,
            "epoch_results": epoch_results,
            "run_dir": str(self.run_dir),
        }
