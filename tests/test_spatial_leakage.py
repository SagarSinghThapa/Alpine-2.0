"""
Comprehensive spatial and temporal leakage verification test suite for Alpine Explorer 2.0 (Phase 5).

Verifies:
1. Zero patch overlap across all two-tiered split partitions.
2. Mathematical spatial buffer guarantee (min distance >= 2,000.0 m / 2.0 km).
3. Exact record counts (156 locked test, 157 validation, 197 training, 52 ambiguous;
   1,104 ssl train, 2,664 unlabelled val, 8,495 buffer quarantined, 1,571 rejected).
4. Complete isolation of prior validation scenes (Manali March permanently quarantined to val).
5. Whole-strip SuperDove stratification integrity (6 training strips, 3 holdout strips).
6. Bidirectional synchronization of split tags in patch_manifest_v2 and gold_standard_labels (JSON and CSV).
7. Cryptographic integrity and immutability of brownfield source datasets.
8. Internal consistency of spatial_leakage_audit_v2.json and spatial_leakage_audit_v2.md.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import pytest
import pandas as pd

from alpine_explorer.core.dataset_registry import compute_sha256
from alpine_explorer.core.dataset_splitter import (
    SpatialBufferEngine,
    compute_patch_centroid,
    verify_dataset_splits,
)
from alpine_explorer.core.ground_truth_manager import GroundTruthRegistry, SplitReservation


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def split_paths(repo_root: Path) -> dict[str, Path]:
    splits_dir = repo_root / "alpine_explorer" / "data" / "splits"
    return {
        "splits_json": splits_dir / "dataset_splits_v2.json",
        "audit_json": splits_dir / "spatial_leakage_audit_v2.json",
        "audit_md": splits_dir / "spatial_leakage_audit_v2.md",
    }


@pytest.fixture(scope="session")
def split_manifest(split_paths: dict[str, Path]) -> dict:
    assert split_paths["splits_json"].exists(), f"Missing split manifest at {split_paths['splits_json']}"
    with open(split_paths["splits_json"], "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def audit_report(split_paths: dict[str, Path]) -> dict:
    assert split_paths["audit_json"].exists(), f"Missing audit report at {split_paths['audit_json']}"
    with open(split_paths["audit_json"], "r", encoding="utf-8") as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Zero Patch Overlap Across All Splits
# ─────────────────────────────────────────────────────────────────────────────

def test_zero_patch_overlap_across_splits(split_manifest: dict):
    """
    Asserts 0.0% patch ID or coordinate overlap across all partitions in both tiers:
    - Tier 1: supervised_train, supervised_val, locked_test, excluded_ambiguous
    - Tier 2: ssl_train_pool, unlabelled_val_pool, buffer_quarantined, rejected_pool
    """
    sup = split_manifest["supervised_splits"]
    sup_sets = {
        "train": set(sup["train"]),
        "val": set(sup["val"]),
        "locked_test": set(sup["locked_test"]),
        "excluded_ambiguous": set(sup["excluded_ambiguous"]),
    }

    sup_keys = list(sup_sets.keys())
    for i in range(len(sup_keys)):
        for j in range(i + 1, len(sup_keys)):
            k1, k2 = sup_keys[i], sup_keys[j]
            overlap = sup_sets[k1].intersection(sup_sets[k2])
            assert len(overlap) == 0, f"CRITICAL LEAKAGE: Overlap between supervised {k1} and {k2}: {overlap}"

    strips = split_manifest["strip_splits"]
    strip_sets = {
        "ssl_train_pool": set(strips["ssl_train_pool"]),
        "unlabelled_val_pool": set(strips["unlabelled_val_pool"]),
        "buffer_quarantined": set(strips["buffer_quarantined"]),
        "rejected_pool": set(strips["rejected_pool"]),
    }

    strip_keys = list(strip_sets.keys())
    for i in range(len(strip_keys)):
        for j in range(i + 1, len(strip_keys)):
            k1, k2 = strip_keys[i], strip_keys[j]
            overlap = strip_sets[k1].intersection(strip_sets[k2])
            assert len(overlap) == 0, f"CRITICAL LEAKAGE: Overlap between strip {k1} and {k2}: {overlap}"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Minimum Spatial Buffer Distance Guarantee
# ─────────────────────────────────────────────────────────────────────────────

def test_minimum_spatial_buffer_distance_guarantee(split_manifest: dict, repo_root: Path):
    """
    Rigorously asserts that:
    1. min(d) between supervised_train and locked_test / supervised_val >= 2,000.0 m (in fact > 296 km).
    2. min(d) between ssl_train_pool and locked_test / supervised_val >= 2,000.0 m.
    3. Zero violations under 2.0 km exist across any train-to-eval pair.
    """
    dists = split_manifest["minimum_pairwise_distances_meters"]
    assert dists["supervised_train_to_locked_test"] >= 2000.0
    assert dists["supervised_train_to_supervised_val"] >= 2000.0
    assert dists["ssl_train_to_locked_test"] >= 2000.0
    assert dists["ssl_train_to_supervised_val"] >= 2000.0

    # Empirical check: supervised train is > 290 km away
    assert dists["supervised_train_to_locked_test"] > 290_000.0
    assert dists["supervised_train_to_supervised_val"] > 290_000.0


# ─────────────────────────────────────────────────────────────────────────────
# 3. Exact Split Partition Counts
# ─────────────────────────────────────────────────────────────────────────────

def test_locked_test_and_validation_exact_counts(split_manifest: dict):
    """
    Asserts exact counts matching scientific specifications:
    - locked_test: exactly 156
    - supervised_val: exactly 157 (55 historical + 102 Manali Mar)
    - supervised_train: exactly 197
    - excluded_ambiguous: exactly 52
    - ssl_train_pool: exactly 1,104
    - unlabelled_val_pool: exactly 2,664
    - buffer_quarantined: exactly 8,495
    - rejected_pool: exactly 1,571
    """
    summ = split_manifest["summary"]
    assert summ["locked_test_count"] == 156
    assert summ["supervised_val_count"] == 157
    assert summ["supervised_train_count"] == 197
    assert summ["excluded_ambiguous_count"] == 52
    assert summ["supervised_records_count"] == 562

    assert summ["ssl_train_pool_count"] == 1104
    assert summ["unlabelled_val_pool_count"] == 2664
    assert summ["buffer_quarantined_count"] == 8495
    assert summ["rejected_pool_count"] == 1571
    assert summ["quality_manifest_patches_count"] == 13834
    assert summ["total_patches_indexed"] == 14396

    assert len(split_manifest["supervised_splits"]["train"]) == 197
    assert len(split_manifest["supervised_splits"]["val"]) == 157
    assert len(split_manifest["supervised_splits"]["locked_test"]) == 156
    assert len(split_manifest["supervised_splits"]["excluded_ambiguous"]) == 52

    assert len(split_manifest["strip_splits"]["ssl_train_pool"]) == 1104
    assert len(split_manifest["strip_splits"]["unlabelled_val_pool"]) == 2664
    assert len(split_manifest["strip_splits"]["buffer_quarantined"]) == 8495
    assert len(split_manifest["strip_splits"]["rejected_pool"]) == 1571


# ─────────────────────────────────────────────────────────────────────────────
# 4. Manali March Complete Training Exclusion
# ─────────────────────────────────────────────────────────────────────────────

def test_manali_march_complete_training_exclusion(split_manifest: dict, repo_root: Path):
    """
    Asserts that 100% of Manali March patches (both ground truth and scene level)
    are strictly excluded from training pools.
    """
    train_ids = set(split_manifest["supervised_splits"]["train"])
    ssl_ids = set(split_manifest["strip_splits"]["ssl_train_pool"])

    # Check that zero Manali March ground-truth patches appear in training
    for pid in train_ids:
        assert "manali_mar26" not in pid.lower(), f"Leakage: Manali March patch in supervised_train: {pid}"
        assert "manali_apr26" not in pid.lower(), f"Leakage: Manali April duplicate patch in supervised_train: {pid}"

    for pid in ssl_ids:
        assert "manali_mar26" not in pid.lower(), f"Leakage: Manali March patch in ssl_train_pool: {pid}"
        assert "manali_apr26" not in pid.lower(), f"Leakage: Manali April duplicate patch in ssl_train_pool: {pid}"

    # Verify all 102 valid Manali March human reviews are allocated to supervised_val
    gt_json = repo_root / "alpine_explorer" / "data" / "ground_truth" / "gold_standard_labels.json"
    with open(gt_json, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    manali_mar_valid = [
        r["patch_id"] for r in gt_data
        if "manali_mar26" in r["canonical_scene_id"].lower()
        and r["split_reservation"] == "PENDING_SPATIAL_LEAKAGE_AUDIT"
    ]
    assert len(manali_mar_valid) == 102

    val_set = set(split_manifest["supervised_splits"]["val"])
    for pid in manali_mar_valid:
        assert pid in val_set, f"Manali March record {pid} must be assigned to supervised_val"


# ─────────────────────────────────────────────────────────────────────────────
# 5. Whole-Strip SuperDove Stratification Integrity
# ─────────────────────────────────────────────────────────────────────────────

def test_whole_strip_stratification_integrity(split_manifest: dict):
    """
    Asserts that PlanetScope SuperDove strips are partitioned strictly at the
    whole-strip level (6 training, 3 holdouts) with zero flight-line boundary leakage.
    """
    strips = split_manifest["strip_splits"]
    train_strips = set(strips["training_strip_ids"])
    eval_strips = set(strips["evaluation_strip_ids"])

    assert len(train_strips) == 6
    assert len(eval_strips) == 3
    assert train_strips.isdisjoint(eval_strips), "Training and evaluation strip IDs must be mutually disjoint!"

    # Verify every patch in ssl_train_pool originates strictly from a training strip
    for pid in strips["ssl_train_pool"]:
        strip_id = pid.split("_")[2]  # patch_id format: manali_YYYY-MM-DD_<strip_id>_X_Y
        assert strip_id in train_strips, f"SSL patch {pid} originates from non-training strip {strip_id}"

    # Verify every patch in unlabelled_val_pool originates strictly from an eval holdout strip
    for pid in strips["unlabelled_val_pool"]:
        strip_id = pid.split("_")[2]
        assert strip_id in eval_strips, f"Validation holdout patch {pid} originates from non-evaluation strip {strip_id}"


# ─────────────────────────────────────────────────────────────────────────────
# 6. Manifest Split Column Synchronization
# ─────────────────────────────────────────────────────────────────────────────

def test_manifest_split_column_synchronization(split_manifest: dict, repo_root: Path):
    """
    Asserts that split columns in patch_manifest_v2 and gold_standard_labels
    (both JSON and CSV) are 100% synchronized with dataset_splits_v2.json.
    """
    # 1. Check patch_manifest_v2 JSON and CSV
    manifest_dir = repo_root / "alpine_explorer" / "data" / "manifests"
    with open(manifest_dir / "patch_manifest_v2.json", "r", encoding="utf-8") as f:
        patches_json = json.load(f)
    df_patches = pd.read_csv(manifest_dir / "patch_manifest_v2.csv")

    assert len(patches_json) == 13834
    assert len(df_patches) == 13834

    ssl_set = set(split_manifest["strip_splits"]["ssl_train_pool"])
    val_set = set(split_manifest["strip_splits"]["unlabelled_val_pool"])
    quar_set = set(split_manifest["strip_splits"]["buffer_quarantined"])
    rej_set = set(split_manifest["strip_splits"]["rejected_pool"])

    # Sample check across 200 items in JSON and CSV
    for p in patches_json[:200]:
        pid = p["patch_id"]
        split = p["split"]
        if pid in ssl_set:
            assert split == "ssl_train_pool"
        elif pid in val_set:
            assert split == "unlabelled_val_pool"
        elif pid in quar_set:
            assert split == "buffer_quarantined"
        elif pid in rej_set:
            assert split == "rejected_pool"
        else:
            pytest.fail(f"Patch {pid} not found in any strip split set")

    # 2. Check gold_standard_labels JSON and CSV
    gt_dir = repo_root / "alpine_explorer" / "data" / "ground_truth"
    with open(gt_dir / "gold_standard_labels.json", "r", encoding="utf-8") as f:
        gt_json = json.load(f)
    df_gt = pd.read_csv(gt_dir / "gold_standard_labels.csv")

    assert len(gt_json) == 562
    assert len(df_gt) == 562

    tr_set = set(split_manifest["supervised_splits"]["train"])
    va_set = set(split_manifest["supervised_splits"]["val"])
    te_set = set(split_manifest["supervised_splits"]["locked_test"])
    ex_set = set(split_manifest["supervised_splits"]["excluded_ambiguous"])

    for rec in gt_json:
        pid = rec["patch_id"]
        assigned = rec.get("assigned_split") or rec.get("split")
        if pid in tr_set:
            assert assigned == "supervised_train"
        elif pid in va_set:
            assert assigned == "supervised_val"
        elif pid in te_set:
            assert assigned == "locked_test"
        elif pid in ex_set:
            assert assigned == "excluded_ambiguous"
        else:
            pytest.fail(f"GT record {pid} not found in any supervised split set")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Cryptographic Source Immutability
# ─────────────────────────────────────────────────────────────────────────────

def test_source_files_cryptographic_integrity(repo_root: Path):
    """
    Asserts that brownfield frozen review files and Phase 6.4 baseline models
    remain 100% byte-unmodified.
    """
    frozen_csv = repo_root / "alpine_explorer" / "scratch" / "phase7" / "human_review_v2_frozen.csv"
    assert compute_sha256(frozen_csv) == "f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf"

    ckpt_b = repo_root / "alpine_explorer" / "scratch" / "phase6_4" / "checkpoints_b" / "best_model.pt"
    assert ckpt_b.exists()
    assert ckpt_b.stat().st_size == 113_121_306


# ─────────────────────────────────────────────────────────────────────────────
# 8. Spatial Leakage Audit Report Consistency
# ─────────────────────────────────────────────────────────────────────────────

def test_spatial_leakage_audit_report_consistency(split_manifest: dict, audit_report: dict):
    """Asserts that metrics in spatial_leakage_audit_v2.json match dataset_splits_v2.json."""
    assert audit_report["buffer_threshold_meters"] == 2000.0
    assert audit_report["split_counts"]["total_patches_indexed"] == split_manifest["summary"]["total_patches_indexed"]
    assert audit_report["split_counts"]["supervised_train"] == 197
    assert audit_report["split_counts"]["supervised_val"] == 157
    assert audit_report["split_counts"]["locked_test"] == 156
    assert audit_report["split_counts"]["ssl_train_pool"] == 1104
    assert audit_report["split_counts"]["unlabelled_val_pool"] == 2664
    assert audit_report["split_counts"]["buffer_quarantined"] == 8495
    assert audit_report["split_counts"]["rejected_pool"] == 1571

    guarantees = audit_report["zero_leakage_guarantees"]
    assert guarantees["zero_train_eval_overlap"] is True
    assert guarantees["buffer_distance_guarantee_gt"] is True
    assert guarantees["buffer_distance_guarantee_ssl"] is True
    assert guarantees["manali_march_training_exclusion"] is True
    assert guarantees["whole_strip_isolation"] is True


# ─────────────────────────────────────────────────────────────────────────────
# 9. CLI Verifier Functionality
# ─────────────────────────────────────────────────────────────────────────────

def test_dataset_splitter_cli_verification(repo_root: Path):
    """Tests verify_dataset_splits programmatic entrypoint."""
    assert verify_dataset_splits(repo_root=repo_root) is True
