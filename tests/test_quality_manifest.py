"""
Alpine Explorer 2.0 - Batch Quality Manifest & Report Validation Suite.

Verifies:
1. Parity between JSON and CSV manifests (exact 13,834 record count).
2. Quality pool distribution and adherence to UDM2QualityPolicy thresholds.
3. Preservation of CLOUD_TRAINING_POOL for cloud-detection model training.
4. Geospatial coordinate validity and UTM projection integrity.
5. Strict non-destructive preservation of legacy patch_manifest_v1.csv,
   frozen human review labels, and Phase 6.4 model checkpoints.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import pytest


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def manifest_dir(repo_root: Path) -> Path:
    return repo_root / "alpine_explorer" / "data" / "manifests"


@pytest.fixture(scope="session")
def json_manifest(manifest_dir: Path) -> list[dict]:
    json_path = manifest_dir / "patch_manifest_v2.json"
    assert json_path.exists(), f"Missing JSON manifest at {json_path}"
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def csv_manifest(manifest_dir: Path) -> list[dict]:
    csv_path = manifest_dir / "patch_manifest_v2.csv"
    assert csv_path.exists(), f"Missing CSV manifest at {csv_path}"
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="session")
def quality_report(manifest_dir: Path) -> dict:
    report_path = manifest_dir / "quality_report_v2.json"
    assert report_path.exists(), f"Missing quality report at {report_path}"
    with open(report_path, encoding="utf-8") as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Manifest Parity & Volume Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_manifest_parity_and_count(json_manifest: list[dict], csv_manifest: list[dict]):
    """Verify exact count parity between JSON and CSV manifests."""
    assert len(json_manifest) == 13834, f"Expected 13,834 patches, got {len(json_manifest)}"
    assert len(csv_manifest) == 13834, f"Expected 13,834 patches in CSV, got {len(csv_manifest)}"

    # Check key field parity on first and last sample
    assert json_manifest[0]["patch_id"] == csv_manifest[0]["patch_id"]
    assert json_manifest[-1]["patch_id"] == csv_manifest[-1]["patch_id"]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Quality Pool Threshold Adherence Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_quality_pool_population(quality_report: dict):
    """Verify all functional operational pools are populated in the report."""
    breakdown = quality_report["pool_breakdown"]
    assert breakdown["ACCEPTED_CLEAR"] > 3500
    assert breakdown["ACCEPTED_SNOW_CANDIDATE"] > 4500
    assert breakdown["CLOUD_TRAINING_POOL"] >= 25
    assert breakdown["MIXED_UNCERTAIN_POOL"] > 100
    assert breakdown["REJECTED_NODATA_OR_SHADOW"] > 3500


def test_cloud_training_pool_preservation(json_manifest: list[dict]):
    """Verify that CLOUD_TRAINING_POOL preserves cloudy patches (cloud >= 0.20)."""
    cloud_pool = [p for p in json_manifest if p["pool"] == "CLOUD_TRAINING_POOL"]
    assert len(cloud_pool) >= 25, f"Expected >= 25 cloud patches, got {len(cloud_pool)}"

    for p in cloud_pool:
        assert p["cloud_fraction"] is not None
        assert p["cloud_fraction"] >= 0.20, f"Cloud pool patch {p['patch_id']} has low cloud {p['cloud_fraction']}"
        assert p["quality_status"] == "ACCEPTED", "Cloud pool patch must be accepted for training"


def test_accepted_clear_and_snow_thresholds(json_manifest: list[dict]):
    """Verify ACCEPTED_CLEAR and ACCEPTED_SNOW_CANDIDATE adhere to valid >= 0.95 and cloud <= 0.05."""
    for p in json_manifest:
        if p["pool"] in ("ACCEPTED_CLEAR", "ACCEPTED_SNOW_CANDIDATE"):
            assert p["valid_fraction"] >= 0.95
            assert p["cloud_fraction"] is not None and p["cloud_fraction"] <= 0.05
            assert p["quality_status"] == "ACCEPTED"


def test_mixed_snow_cloud_tagging(json_manifest: list[dict]):
    """Verify patches with is_mixed_snow_cloud have both snow > 0.10 and cloud > 0.10."""
    mixed_patches = [p for p in json_manifest if p["is_mixed_snow_cloud"]]
    assert len(mixed_patches) >= 25

    for p in mixed_patches:
        assert p["snow_fraction"] > 0.10
        assert p["cloud_fraction"] > 0.10
        assert p["snow_cloud_ratio"] is not None


# ─────────────────────────────────────────────────────────────────────────────
# 3. Report Synchronization Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_quality_report_synchronization(quality_report: dict, json_manifest: list[dict]):
    """Verify that the sum of pool breakdown equals total patch count."""
    breakdown = quality_report["pool_breakdown"]
    total_from_pools = sum(breakdown.values())
    assert total_from_pools == quality_report["total_patches"]
    assert total_from_pools == len(json_manifest)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Geospatial Bounds & Transform Integrity Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_geospatial_bounds_integrity(json_manifest: list[dict]):
    """Verify that bounding box extents and UTM CRS are well-formed."""
    for p in json_manifest[:200]:  # sample check
        assert p["left"] < p["right"]
        assert p["bottom"] < p["top"]
        assert p["crs"] == "EPSG:32643"
        assert len(p["transform"]) == 6
        assert p["width"] == 224
        assert p["height"] == 224


# ─────────────────────────────────────────────────────────────────────────────
# 5. Scientific Baseline & Asset Preservation Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_legacy_patch_manifest_v1_untouched(repo_root: Path):
    """Assert legacy scratch/phase7/patch_manifest_v1.csv is preserved with exactly 13,835 lines."""
    v1_path = repo_root / "alpine_explorer" / "scratch" / "phase7" / "patch_manifest_v1.csv"
    assert v1_path.exists(), f"Legacy v1 manifest missing at {v1_path}"
    with open(v1_path, "r", encoding="utf-8") as f:
        line_count = sum(1 for _ in f)
    assert line_count == 13835, f"Legacy v1 manifest altered: {line_count} lines"


def test_frozen_human_labels_integrity(repo_root: Path):
    """Assert SHA256 of frozen human review dataset remains identical."""
    label_path = repo_root / "alpine_explorer" / "scratch" / "phase7" / "human_review_v2_frozen.csv"
    assert label_path.exists(), f"Frozen human review missing at {label_path}"
    sha = hashlib.sha256(label_path.read_bytes()).hexdigest().upper()
    assert sha == "F63E0BCB028D291B690A5D2B5CB8001312ECC4233C0F9298FBAFF899BCCA65BF"


def test_historical_checkpoints_preserved(repo_root: Path):
    """Assert Phase 6.4 checkpoint B remains unmodified."""
    ckpt = repo_root / "alpine_explorer" / "scratch" / "phase6_4" / "checkpoints_b" / "best_model.pt"
    assert ckpt.exists(), f"Phase 6.4 checkpoint missing at {ckpt}"
    assert ckpt.stat().st_size == 113121306, f"Phase 6.4 checkpoint altered: {ckpt.stat().st_size}"
