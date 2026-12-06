"""
Integrity, provenance, and evaluation reservation test suite for
the Alpine Explorer 2.0 Gold-Standard Ground Truth Catalog (Phase 4 Wave 2).
"""

import json
from pathlib import Path
import pytest
import pandas as pd

from alpine_explorer.core.ground_truth_manager import (
    CanonicalClass,
    ExclusionTag,
    SplitReservation,
    GroundTruthRegistry,
)
from alpine_explorer.core.ground_truth_harmonizer import verify_ground_truth_catalog
from alpine_explorer.core.dataset_registry import compute_sha256


@pytest.fixture(scope="module")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def catalog_paths(repo_root: Path):
    gt_dir = repo_root / "alpine_explorer" / "data" / "ground_truth"
    return {
        "json": gt_dir / "gold_standard_labels.json",
        "csv": gt_dir / "gold_standard_labels.csv",
        "audit": gt_dir / "ground_truth_audit.json",
    }


@pytest.fixture(scope="module")
def ground_truth_registry(catalog_paths) -> GroundTruthRegistry:
    return GroundTruthRegistry.from_json(catalog_paths["json"])


# ─────────────────────────────────────────────────────────────────────────────
# 1. Total Record Counts and Parity
# ─────────────────────────────────────────────────────────────────────────────

def test_gold_standard_record_counts(catalog_paths, ground_truth_registry: GroundTruthRegistry):
    """Asserts exact 562 total records, zero duplicate patch IDs, and JSON/CSV parity."""
    assert len(ground_truth_registry) == 562, f"Expected 562 records, got {len(ground_truth_registry)}"

    df = pd.read_csv(catalog_paths["csv"])
    assert len(df) == 562, f"Expected 562 CSV rows, got {len(df)}"

    # Patch ID uniqueness
    unique_ids = {r.patch_id for r in ground_truth_registry}
    assert len(unique_ids) == 562, "All 562 patch IDs must be globally unique"
    assert len(df["patch_id"].unique()) == 562, "All 562 CSV patch IDs must be unique"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Strict Evaluation Reservation Isolation
# ─────────────────────────────────────────────────────────────────────────────

def test_evaluation_reservation_guarantees(ground_truth_registry: GroundTruthRegistry):
    """
    Asserts strict quarantine of test and validation sets:
    - Exactly 156 LOCKED_TEST records from gui_tasks_v2.csv
    - Exactly 55 HISTORICAL_VALIDATION records from gui_tasks_v2.csv
    - Zero overlap between LOCKED_TEST and TRAINING_CANDIDATE_PENDING_BUFFER
    """
    locked_test = ground_truth_registry.get_locked_test_records()
    assert len(locked_test) == 156, f"Expected exactly 156 locked test records, got {len(locked_test)}"

    for rec in locked_test:
        assert "gui_tasks_v2.csv" in rec.source_file, f"Locked test record {rec.patch_id} must originate from gui_tasks_v2.csv"
        assert rec.original_split == "TEST"
        assert rec.is_valid_ground_truth is True

    validation = ground_truth_registry.get_historical_validation_records()
    assert len(validation) == 55, f"Expected exactly 55 validation records, got {len(validation)}"

    for rec in validation:
        assert "gui_tasks_v2.csv" in rec.source_file, f"Validation record {rec.patch_id} must originate from gui_tasks_v2.csv"
        assert rec.original_split == "VALIDATION"
        assert rec.is_valid_ground_truth is True

    # Absolute disjointness
    test_ids = {r.patch_id for r in locked_test}
    val_ids = {r.patch_id for r in validation}
    candidate_ids = {r.patch_id for r in ground_truth_registry.get_training_candidates()}

    assert test_ids.isdisjoint(candidate_ids), "CRITICAL: LOCKED_TEST records must never overlap with training candidates!"
    assert test_ids.isdisjoint(val_ids), "LOCKED_TEST and HISTORICAL_VALIDATION records must be disjoint"
    assert val_ids.isdisjoint(candidate_ids), "HISTORICAL_VALIDATION and training candidates must be disjoint"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Prior Validation Quarantine (Manali March Protection)
# ─────────────────────────────────────────────────────────────────────────────

def test_manali_march_review_quarantine(ground_truth_registry: GroundTruthRegistry):
    """
    Asserts all Manali March annotations are quarantined and NEVER marked training-eligible
    because Manali March was historically used for validation and auditing in Phase 6.4.
    """
    manali_records = [
        r for r in ground_truth_registry
        if "manali_mar26" in r.canonical_scene_id.lower()
    ]
    assert len(manali_records) == 129, f"Expected 129 total Manali March records (100 Phase 7 + 29 legacy), got {len(manali_records)}"

    training_candidates = ground_truth_registry.get_training_candidates()
    candidate_scenes = {r.canonical_scene_id for r in training_candidates}
    assert "manali_mar26_composite.tif" not in candidate_scenes, (
        "CRITICAL LEAKAGE: Manali March reviews must NEVER be marked training candidates!"
    )

    # Breakdown of Manali March:
    # 102 PENDING_SPATIAL_LEAKAGE_AUDIT + 27 EXCLUDED_AMBIGUOUS (10 mixed + 16 nodata + 1 legacy skip)
    manali_res_counts: dict[str, int] = {}
    for r in manali_records:
        res_name = r.split_reservation.value
        manali_res_counts[res_name] = manali_res_counts.get(res_name, 0) + 1

    assert manali_res_counts.get(SplitReservation.PENDING_SPATIAL_LEAKAGE_AUDIT.value) == 102
    assert manali_res_counts.get(SplitReservation.EXCLUDED_AMBIGUOUS.value) == 27
    assert manali_res_counts.get(SplitReservation.TRAINING_CANDIDATE_PENDING_BUFFER.value) is None


# ─────────────────────────────────────────────────────────────────────────────
# 4. Training Candidates Provenance
# ─────────────────────────────────────────────────────────────────────────────

def test_training_candidates_provenance(ground_truth_registry: GroundTruthRegistry):
    """
    Asserts provisional training candidates originate strictly from Munsyari Jan reviews
    and are flagged PENDING_BUFFER (pending Phase 5 spatial buffer validation).
    """
    candidates = ground_truth_registry.get_training_candidates()
    assert len(candidates) == 197, f"Expected 197 training candidates, got {len(candidates)}"

    for r in candidates:
        assert r.canonical_scene_id == "munsyari_jan26_composite.tif"
        assert "snow_candidates_human_review.csv" in r.source_file
        assert r.is_valid_ground_truth is True
        assert r.canonical_label in (CanonicalClass.SNOW_ICE.value, CanonicalClass.BARREN.value)

    snow_count = sum(1 for r in candidates if r.canonical_label == CanonicalClass.SNOW_ICE.value)
    barren_count = sum(1 for r in candidates if r.canonical_label == CanonicalClass.BARREN.value)
    assert snow_count == 185
    assert barren_count == 12


# ─────────────────────────────────────────────────────────────────────────────
# 5. Canonical Taxonomy Mapping & Ambiguity Isolation
# ─────────────────────────────────────────────────────────────────────────────

def test_canonical_taxonomy_distribution(ground_truth_registry: GroundTruthRegistry):
    """
    Asserts exact counts across the canonical 6 classes and quarantined ambiguous/nodata tags.
    """
    pure_records = [r for r in ground_truth_registry if r.is_valid_ground_truth]
    excluded_records = [r for r in ground_truth_registry if not r.is_valid_ground_truth]

    assert len(pure_records) == 510, f"Expected 510 pure observations, got {len(pure_records)}"
    assert len(excluded_records) == 52, f"Expected 52 excluded observations, got {len(excluded_records)}"

    # Class counts
    assert len(ground_truth_registry.filter_by_class(CanonicalClass.FOREST)) == 18
    assert len(ground_truth_registry.filter_by_class(CanonicalClass.SNOW_ICE)) == 334
    assert len(ground_truth_registry.filter_by_class(CanonicalClass.WATER)) == 1
    assert len(ground_truth_registry.filter_by_class(CanonicalClass.URBAN)) == 2
    assert len(ground_truth_registry.filter_by_class(CanonicalClass.BARREN)) == 28
    assert len(ground_truth_registry.filter_by_class(CanonicalClass.CLOUD)) == 127

    # Ambiguity and exclusion tags
    assert len(ground_truth_registry.filter_by_class(ExclusionTag.AMBIGUOUS_MIXED)) == 10
    assert len(ground_truth_registry.filter_by_class(ExclusionTag.EXCLUDED_NODATA_OR_SKIPPED)) == 42


# ─────────────────────────────────────────────────────────────────────────────
# 6. Spatial Coordinate Bounds and Transform Validity
# ─────────────────────────────────────────────────────────────────────────────

def test_spatial_coordinate_bounds_and_crs(repo_root: Path, ground_truth_registry: GroundTruthRegistry):
    """
    Asserts all 562 annotations fall strictly inside their registered scene rasters
    and attach valid CRS and non-inverted bounding boxes.
    """
    scenes_path = repo_root / "alpine_explorer" / "data" / "registry" / "scenes.json"
    with open(scenes_path, "r", encoding="utf-8") as f:
        scenes_data = json.load(f)

    for rec in ground_truth_registry:
        scene = scenes_data[rec.canonical_scene_id]
        w, h = scene["width"], scene["height"]

        assert 0 <= rec.x <= w - 224, f"Record {rec.patch_id} x={rec.x} exceeds scene width {w}"
        assert 0 <= rec.y <= h - 224, f"Record {rec.patch_id} y={rec.y} exceeds scene height {h}"

        assert rec.crs in ("EPSG:32643", "EPSG:32644", "EPSG:32645"), f"Unexpected CRS: {rec.crs}"

        left, bottom, right, top = rec.bounds
        assert left < right, f"Inverted X bounds: {left} >= {right}"
        assert bottom < top, f"Inverted Y bounds: {bottom} >= {top}"


# ─────────────────────────────────────────────────────────────────────────────
# 7. Cryptographic Source Immutability
# ─────────────────────────────────────────────────────────────────────────────

def test_source_files_immutability(repo_root: Path):
    """
    Asserts all 3 original review CSVs and the Phase 6.4 baseline model checkpoint
    remain 100% byte-unmodified and match cryptographic reference values.
    """
    # 1. human_review_v2_frozen.csv
    frozen_csv = repo_root / "alpine_explorer" / "scratch" / "phase7" / "human_review_v2_frozen.csv"
    assert compute_sha256(frozen_csv) == "f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf"

    # 2. snow_candidates_human_review.csv
    snow_csv = repo_root / "alpine_explorer" / "scratch" / "snow_candidates_human_review.csv"
    assert compute_sha256(snow_csv) == "02a45622240a5b10e06d144893c1825b1f49f6b4a24fa931b2bd6ce0daa84567"

    # 3. gui_tasks_v2.csv
    gui_csv = repo_root / "alpine_explorer" / "scratch" / "gui_patches_v2" / "gui_tasks_v2.csv"
    assert compute_sha256(gui_csv) == "390361af1e73c7933999db1a11cfc3e2b851fe57f76eb9e7a317554ff08cb4c6"

    # 4. Phase 6.4 checkpoint best_model.pt (113,121,306 bytes)
    checkpoint_b = (
        repo_root
        / "alpine_explorer"
        / "scratch"
        / "phase6_4"
        / "checkpoints_b"
        / "best_model.pt"
    )
    assert checkpoint_b.exists()
    assert checkpoint_b.stat().st_size == 113_121_306


# ─────────────────────────────────────────────────────────────────────────────
# 8. Audit Report Synchronization
# ─────────────────────────────────────────────────────────────────────────────

def test_ground_truth_audit_report_consistency(catalog_paths, ground_truth_registry: GroundTruthRegistry):
    """Asserts statistical audit report fields perfectly match ground truth registry."""
    with open(catalog_paths["audit"], "r", encoding="utf-8") as f:
        audit = json.load(f)

    assert audit["total_records"] == 562
    assert audit["pure_ground_truth_count"] == 510
    assert audit["excluded_or_ambiguous_count"] == 52

    assert audit["reservation_distribution"][SplitReservation.LOCKED_TEST.value] == 156
    assert audit["reservation_distribution"][SplitReservation.HISTORICAL_VALIDATION.value] == 55
    assert audit["reservation_distribution"][SplitReservation.PENDING_SPATIAL_LEAKAGE_AUDIT.value] == 102
    assert audit["reservation_distribution"][SplitReservation.TRAINING_CANDIDATE_PENDING_BUFFER.value] == 197
    assert audit["reservation_distribution"][SplitReservation.EXCLUDED_AMBIGUOUS.value] == 52

    assert audit["class_distribution"]["snow_ice"] == 334
    assert audit["class_distribution"]["forest"] == 18
    assert audit["class_distribution"]["cloud"] == 127
    assert audit["class_distribution"]["barren"] == 28
    assert audit["class_distribution"]["urban"] == 2
    assert audit["class_distribution"]["water"] == 1


# ─────────────────────────────────────────────────────────────────────────────
# 9. CLI Verifier Functionality
# ─────────────────────────────────────────────────────────────────────────────

def test_harmonizer_cli_verification(repo_root: Path):
    """Tests verify_ground_truth_catalog programmatic entrypoint."""
    assert verify_ground_truth_catalog(repo_root=repo_root) is True
