"""
Unit test suite for Ground-Truth Domain Models, Taxonomy Mapping,
and Registry Management (Phase 4 Wave 1).
"""

import json
from pathlib import Path
import pytest
from pydantic import ValidationError

from alpine_explorer.core.ground_truth_manager import (
    CanonicalClass,
    ExclusionTag,
    SplitReservation,
    GroundTruthRecord,
    GroundTruthRegistry,
    normalize_scene_name,
    map_raw_label_to_canonical,
    determine_split_reservation,
    compute_patch_bounds,
)
from alpine_explorer.core.dataset_registry import compute_sha256


# ─────────────────────────────────────────────────────────────────────────────
# 1. Taxonomy and Mapping Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_canonical_taxonomy_mapping():
    """Validates normalization and mapping of raw annotations to 6-class taxonomy."""
    # Valid canonical classes
    assert map_raw_label_to_canonical("snow_ice") == (CanonicalClass.SNOW_ICE.value, True)
    assert map_raw_label_to_canonical("snow") == (CanonicalClass.SNOW_ICE.value, True)
    assert map_raw_label_to_canonical("barren") == (CanonicalClass.BARREN.value, True)
    assert map_raw_label_to_canonical("rock") == (CanonicalClass.BARREN.value, True)
    assert map_raw_label_to_canonical("forest") == (CanonicalClass.FOREST.value, True)
    assert map_raw_label_to_canonical("trees") == (CanonicalClass.FOREST.value, True)
    assert map_raw_label_to_canonical("urban") == (CanonicalClass.URBAN.value, True)
    assert map_raw_label_to_canonical("water") == (CanonicalClass.WATER.value, True)
    assert map_raw_label_to_canonical("cloud") == (CanonicalClass.CLOUD.value, True)
    assert map_raw_label_to_canonical("clouds") == (CanonicalClass.CLOUD.value, True)

    # Ambiguity / exclusions
    assert map_raw_label_to_canonical("mixed") == (ExclusionTag.AMBIGUOUS_MIXED.value, False)
    assert map_raw_label_to_canonical("mixed_or_uncertain") == (ExclusionTag.AMBIGUOUS_MIXED.value, False)
    assert map_raw_label_to_canonical("nodata") == (ExclusionTag.EXCLUDED_NODATA_OR_SKIPPED.value, False)
    assert map_raw_label_to_canonical("no_data") == (ExclusionTag.EXCLUDED_NODATA_OR_SKIPPED.value, False)
    assert map_raw_label_to_canonical("skip") == (ExclusionTag.EXCLUDED_NODATA_OR_SKIPPED.value, False)
    assert map_raw_label_to_canonical("skipped") == (ExclusionTag.EXCLUDED_NODATA_OR_SKIPPED.value, False)

    # Invalid / unrecognized strings
    with pytest.raises(ValueError, match="Unrecognized ground truth label"):
        map_raw_label_to_canonical("space_station")

    with pytest.raises(ValueError, match="Invalid non-string label"):
        map_raw_label_to_canonical(12345)  # type: ignore


# ─────────────────────────────────────────────────────────────────────────────
# 2. Split Reservation and Leakage Safeguards Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_split_reservation_logic():
    """Validates assignment of strict evaluation reservations across diverse origins."""
    # 1. Historical GUI tasks: TEST -> LOCKED_TEST
    res = determine_split_reservation(
        source_file="alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv",
        scene_id="manali_aug26_composite.tif",
        original_split="TEST",
        canonical_label="cloud",
        is_valid=True,
    )
    assert res == SplitReservation.LOCKED_TEST

    # 2. Historical GUI tasks: VALIDATION -> HISTORICAL_VALIDATION
    res = determine_split_reservation(
        source_file="alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv",
        scene_id="darjeeling_aug26_composite.tif",
        original_split="VALIDATION",
        canonical_label="forest",
        is_valid=True,
    )
    assert res == SplitReservation.HISTORICAL_VALIDATION

    # 3. Phase 7 Manali March review: must NEVER be marked training candidate!
    res = determine_split_reservation(
        source_file="alpine_explorer/scratch/phase7/human_review_v2_frozen.csv",
        scene_id="manali_mar26_composite.tif",
        original_split="UNASSIGNED",
        canonical_label="snow_ice",
        is_valid=True,
    )
    assert res == SplitReservation.PENDING_SPATIAL_LEAKAGE_AUDIT
    assert res != SplitReservation.TRAINING_CANDIDATE_PENDING_BUFFER

    # 4. Legacy snow candidates: Manali Mar -> PENDING_SPATIAL_LEAKAGE_AUDIT
    res = determine_split_reservation(
        source_file="alpine_explorer/scratch/snow_candidates_human_review.csv",
        scene_id="manali_mar26_composite.tif",
        original_split="UNASSIGNED",
        canonical_label="snow_ice",
        is_valid=True,
    )
    assert res == SplitReservation.PENDING_SPATIAL_LEAKAGE_AUDIT

    # 5. Legacy snow candidates: Munsyari Jan -> TRAINING_CANDIDATE_PENDING_BUFFER
    res = determine_split_reservation(
        source_file="alpine_explorer/scratch/snow_candidates_human_review.csv",
        scene_id="munsyari_jan26_composite.tif",
        original_split="UNASSIGNED",
        canonical_label="snow_ice",
        is_valid=True,
    )
    assert res == SplitReservation.TRAINING_CANDIDATE_PENDING_BUFFER

    # 6. Any skipped, nodata, or mixed record -> EXCLUDED_AMBIGUOUS
    res = determine_split_reservation(
        source_file="alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv",
        scene_id="manali_aug26_composite.tif",
        original_split="TEST",
        canonical_label=ExclusionTag.EXCLUDED_NODATA_OR_SKIPPED.value,
        is_valid=False,
    )
    assert res == SplitReservation.EXCLUDED_AMBIGUOUS


# ─────────────────────────────────────────────────────────────────────────────
# 3. Pydantic Model Validation and Immutability Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_ground_truth_record_pydantic_validation():
    """Validates GroundTruthRecord field validation and immutability."""
    record = GroundTruthRecord(
        patch_id="manali_mar26_composite.tif_100_200",
        source_file="scratch/phase7/human_review_v2_frozen.csv",
        original_scene="manali_mar26_composite.tif",
        canonical_scene_id="manali_mar26_composite.tif",
        original_label="snow_ice",
        canonical_label="snow_ice",
        is_valid_ground_truth=True,
        original_split="UNASSIGNED",
        split_reservation=SplitReservation.PENDING_SPATIAL_LEAKAGE_AUDIT,
        x=100,
        y=200,
        width=224,
        height=224,
        crs="EPSG:32643",
        bounds=(501000.0, 3502000.0, 503240.0, 3504240.0),
        transform=(10.0, 0.0, 500000.0, 0.0, -10.0, 3500000.0),
        notes="Validated sample",
    )

    # Immutability check
    with pytest.raises(ValidationError):
        record.canonical_label = "forest"  # type: ignore

    # Invalid bounds (left >= right)
    with pytest.raises(ValidationError, match="strictly less than"):
        GroundTruthRecord(
            patch_id="p1",
            source_file="f.csv",
            original_scene="s",
            canonical_scene_id="s",
            original_label="forest",
            canonical_label="forest",
            is_valid_ground_truth=True,
            original_split="TEST",
            split_reservation=SplitReservation.LOCKED_TEST,
            x=0,
            y=0,
            width=224,
            height=224,
            crs="EPSG:32643",
            bounds=(500.0, 100.0, 400.0, 200.0),  # left > right
            transform=(10.0, 0.0, 0.0, 0.0, -10.0, 0.0),
        )


# ─────────────────────────────────────────────────────────────────────────────
# 4. Scene Normalization and Coordinate Bounds Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_scene_name_normalization():
    """Validates resolution of informal legacy scene prefixes."""
    assert normalize_scene_name("munsyari_jan26") == "munsyari_jan26_composite.tif"
    assert normalize_scene_name("manali_mar26") == "manali_mar26_composite.tif"
    assert normalize_scene_name("manali_mar26_composite.tif") == "manali_mar26_composite.tif"
    assert normalize_scene_name("darjeeling_aug26.tif") == "darjeeling_aug26_composite.tif"


def test_affine_bounds_calculation():
    """Validates calculation of native UTM bounding boxes from affine transform."""
    # a=10.0, b=0.0, c=500000.0, d=0.0, e=-10.0, f=3500000.0
    transform = (10.0, 0.0, 500000.0, 0.0, -10.0, 3500000.0)
    x, y, w, h = 100, 200, 224, 224

    left, bottom, right, top = compute_patch_bounds(transform, x, y, w, h)
    
    # Expected:
    # x0 = 100 -> X0 = 500000 + 100*10 = 501000
    # x1 = 324 -> X1 = 500000 + 324*10 = 503240
    # y0 = 200 -> Y0 = 3500000 - 200*10 = 3498000
    # y1 = 424 -> Y1 = 3500000 - 424*10 = 3495760
    assert left == 501000.0
    assert right == 503240.0
    assert bottom == 3495760.0
    assert top == 3498000.0
    assert left < right
    assert bottom < top


# ─────────────────────────────────────────────────────────────────────────────
# 5. Registry Querying and Serialization Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_ground_truth_registry_operations(tmp_path: Path):
    """Validates filtering, indexing, and JSON/CSV serialization in GroundTruthRegistry."""
    r1 = GroundTruthRecord(
        patch_id="scene1_0_0",
        source_file="src1.csv",
        original_scene="scene1",
        canonical_scene_id="scene1_composite.tif",
        original_label="snow_ice",
        canonical_label="snow_ice",
        is_valid_ground_truth=True,
        original_split="TEST",
        split_reservation=SplitReservation.LOCKED_TEST,
        x=0,
        y=0,
        width=224,
        height=224,
        crs="EPSG:32643",
        bounds=(10.0, 20.0, 30.0, 40.0),
        transform=(1.0, 0.0, 10.0, 0.0, -1.0, 40.0),
    )
    r2 = GroundTruthRecord(
        patch_id="scene2_100_100",
        source_file="src2.csv",
        original_scene="scene2",
        canonical_scene_id="scene2_composite.tif",
        original_label="forest",
        canonical_label="forest",
        is_valid_ground_truth=True,
        original_split="VALIDATION",
        split_reservation=SplitReservation.HISTORICAL_VALIDATION,
        x=100,
        y=100,
        width=224,
        height=224,
        crs="EPSG:32644",
        bounds=(100.0, 200.0, 300.0, 400.0),
        transform=(1.0, 0.0, 100.0, 0.0, -1.0, 400.0),
    )
    r3 = GroundTruthRecord(
        patch_id="scene3_200_200",
        source_file="src3.csv",
        original_scene="scene3",
        canonical_scene_id="scene3_composite.tif",
        original_label="mixed",
        canonical_label="AMBIGUOUS_MIXED",
        is_valid_ground_truth=False,
        original_split="UNASSIGNED",
        split_reservation=SplitReservation.EXCLUDED_AMBIGUOUS,
        x=200,
        y=200,
        width=224,
        height=224,
        crs="EPSG:32643",
        bounds=(200.0, 300.0, 400.0, 500.0),
        transform=(1.0, 0.0, 200.0, 0.0, -1.0, 500.0),
    )

    registry = GroundTruthRegistry([r1, r2, r3])
    assert len(registry) == 3

    # Queries
    assert registry.get_by_id("scene1_0_0") == r1
    assert registry.get_by_id("nonexistent") is None
    assert len(registry.get_locked_test_records()) == 1
    assert registry.get_locked_test_records()[0].patch_id == "scene1_0_0"
    assert len(registry.get_historical_validation_records()) == 1
    assert len(registry.get_excluded_records()) == 1

    # Audit summary
    summary = registry.compute_audit_summary()
    assert summary.total_records == 3
    assert summary.pure_ground_truth_count == 2
    assert summary.excluded_or_ambiguous_count == 1
    assert summary.class_distribution["snow_ice"] == 1
    assert summary.class_distribution["forest"] == 1
    assert summary.class_distribution["AMBIGUOUS_MIXED"] == 1

    # JSON Round-trip
    json_path = tmp_path / "test_labels.json"
    registry.to_json(json_path)
    loaded_json = GroundTruthRegistry.from_json(json_path)
    assert len(loaded_json) == 3
    assert loaded_json.get_by_id("scene1_0_0") == r1

    # CSV Round-trip
    csv_path = tmp_path / "test_labels.csv"
    registry.to_csv(csv_path)
    loaded_csv = GroundTruthRegistry.from_csv(csv_path)
    assert len(loaded_csv) == 3
    rec1_loaded = loaded_csv.get_by_id("scene1_0_0")
    assert rec1_loaded is not None
    assert rec1_loaded.patch_id == r1.patch_id
    assert rec1_loaded.bounds == r1.bounds


# ─────────────────────────────────────────────────────────────────────────────
# 6. Cryptographic Source Integrity Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_source_csv_cryptographic_hashes():
    """Asserts cryptographic SHA256 integrity of frozen human review CSV and baseline model checkpoint."""
    repo_root = Path(__file__).resolve().parent.parent

    # 1. human_review_v2_frozen.csv
    frozen_csv = repo_root / "alpine_explorer" / "scratch" / "phase7" / "human_review_v2_frozen.csv"
    assert frozen_csv.exists(), "human_review_v2_frozen.csv must exist"
    sha = compute_sha256(frozen_csv)
    expected_sha = "f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf"
    assert sha.lower() == expected_sha.lower(), (
        f"Cryptographic hash mismatch for frozen reviews: expected {expected_sha}, got {sha}"
    )

    # 2. Phase 6.4 baseline model checkpoint best_model.pt (113,121,306 bytes)
    checkpoint_b = (
        repo_root
        / "alpine_explorer"
        / "scratch"
        / "phase6_4"
        / "checkpoints_b"
        / "best_model.pt"
    )
    assert checkpoint_b.exists(), "Phase 6.4 checkpoint best_model.pt must exist"
    assert checkpoint_b.stat().st_size == 113_121_306, (
        f"Phase 6.4 checkpoint size mismatch: expected 113,121,306 bytes, got {checkpoint_b.stat().st_size}"
    )

    # 3. Static verification method
    integrity_results = GroundTruthRegistry.verify_source_integrity(repo_root)
    assert integrity_results.get("human_review_v2_frozen.csv_sha256") is True
    assert integrity_results.get("phase6_4_checkpoint_b_size") is True
