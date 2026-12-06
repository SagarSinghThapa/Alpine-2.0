"""
Unit test suite for SpatialBufferEngine, Distance Metrics, and
Temporal Partitioning (Phase 5 Wave 1).
"""

import json
from pathlib import Path
import pytest

from alpine_explorer.core.dataset_splitter import (
    SeasonRegime,
    SplitTier,
    PatchCentroid,
    SpatialBufferEngine,
    haversine_distance,
    utm_euclidean_distance,
    compute_patch_centroid,
    get_season_for_date,
    partition_superdove_strips,
)
from alpine_explorer.core.dataset_registry import compute_sha256


# ─────────────────────────────────────────────────────────────────────────────
# 1. Distance Metric Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_haversine_distance_accuracy():
    """Validates great-circle Haversine distance against known geographic coordinates."""
    # Manali (32.2396 N, 77.1887 E) to Munsyari (30.0667 N, 80.2333 E)
    d = haversine_distance(32.2396, 77.1887, 30.0667, 80.2333)
    # Expected distance: ~378 km (between 370 and 385 km)
    assert 370_000.0 <= d <= 385_000.0, f"Expected ~378 km, got {d/1000.0:.2f} km"

    # Zero distance for identical points
    assert haversine_distance(32.0, 77.0, 32.0, 77.0) == 0.0


def test_utm_euclidean_distance():
    """Validates exact planar Euclidean calculation in projected meters."""
    # 3-4-5 right triangle: dx = 3,000m, dy = 4,000m -> dist = 5,000m
    x1, y1 = 500_000.0, 3_500_000.0
    x2, y2 = 503_000.0, 3_504_000.0
    d = utm_euclidean_distance(x1, y1, x2, y2)
    assert abs(d - 5000.0) < 1e-6


def test_patch_centroid_calculation():
    """Validates centroid derivation and WGS84 transform."""
    bounds = (500_000.0, 3_500_000.0, 502_240.0, 3_502_240.0)
    crs = "EPSG:32643"
    centroid = compute_patch_centroid(bounds, crs, patch_id="p1", scene_id="s1")

    assert centroid.patch_id == "p1"
    assert centroid.x_utm == 501_120.0
    assert centroid.y_utm == 3_501_120.0
    # Lat in northern India / Himalayas (~31.6 deg N)
    assert 30.0 <= centroid.lat <= 33.0
    assert 74.0 <= centroid.lon <= 79.0


# ─────────────────────────────────────────────────────────────────────────────
# 2. Spatial Buffer Filtering Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_ckdtree_buffer_filtering_intra_zone():
    """
    Asserts SpatialBufferEngine correctly identifies candidates under 2.0 km
    as quarantined and preserves candidates at or above 2.0 km.
    """
    eval_c = PatchCentroid(
        patch_id="eval_1",
        scene_id="manali_aug26_composite.tif",
        crs="EPSG:32643",
        x_utm=500_000.0,
        y_utm=3_500_000.0,
        lat=31.64,
        lon=77.01,
    )

    # Candidate 1: 1,000m away (violation)
    cand_viol = PatchCentroid(
        patch_id="cand_viol",
        scene_id="manali_jan26_composite.tif",
        crs="EPSG:32643",
        x_utm=500_000.0,
        y_utm=3_501_000.0,  # dy = 1,000m
        lat=31.65,
        lon=77.01,
    )

    # Candidate 2: 2,500m away (valid)
    cand_valid = PatchCentroid(
        patch_id="cand_valid",
        scene_id="manali_jan26_composite.tif",
        crs="EPSG:32643",
        x_utm=500_000.0,
        y_utm=3_502_500.0,  # dy = 2,500m
        lat=31.66,
        lon=77.01,
    )

    engine = SpatialBufferEngine([eval_c])
    valid_ids, quarantined_ids, min_dists = engine.find_buffer_violations(
        [cand_viol, cand_valid], buffer_meters=2000.0
    )

    assert "cand_viol" in quarantined_ids
    assert "cand_valid" in valid_ids
    assert min_dists["cand_viol"] == 1000.0
    assert min_dists["cand_valid"] == 2500.0


def test_cross_zone_geodesic_buffer_filtering():
    """Asserts cross-zone candidates (e.g. Munsyari vs Manali) are correctly calculated via Haversine."""
    eval_manali = PatchCentroid(
        patch_id="eval_manali",
        scene_id="manali_aug26_composite.tif",
        crs="EPSG:32643",
        x_utm=700_000.0,
        y_utm=3_560_000.0,
        lat=32.2396,
        lon=77.1887,
    )

    cand_munsyari = PatchCentroid(
        patch_id="cand_munsyari",
        scene_id="munsyari_jan26_composite.tif",
        crs="EPSG:32644",
        x_utm=600_000.0,
        y_utm=3_300_000.0,
        lat=30.0667,
        lon=80.2333,
    )

    engine = SpatialBufferEngine([eval_manali])
    valid_ids, quarantined_ids, min_dists = engine.find_buffer_violations(
        [cand_munsyari], buffer_meters=2000.0
    )

    assert "cand_munsyari" in valid_ids
    assert "cand_munsyari" not in quarantined_ids
    # Measured distance > 300 km
    assert min_dists["cand_munsyari"] > 300_000.0


def test_pairwise_distance_matrix():
    """Validates compute_pairwise_distance_matrix summary metrics."""
    set_a = [
        PatchCentroid(patch_id="a1", scene_id="s1", crs="EPSG:32643", x_utm=0.0, y_utm=0.0, lat=30.0, lon=77.0),
        PatchCentroid(patch_id="a2", scene_id="s1", crs="EPSG:32643", x_utm=0.0, y_utm=5000.0, lat=30.05, lon=77.0),
    ]
    set_b = [
        PatchCentroid(patch_id="b1", scene_id="s2", crs="EPSG:32643", x_utm=0.0, y_utm=1000.0, lat=30.01, lon=77.0),
    ]

    result = SpatialBufferEngine.compute_pairwise_distance_matrix(set_a, set_b)
    # Distance a1 to b1 is 1000m (violation)
    # Distance a2 to b1 is 4000m
    assert result.min_distance_meters == 1000.0
    assert result.mean_distance_meters == 2500.0
    assert result.pair_count == 2
    assert result.violations_under_2km == 1
    assert result.closest_pair == ("a1", "b1")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Whole-Strip Partitioning & Seasonal Stratification Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_whole_strip_partitioning():
    """Asserts SuperDove strips are partitioned at whole-strip level into 6 train and 3 eval."""
    repo_root = Path(__file__).resolve().parent.parent
    strips_path = repo_root / "alpine_explorer" / "data" / "registry" / "strips.json"
    assert strips_path.exists()

    with open(strips_path, "r", encoding="utf-8") as f:
        strips_data = json.load(f)

    train_ids, eval_ids = partition_superdove_strips(strips_data)

    assert len(train_ids) == 6, f"Expected 6 training strips, got {len(train_ids)}"
    assert len(eval_ids) == 3, f"Expected 3 evaluation strips, got {len(eval_ids)}"
    assert set(train_ids).isdisjoint(set(eval_ids)), "Training and evaluation strip IDs must be disjoint"

    # Specific holdouts verified
    assert "8808917" in eval_ids  # May 27 Spring Thaw holdout
    assert "8618452" in eval_ids  # Feb 23 Late Winter holdout
    assert "8547147" in eval_ids  # Jan 21 Deep Winter holdout


def test_seasonal_regime_mapping():
    """Validates mapping of acquisition dates to 4 seasonal regimes."""
    assert get_season_for_date("2026-01-21") == SeasonRegime.WINTER
    assert get_season_for_date("2026-02-23") == SeasonRegime.WINTER
    assert get_season_for_date("2026-03-26") == SeasonRegime.SPRING_TRANSITION
    assert get_season_for_date("2026-05-27") == SeasonRegime.SPRING_TRANSITION
    assert get_season_for_date("2026-08-26") == SeasonRegime.MONSOON_SUMMER
    assert get_season_for_date("2026-10-26") == SeasonRegime.AUTUMN_CLEAR


# ─────────────────────────────────────────────────────────────────────────────
# 4. Cryptographic Asset Preservation Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_source_files_cryptographic_integrity():
    """Asserts baseline assets and frozen review CSVs remain completely unmodified."""
    repo_root = Path(__file__).resolve().parent.parent

    frozen_csv = repo_root / "alpine_explorer" / "scratch" / "phase7" / "human_review_v2_frozen.csv"
    assert frozen_csv.exists()
    assert compute_sha256(frozen_csv) == "f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf"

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
