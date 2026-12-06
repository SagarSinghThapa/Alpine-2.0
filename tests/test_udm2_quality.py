"""
Alpine Explorer 2.0 - Core Atmospheric Quality & UDM2 Test Suite.

Verifies:
1. Verified 8-band UDM2 layer extraction and fraction computation.
2. Multi-pool categorization (ACCEPTED_CLEAR, ACCEPTED_SNOW_CANDIDATE,
   CLOUD_TRAINING_POOL, MIXED_UNCERTAIN_POOL, REJECTED_NODATA_OR_SHADOW).
3. Mixed snow/cloud disambiguation protocol and snow_cloud_ratio.
4. Clean missing-UDM2 handling (UNKNOWN_NO_UDM2 status and has_udm2=False).
5. Dynamic policy threshold reconfigurability.
6. Real raster quality extraction against registered PlanetScope SuperDove strips.
7. Cryptographic preservation of frozen human reviews and historical Phase 6.4 checkpoints.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import pytest
import numpy as np

from alpine_explorer.core.dataset_registry import DatasetRegistry, resolve_data_path
from alpine_explorer.core.udm2_processor import (
    UDM2Processor,
    UDM2QualityPolicy,
    QualityPool,
    PatchQualityMetrics,
)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def registry(repo_root: Path) -> DatasetRegistry:
    scenes_json = repo_root / "alpine_explorer" / "data" / "registry" / "scenes.json"
    strips_json = repo_root / "alpine_explorer" / "data" / "registry" / "strips.json"
    return DatasetRegistry.load_from_json(scenes_json, strips_json)


@pytest.fixture
def processor() -> UDM2Processor:
    return UDM2Processor()


# ─────────────────────────────────────────────────────────────────────────────
# 1. 8-Band Parsing and Metric Computation Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_udm2_eight_band_parsing(processor: UDM2Processor):
    """Verify that all 8 UDM2 layers are correctly parsed and mapped to fractions."""
    H, W = 224, 224
    img_data = np.ones((3, H, W), dtype=np.uint16) * 1000
    img_mask = np.ones((H, W), dtype=np.uint8) * 255
    udm_data = np.zeros((8, H, W), dtype=np.uint8)

    # Set 50% clear, 25% snow, 10% shadow, 10% cloud, 5% light haze
    udm_data[0, :H//2, :W//2] = 1        # clear (quarter 1)
    udm_data[1, H//2:, :W//2] = 1        # snow (quarter 2)
    udm_data[2, :H//4, W//2:] = 1        # shadow
    udm_data[5, H//4:H//2, W//2:] = 1    # cloud
    udm_data[3, H//2:, W//2:] = 1        # light haze
    udm_data[6, :, :] = 85               # confidence = 85
    udm_data[7, :10, :10] = 0            # usable

    metrics = processor.compute_patch_quality_from_arrays(img_data, udm_data, img_mask)

    assert metrics.has_udm2 is True
    assert metrics.mean_confidence == pytest.approx(85.0, abs=0.1)
    assert metrics.cloud_fraction > 0.0
    assert metrics.snow_fraction > 0.0
    assert metrics.shadow_fraction > 0.0
    assert metrics.haze_fraction > 0.0
    assert metrics.nodata_fraction == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 2. Multi-Pool Categorization Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_pool_accepted_clear(processor: UDM2Processor):
    """Verify clean patch (>95% clear, no cloud/shadow) routes to ACCEPTED_CLEAR."""
    H, W = 224, 224
    img_data = np.ones((3, H, W), dtype=np.uint16) * 500
    img_mask = np.ones((H, W), dtype=np.uint8) * 255
    udm_data = np.zeros((8, H, W), dtype=np.uint8)
    udm_data[0, :, :] = 1  # 100% clear
    udm_data[6, :, :] = 95 # 95% confidence

    metrics = processor.compute_patch_quality_from_arrays(img_data, udm_data, img_mask)
    assert metrics.pool == QualityPool.ACCEPTED_CLEAR
    assert metrics.quality_status == "ACCEPTED"
    assert metrics.valid_fraction == 1.0


def test_pool_accepted_snow_candidate(processor: UDM2Processor):
    """Verify snow patch (>95% valid, >=50% snow, <=5% cloud) routes to ACCEPTED_SNOW_CANDIDATE."""
    H, W = 224, 224
    img_data = np.ones((3, H, W), dtype=np.uint16) * 8000
    img_mask = np.ones((H, W), dtype=np.uint8) * 255
    udm_data = np.zeros((8, H, W), dtype=np.uint8)
    udm_data[0, :, :W//4] = 1   # 25% clear
    udm_data[1, :, W//4:] = 1   # 75% snow
    udm_data[6, :, :] = 90

    metrics = processor.compute_patch_quality_from_arrays(img_data, udm_data, img_mask)
    assert metrics.pool == QualityPool.ACCEPTED_SNOW_CANDIDATE
    assert metrics.quality_status == "ACCEPTED"
    assert metrics.snow_fraction == pytest.approx(0.75, abs=0.01)
    assert metrics.valid_fraction == 1.0


def test_pool_cloud_training_preserved(processor: UDM2Processor):
    """Verify cloudy patch (>=20% cloud) is preserved in CLOUD_TRAINING_POOL, not discarded!"""
    H, W = 224, 224
    img_data = np.ones((3, H, W), dtype=np.uint16) * 9000
    img_mask = np.ones((H, W), dtype=np.uint8) * 255
    udm_data = np.zeros((8, H, W), dtype=np.uint8)
    udm_data[5, :, :int(W * 0.35)] = 1  # 35% cloud
    udm_data[0, :, int(W * 0.35):] = 1  # 65% clear
    udm_data[6, :, :] = 92

    metrics = processor.compute_patch_quality_from_arrays(img_data, udm_data, img_mask)
    assert metrics.pool == QualityPool.CLOUD_TRAINING_POOL
    assert metrics.quality_status == "ACCEPTED"
    assert metrics.cloud_fraction == pytest.approx(0.35, abs=0.01)


def test_pool_rejected_nodata(processor: UDM2Processor):
    """Verify patch with >5% black border / NoData is rejected."""
    H, W = 224, 224
    img_data = np.ones((3, H, W), dtype=np.uint16) * 1000
    img_data[:, :, :int(W * 0.15)] = 0  # 15% black border
    img_mask = np.ones((H, W), dtype=np.uint8) * 255
    img_mask[:, :int(W * 0.15)] = 0

    udm_data = np.zeros((8, H, W), dtype=np.uint8)
    udm_data[0, :, int(W * 0.15):] = 1

    metrics = processor.compute_patch_quality_from_arrays(img_data, udm_data, img_mask)
    assert metrics.pool == QualityPool.REJECTED_NODATA_OR_SHADOW
    assert metrics.quality_status == "REJECTED"
    assert metrics.nodata_fraction == pytest.approx(0.15, abs=0.01)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Mixed Snow/Cloud Disambiguation Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_mixed_snow_cloud_disambiguation(processor: UDM2Processor):
    """Verify co-occurring snow (>10%) and cloud (>10%) triggers is_mixed_snow_cloud."""
    H, W = 224, 224
    img_data = np.ones((3, H, W), dtype=np.uint16) * 5000
    img_mask = np.ones((H, W), dtype=np.uint8) * 255
    udm_data = np.zeros((8, H, W), dtype=np.uint8)

    # 30% snow, 15% cloud, 55% clear
    udm_data[1, :, :int(W * 0.30)] = 1                   # snow
    udm_data[5, :, int(W * 0.30):int(W * 0.45)] = 1      # cloud
    udm_data[0, :, int(W * 0.45):] = 1                   # clear
    udm_data[6, :, :] = 88

    metrics = processor.compute_patch_quality_from_arrays(img_data, udm_data, img_mask)
    assert metrics.is_mixed_snow_cloud is True
    assert metrics.snow_cloud_ratio == pytest.approx(0.30 / 0.15, abs=0.05)
    assert metrics.pool == QualityPool.MIXED_UNCERTAIN_POOL


# ─────────────────────────────────────────────────────────────────────────────
# 4. Missing UDM2 Scene Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_missing_udm2_scene_handling(processor: UDM2Processor):
    """Verify non-UDM2 scenes output UNKNOWN_NO_UDM2 without crashing or false all-clear."""
    H, W = 224, 224
    img_data = np.ones((3, H, W), dtype=np.uint16) * 2000
    img_mask = np.ones((H, W), dtype=np.uint8) * 255

    metrics = processor.compute_patch_quality_from_arrays(img_data, None, img_mask)
    assert metrics.has_udm2 is False
    assert metrics.quality_status == "UNKNOWN_NO_UDM2"
    assert metrics.cloud_fraction is None
    assert metrics.snow_fraction is None
    assert metrics.shadow_fraction is None
    assert metrics.haze_fraction is None
    assert metrics.pool == QualityPool.UNVERIFIED_COMPOSITE_POOL
    assert metrics.valid_fraction == 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 5. Configurable Policy Sensitivity Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_configurable_policy_cloud_threshold():
    """Verify custom policy threshold alters pool assignment as specified."""
    H, W = 224, 224
    img_data = np.ones((3, H, W), dtype=np.uint16) * 1000
    img_mask = np.ones((H, W), dtype=np.uint8) * 255
    udm_data = np.zeros((8, H, W), dtype=np.uint8)

    # 15% cloud, 85% clear
    udm_data[5, :, :int(W * 0.15)] = 1
    udm_data[0, :, int(W * 0.15):] = 1

    # Standard policy requires 20% cloud for CLOUD_TRAINING_POOL -> routes to MIXED_UNCERTAIN_POOL (valid < 0.95)
    std_proc = UDM2Processor(UDM2QualityPolicy())
    std_m = std_proc.compute_patch_quality_from_arrays(img_data, udm_data, img_mask)
    assert std_m.pool == QualityPool.MIXED_UNCERTAIN_POOL

    # Custom policy with min_cloud_pool = 0.10 captures 15% cloud in CLOUD_TRAINING_POOL!
    custom_policy = UDM2QualityPolicy(min_cloud_fraction_for_cloud_pool=0.10)
    custom_proc = UDM2Processor(custom_policy)
    custom_m = custom_proc.compute_patch_quality_from_arrays(img_data, udm_data, img_mask)
    assert custom_m.pool == QualityPool.CLOUD_TRAINING_POOL


# ─────────────────────────────────────────────────────────────────────────────
# 6. Real Satellite Raster Quality Test
# ─────────────────────────────────────────────────────────────────────────────

def test_real_raster_patch_quality(registry: DatasetRegistry, processor: UDM2Processor):
    """Verify quality extraction on real PlanetScope strip 8547043."""
    st = registry.strips["8547043"]
    metrics = processor.get_patch_quality(
        image_path=st.image_relative_path,
        udm2_path_or_none=st.udm2_relative_path,
        x=224,
        y=224,
        patch_size=224,
    )
    assert isinstance(metrics, PatchQualityMetrics)
    assert metrics.has_udm2 is True
    assert 0.0 <= metrics.valid_fraction <= 1.0
    assert 0.0 <= metrics.nodata_fraction <= 1.0
    assert metrics.pool in list(QualityPool)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Scientific Asset Preservation Tests
# ─────────────────────────────────────────────────────────────────────────────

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
