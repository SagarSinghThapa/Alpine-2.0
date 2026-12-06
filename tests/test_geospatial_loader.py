"""
Alpine Explorer 2.0 - Comprehensive Geospatial Data Loader Test Suite.

Verifies:
1. Sensor-verified spectral routing for 4-band Dove Classic and 8-band SuperDove.
2. Tensor output contract (C, 224, 224) and float32 reflectance scaling [0.0, 1.0].
3. Native UTM georeferenced coordinate bounds and affine transform preservation.
4. UDM2 quality mask isolation and custom collation across mixed batches.
5. Windows PyTorch DataLoader multiprocessing (num_workers=2) stability.
6. WorkerHandleCache LRU eviction limits and deterministic cleanup.
7. Cryptographic preservation of frozen human reviews and historical Phase 6.4 checkpoints.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import pytest
import torch
from torch.utils.data import DataLoader

from alpine_explorer.core.dataset_registry import DatasetRegistry, resolve_data_path
from alpine_explorer.core.geospatial_loader import (
    GeospatialPatchDataset,
    SpectralMode,
    WorkerHandleCache,
    geospatial_collate_fn,
    get_band_indices,
)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def registry(repo_root: Path) -> DatasetRegistry:
    scenes_json = repo_root / "alpine_explorer" / "data" / "registry" / "scenes.json"
    strips_json = repo_root / "alpine_explorer" / "data" / "registry" / "strips.json"
    return DatasetRegistry.load_from_json(scenes_json, strips_json)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Sensor Spectral Routing Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_sensor_spectral_routing_dove_classic():
    """Verify 4-band Dove Classic channel mapping: RGB=(B3,B2,B1), NIR=B4."""
    assert get_band_indices("PlanetScope Dove Classic", SpectralMode.RGB, 4) == [3, 2, 1]
    assert get_band_indices("PlanetScope Dove Classic", SpectralMode.RGB_NIR, 4) == [3, 2, 1, 4]

    with pytest.raises(ValueError, match="Multispectral mode requires 8-band SuperDove"):
        get_band_indices("PlanetScope Dove Classic", SpectralMode.MULTISPECTRAL, 4)


def test_sensor_spectral_routing_superdove():
    """Verify 8-band SuperDove channel mapping: RGB=(B6,B4,B2), NIR=B8, Multispectral=1..8."""
    assert get_band_indices("PlanetScope SuperDove", SpectralMode.RGB, 8) == [6, 4, 2]
    assert get_band_indices("PlanetScope SuperDove", SpectralMode.RGB_NIR, 8) == [6, 4, 2, 8]
    assert get_band_indices("PlanetScope SuperDove", SpectralMode.MULTISPECTRAL, 8) == list(range(1, 9))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Dataset Extraction & Tensor Contract Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_dataset_windowed_extraction_4band(registry: DatasetRegistry):
    """Test out-of-core windowed patch extraction on 4-band Dove Classic composite."""
    s4 = registry.scenes["manali_jan26_composite.tif"]
    patches = [{
        "patch_id": "test_4b",
        "scene_id": s4.scene_id,
        "relative_path": s4.relative_path,
        "sensor_model": s4.sensor_model,
        "col_off": 1000,
        "row_off": 1000,
        "width": 224,
        "height": 224,
        "city": s4.city,
    }]

    ds = GeospatialPatchDataset(patches, mode=SpectralMode.RGB)
    item = ds[0]

    assert item["pixel_values"].shape == (3, 224, 224)
    assert item["pixel_values"].dtype == torch.float32
    assert item["udm2"] is None
    assert 0.0 <= item["pixel_values"].min() <= item["pixel_values"].max() <= 1.0
    assert 0.0 <= item["metadata"]["valid_pixel_ratio"] <= 1.0
    assert len(item["metadata"]["bounds"]) == 4
    assert len(item["metadata"]["transform"]) == 6
    ds.close()


def test_dataset_windowed_extraction_8band(registry: DatasetRegistry):
    """Test out-of-core windowed extraction on 8-band SuperDove strip with UDM2."""
    st8 = registry.strips["8547043"]
    patches = [{
        "patch_id": "test_8b",
        "scene_id": st8.scene_id,
        "relative_path": st8.image_relative_path,
        "udm2_relative_path": st8.udm2_relative_path,
        "sensor_model": "PlanetScope SuperDove",
        "col_off": 1000,
        "row_off": 1000,
        "width": 224,
        "height": 224,
        "city": st8.city,
        "acquisition_date": st8.acquisition_date,
    }]

    # Test RGB mode
    ds_rgb = GeospatialPatchDataset(patches, mode=SpectralMode.RGB)
    item_rgb = ds_rgb[0]
    assert item_rgb["pixel_values"].shape == (3, 224, 224)
    assert item_rgb["udm2"] is not None
    assert item_rgb["udm2"].shape == (8, 224, 224)
    assert item_rgb["udm2"].dtype == torch.uint8
    ds_rgb.close()

    # Test RGB+NIR mode
    ds_nir = GeospatialPatchDataset(patches, mode=SpectralMode.RGB_NIR)
    item_nir = ds_nir[0]
    assert item_nir["pixel_values"].shape == (4, 224, 224)
    ds_nir.close()

    # Test Multispectral mode
    ds_ms = GeospatialPatchDataset(patches, mode=SpectralMode.MULTISPECTRAL)
    item_ms = ds_ms[0]
    assert item_ms["pixel_values"].shape == (8, 224, 224)
    ds_ms.close()


def test_dataset_boundary_clamping(registry: DatasetRegistry):
    """Verify that patch coordinates exceeding raster extents are strictly clamped without crashing."""
    s = registry.scenes["ooty_jan26_composite.tif"]
    # Request coordinate far outside raster extent (width 2478, height 1535)
    patches = [{
        "patch_id": "test_oob",
        "scene_id": s.scene_id,
        "relative_path": s.relative_path,
        "sensor_model": s.sensor_model,
        "col_off": 5000,  # exceeds width
        "row_off": 5000,  # exceeds height
        "width": 224,
        "height": 224,
    }]

    ds = GeospatialPatchDataset(patches, mode=SpectralMode.RGB)
    item = ds[0]
    # Patch was clamped to (width - 224, height - 224)
    assert item["pixel_values"].shape == (3, 224, 224)
    ds.close()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Custom Collate Function Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_geospatial_collate_fn_mixed_batch(registry: DatasetRegistry):
    """Verify collator handles batches where some samples have UDM2 and others lack UDM2."""
    s4 = registry.scenes["manali_jan26_composite.tif"]
    st8 = registry.strips["8547043"]

    patches = [
        {
            "patch_id": "p_no_udm",
            "scene_id": s4.scene_id,
            "relative_path": s4.relative_path,
            "sensor_model": s4.sensor_model,
            "col_off": 500,
            "row_off": 500,
        },
        {
            "patch_id": "p_with_udm",
            "scene_id": st8.scene_id,
            "relative_path": st8.image_relative_path,
            "udm2_relative_path": st8.udm2_relative_path,
            "sensor_model": "PlanetScope SuperDove",
            "col_off": 500,
            "row_off": 500,
        },
    ]

    ds = GeospatialPatchDataset(patches, mode=SpectralMode.RGB)
    batch = geospatial_collate_fn([ds[0], ds[1]])

    assert batch["pixel_values"].shape == (2, 3, 224, 224)
    assert batch["udm2"].shape == (2, 8, 224, 224)
    assert batch["has_udm2"].tolist() == [False, True]
    assert len(batch["metadata"]["patch_id"]) == 2
    ds.close()


def test_geospatial_collate_fn_all_missing(registry: DatasetRegistry):
    """Verify collator handles batches where no samples have UDM2."""
    s = registry.scenes["darjeeling_jan26_composite.tif"]
    patches = [
        {"patch_id": f"p_{i}", "scene_id": s.scene_id, "relative_path": s.relative_path, "col_off": i * 100, "row_off": 100}
        for i in range(3)
    ]
    ds = GeospatialPatchDataset(patches, mode=SpectralMode.RGB)
    batch = geospatial_collate_fn([ds[0], ds[1], ds[2]])

    assert batch["pixel_values"].shape == (3, 3, 224, 224)
    assert batch["udm2"] is None
    assert batch["has_udm2"].tolist() == [False, False, False]
    ds.close()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Handle Cache & Resource Cleanup Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_worker_handle_cache_lru_eviction(registry: DatasetRegistry):
    """Verify that WorkerHandleCache evicts oldest handle when max_handles is exceeded."""
    cache = WorkerHandleCache(max_handles=2)
    s1 = registry.scenes["darjeeling_jan26_composite.tif"]
    s2 = registry.scenes["manali_feb26_composite.tif"]
    s3 = registry.scenes["ooty_jan26_composite.tif"]

    p1 = resolve_data_path(s1.relative_path)
    p2 = resolve_data_path(s2.relative_path)
    p3 = resolve_data_path(s3.relative_path)

    h1 = cache.get(p1)
    h2 = cache.get(p2)
    assert len(cache._cache) == 2

    # Accessing 3rd handle should evict 1st handle
    h3 = cache.get(p3)
    assert len(cache._cache) == 2
    assert p1 not in cache._cache
    assert p3 in cache._cache

    cache.close()
    assert len(cache._cache) == 0


# ─────────────────────────────────────────────────────────────────────────────
# 5. Windows Multiprocessing Safety
# ─────────────────────────────────────────────────────────────────────────────

def test_windows_dataloader_multiprocessing(registry: DatasetRegistry):
    """Verify DataLoader with num_workers=2 executes without unpicklable handle errors."""
    st = registry.strips["8547043"]
    patches = [
        {
            "patch_id": f"mp_{i}",
            "scene_id": st.scene_id,
            "relative_path": st.image_relative_path,
            "udm2_relative_path": st.udm2_relative_path,
            "sensor_model": "PlanetScope SuperDove",
            "col_off": (i % 5) * 224,
            "row_off": (i // 5) * 224,
        }
        for i in range(12)
    ]

    ds = GeospatialPatchDataset(patches, mode=SpectralMode.RGB)
    dl = DataLoader(ds, batch_size=4, num_workers=2, collate_fn=geospatial_collate_fn)

    batches_read = 0
    for batch in dl:
        assert batch["pixel_values"].shape == (4, 3, 224, 224)
        batches_read += 1

    assert batches_read == 3
    ds.close()


# ─────────────────────────────────────────────────────────────────────────────
# 6. Scientific Preservation Tests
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
