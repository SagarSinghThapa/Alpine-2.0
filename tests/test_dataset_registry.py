"""
Alpine Explorer 2.0 - Comprehensive Dataset Registry Test Suite.

Verifies:
1. Path resolution safety (preventing duplicate 'satellite_data/' segments).
2. Pydantic v2 model immutability and schema validations.
3. Duplicate scene policy and split isolation enforcement (Manali March vs April).
4. SuperDove strip catalog and independent UDM2 alignment.
5. Date provenance and explicit handling of unknown metadata.
6. Incremental registration API.
7. Cryptographic hash integrity regressions (Composites, Strips, Human Labels, Checkpoints).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import pytest
from pydantic import ValidationError

from alpine_explorer.core.dataset_registry import (
    BoundingBox,
    DateProvenance,
    DatasetRegistry,
    RasterHeader,
    SceneRecord,
    StripRecord,
    compute_sha256,
    inspect_raster_header,
    resolve_data_path,
    verify_udm2_alignment,
)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def registry(repo_root: Path) -> DatasetRegistry:
    scenes_json = repo_root / "alpine_explorer" / "data" / "registry" / "scenes.json"
    strips_json = repo_root / "alpine_explorer" / "data" / "registry" / "strips.json"
    assert scenes_json.exists(), f"Missing scenes.json at {scenes_json}"
    assert strips_json.exists(), f"Missing strips.json at {strips_json}"
    return DatasetRegistry.load_from_json(scenes_json, strips_json)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Path Resolution Safety
# ─────────────────────────────────────────────────────────────────────────────

def test_path_resolution_safety(repo_root: Path):
    """Verify that redundant 'satellite_data/' path segments are safely stripped."""
    p1 = resolve_data_path("satellite_data/manali/2026/03_mar/manali_mar26_composite.tif")
    p2 = resolve_data_path("manali/2026/03_mar/manali_mar26_composite.tif")
    p3 = resolve_data_path(r"satellite_data\manali\2026\03_mar\manali_mar26_composite.tif")

    assert p1 == p2, f"Path collision: {p1} != {p2}"
    assert p1 == p3, f"Windows path delimiter mismatch: {p1} != {p3}"
    assert "satellite_data/satellite_data" not in str(p1).replace("\\", "/")
    assert p1.name == "manali_mar26_composite.tif"


def test_path_resolution_custom_dir(tmp_path: Path):
    """Verify that custom data_dir overrides are respected."""
    custom_root = tmp_path / "custom_data"
    custom_root.mkdir()
    resolved = resolve_data_path("manali/scene.tif", data_dir=custom_root)
    assert resolved == (custom_root / "manali" / "scene.tif").resolve()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Pydantic Model Immutability & Validation Rules
# ─────────────────────────────────────────────────────────────────────────────

def test_pydantic_immutability(registry: DatasetRegistry):
    """Verify that SceneRecord and StripRecord are strictly immutable."""
    scene = registry.scenes["manali_mar26_composite.tif"]
    with pytest.raises(ValidationError):
        scene.bands = 4  # type: ignore

    with pytest.raises(ValidationError):
        scene.is_duplicate = True  # type: ignore

    strip = next(iter(registry.strips.values()))
    with pytest.raises(ValidationError):
        strip.bands = 4  # type: ignore


def test_pydantic_validation_rules():
    """Verify that invalid band counts, invalid SHA256, or invalid duplicate states raise errors."""
    bbox = BoundingBox(left=0, bottom=0, right=10, top=10)
    transform = (3.0, 0.0, 0.0, 0.0, -3.0, 0.0)

    # 1. Invalid bands (must be 4 or 8)
    with pytest.raises(ValidationError):
        SceneRecord(
            scene_id="invalid",
            filename="invalid.tif",
            relative_path="invalid.tif",
            city="manali",
            bands=3,  # Invalid
            width=100,
            height=100,
            crs="EPSG:32643",
            transform=transform,
            bounds=bbox,
            sha256="a" * 64,
        )

    # 2. Invalid SHA256 hex length
    with pytest.raises(ValidationError):
        SceneRecord(
            scene_id="invalid",
            filename="invalid.tif",
            relative_path="invalid.tif",
            city="manali",
            bands=8,
            width=100,
            height=100,
            crs="EPSG:32643",
            transform=transform,
            bounds=bbox,
            sha256="short_hash",
        )

    # 3. Inconsistent duplicate configuration (is_duplicate=True but duplicate_of is None)
    with pytest.raises(ValidationError):
        SceneRecord(
            scene_id="invalid",
            filename="invalid.tif",
            relative_path="invalid.tif",
            city="manali",
            bands=8,
            width=100,
            height=100,
            crs="EPSG:32643",
            transform=transform,
            bounds=bbox,
            sha256="a" * 64,
            is_duplicate=True,
            duplicate_of=None,  # Inconsistent
        )


# ─────────────────────────────────────────────────────────────────────────────
# 3. Duplicate Detection & Split Isolation Policy (D-02)
# ─────────────────────────────────────────────────────────────────────────────

def test_duplicate_scene_policy(registry: DatasetRegistry):
    """
    Verify that Manali March and April are registered as duplicates,
    share the same SHA256 digest, and April is excluded from splits.
    """
    mar = registry.scenes["manali_mar26_composite.tif"]
    apr = registry.scenes["manali_apr26_composite.tif"]

    # Identical raster content
    assert mar.sha256 == apr.sha256, "March and April must have identical SHA256 hash"
    assert mar.width == apr.width
    assert mar.height == apr.height

    # Duplicate flags
    assert not mar.is_duplicate
    assert mar.duplicate_of is None
    assert not mar.exclude_from_splits

    assert apr.is_duplicate is True
    assert apr.duplicate_of == "manali_mar26_composite.tif"
    assert apr.exclude_from_splits is True
    assert apr.split == "EXCLUDED"

    # Filtered active scenes
    active_scenes = registry.get_active_scenes(exclude_duplicates=True)
    assert len(active_scenes) == 16, f"Expected 16 active scenes, got {len(active_scenes)}"
    active_filenames = [s.filename for s in active_scenes]
    assert "manali_apr26_composite.tif" not in active_filenames
    assert "manali_mar26_composite.tif" in active_filenames


# ─────────────────────────────────────────────────────────────────────────────
# 4. Strip Catalog & UDM2 Geometric Alignment
# ─────────────────────────────────────────────────────────────────────────────

def test_strip_catalog_and_udm2_alignment(registry: DatasetRegistry):
    """Verify that all 9 SuperDove strips have verified UDM2 alignment."""
    assert len(registry.strips) == 9, f"Expected 9 strips, got {len(registry.strips)}"

    for sid, strip in registry.strips.items():
        assert strip.bands == 8
        assert strip.crs == "EPSG:32643"
        assert strip.udm2_aligned is True
        assert len(strip.image_sha256) == 64
        assert len(strip.udm2_sha256) == 64

        # Verify live files
        abs_img = resolve_data_path(strip.image_relative_path)
        abs_udm = resolve_data_path(strip.udm2_relative_path)
        assert abs_img.exists(), f"Strip image missing: {abs_img}"
        assert abs_udm.exists(), f"Strip UDM2 missing: {abs_udm}"

        img_hdr = inspect_raster_header(abs_img)
        udm_hdr = inspect_raster_header(abs_udm)
        assert verify_udm2_alignment(img_hdr, udm_hdr) is True


def test_verify_udm2_alignment_synthetic_mismatch():
    """Verify that geometric mismatches cause verify_udm2_alignment to return False."""
    bbox = BoundingBox(left=0, bottom=0, right=10, top=10)
    transform = (3.0, 0.0, 0.0, 0.0, -3.0, 0.0)

    hdr_img = RasterHeader(bands=8, width=100, height=100, crs="EPSG:32643", transform=transform, bounds=bbox)

    # 1. Dimension mismatch
    hdr_bad_dims = RasterHeader(bands=8, width=101, height=100, crs="EPSG:32643", transform=transform, bounds=bbox)
    assert verify_udm2_alignment(hdr_img, hdr_bad_dims) is False

    # 2. CRS mismatch
    hdr_bad_crs = RasterHeader(bands=8, width=100, height=100, crs="EPSG:32644", transform=transform, bounds=bbox)
    assert verify_udm2_alignment(hdr_img, hdr_bad_crs) is False

    # 3. Insufficient bands (< 8)
    hdr_bad_bands = RasterHeader(bands=4, width=100, height=100, crs="EPSG:32643", transform=transform, bounds=bbox)
    assert verify_udm2_alignment(hdr_img, hdr_bad_bands) is False


# ─────────────────────────────────────────────────────────────────────────────
# 5. Date Provenance & Explicit Unknowns
# ─────────────────────────────────────────────────────────────────────────────

def test_date_provenance(registry: DatasetRegistry):
    """
    Verify that composites have inferred dates with unknown acquisition date,
    while strips carry archive manifest acquisition dates.
    """
    for s in registry.scenes.values():
        assert s.date_provenance == DateProvenance.FILENAME_INFERRED
        assert s.acquisition_date is None, f"Composite {s.filename} acquisition date should be explicitly unknown"
        assert s.filename_date is not None

    for st in registry.strips.values():
        assert st.date_provenance == DateProvenance.ARCHIVE_MANIFEST
        assert st.acquisition_date in ("2026-01-21", "2026-02-23", "2026-05-27")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Incremental Registration
# ─────────────────────────────────────────────────────────────────────────────

def test_incremental_registration(registry: DatasetRegistry):
    """Verify that new scenes can be registered incrementally without mutating existing state."""
    initial_count = len(registry.scenes)
    bbox = BoundingBox(left=100.0, bottom=100.0, right=200.0, top=200.0)
    transform = (3.0, 0.0, 100.0, 0.0, -3.0, 200.0)

    new_scene = SceneRecord(
        scene_id="munsyari_oct26",
        filename="munsyari_oct26_composite.tif",
        relative_path="munsyari/2026/10_oct/munsyari_oct26_composite.tif",
        city="munsyari",
        year=2026,
        month=10,
        bands=8,
        width=1000,
        height=1000,
        crs="EPSG:32644",
        transform=transform,
        bounds=bbox,
        sha256="e" * 64,
        date_provenance=DateProvenance.FILENAME_INFERRED,
    )

    registry.register_scene(new_scene)
    assert len(registry.scenes) == initial_count + 1
    assert "munsyari_oct26_composite.tif" in registry.scenes

    # Clean up to keep fixture pure
    registry.scenes.pop("munsyari_oct26_composite.tif")
    assert len(registry.scenes) == initial_count


# ─────────────────────────────────────────────────────────────────────────────
# 7. Cryptographic Hash Regressions (Composites, Strips, Labels, Checkpoints)
# ─────────────────────────────────────────────────────────────────────────────

def test_frozen_human_labels_integrity(repo_root: Path):
    """Strictly assert SHA256 of frozen human review dataset."""
    label_path = repo_root / "alpine_explorer" / "scratch" / "phase7" / "human_review_v2_frozen.csv"
    assert label_path.exists(), f"Frozen human review missing at {label_path}"
    sha = hashlib.sha256(label_path.read_bytes()).hexdigest().upper()
    assert sha == "F63E0BCB028D291B690A5D2B5CB8001312ECC4233C0F9298FBAFF899BCCA65BF"


def test_historical_checkpoints_preserved(repo_root: Path):
    """Strictly assert Phase 6.4 checkpoint B exists and has correct size."""
    ckpt = repo_root / "alpine_explorer" / "scratch" / "phase6_4" / "checkpoints_b" / "best_model.pt"
    assert ckpt.exists(), f"Phase 6.4 checkpoint missing at {ckpt}"
    assert ckpt.stat().st_size == 113121306, f"Phase 6.4 checkpoint size altered: {ckpt.stat().st_size}"


def test_fast_header_inspection_timing(registry: DatasetRegistry):
    """Verify that raster header inspection completes with zero mismatches."""
    res = registry.verify_headers()
    assert res["passed"] is True
    assert res["mismatch_count"] == 0
    assert res["verified_count"] == 40  # 17 scenes + 5 scene UDM2 + 9 strip img + 9 strip udm2
    # Verify average latency is well under 25ms per asset
    assert res["avg_latency_ms"] < 25.0
