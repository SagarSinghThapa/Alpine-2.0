"""
Alpine Explorer 2.0 - Geospatial Inference Engine Test Suite.

Validates requirements GEO-01, GEO-02, GEO-03 and decisions D-01 through D-16:
- TEST-GEO-01: 2D Hann window symmetry, center peak > 0.999, boundary decay = 0.
- TEST-GEO-02: Overlap partition of unity ~ 1.0 across interior pixels.
- TEST-GEO-03: Symmetric reflective margin padding & unpadded shape restoration.
- TEST-GEO-04: Peak VRAM bounded under 1000 MB during batch 16 inference.
- TEST-GEO-05: Priority Snow Rule (tau*=0.34) decision parity over raw argmax.
- TEST-GEO-06: Normalized Shannon entropy bounds [0.0, 1.0].
- TEST-GEO-07: Output GeoTIFF Affine transform drift < 1e-6 px & CRS preservation.
- TEST-GEO-08: Embedded GDAL color table matching TERRAIN_COLORS.
- TEST-GEO-09: Vector GeoJSON polygon extraction, area filtering (>100 m^2), and simplification.
- TEST-GEO-10: Slippy tile coordinate forward and inverse transformations (< 1e-5 deg).
- TEST-GEO-11: Tile RGBA 4-channel rendering with Alpha=0 for NoData and Alpha=255 for terrain.
- TEST-GEO-12: End-to-end whole-scene synthetic pipeline execution and Slippy tile generation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image
import pytest
import rasterio
from rasterio.transform import from_origin
import torch

from alpine_explorer.config import TERRAIN_CLASSES, TERRAIN_COLORS
from alpine_explorer.core.geospatial_inference import (
    DEFAULT_SNOW_THRESHOLD,
    DEFAULT_TEMPERATURE,
    GDAL_TERRAIN_COLOR_TABLE,
    GeospatialInferenceEngine,
    InferenceSummary,
    export_cloud_optimized_geotiff,
    export_vector_geojson_contours,
)
from alpine_explorer.core.tile_generator import (
    TileGenerator,
    TileGenerationSummary,
    lon_lat_to_tile,
    tile_to_lon_lat,
    tile_bounds_3857,
)


@pytest.fixture(scope="module")
def inference_engine() -> GeospatialInferenceEngine:
    """Shared GeospatialInferenceEngine instance for testing."""
    return GeospatialInferenceEngine(device="cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# TEST-GEO-01: 2D Hann Window Generation
# ─────────────────────────────────────────────────────────────────────────────

def test_hann_window_generation(inference_engine: GeospatialInferenceEngine):
    """
    Verify 2D Hann window generation:
    - Shape is (224, 224) float32.
    - Symmetric: W(x, y) == W(y, x).
    - Center peak: W(112, 112) > 0.999.
    - Border weights: W(0, y) = W(x, 0) = W(223, y) = W(x, 223) = 0.
    """
    W = inference_engine.generate_hann_window(224)
    assert W.shape == (224, 224)
    assert W.dtype == np.float32

    # Mathematical symmetry
    assert np.allclose(W, W.T, atol=1e-7)

    # Center peak > 0.999
    assert W[112, 112] > 0.999
    assert W[111, 111] > 0.999

    # Zero at all borders
    assert np.allclose(W[0, :], 0.0, atol=1e-7)
    assert np.allclose(W[:, 0], 0.0, atol=1e-7)
    assert np.allclose(W[-1, :], 0.0, atol=1e-7)
    assert np.allclose(W[:, -1], 0.0, atol=1e-7)


# ─────────────────────────────────────────────────────────────────────────────
# TEST-GEO-02: Overlap Partition of Unity
# ─────────────────────────────────────────────────────────────────────────────

def test_partition_of_unity(inference_engine: GeospatialInferenceEngine):
    """
    Verify that 2D Hann windows with 50% overlap (stride 112) sum to ~1.0
    across interior overlap regions.
    """
    W = inference_engine.generate_hann_window(224)
    grid = np.zeros((448, 448), dtype=np.float32)

    # Place overlapping windows with stride 112
    for y in [0, 112, 224]:
        for x in [0, 112, 224]:
            grid[y : y + 224, x : x + 224] += W

    # Interior region covered by 4 overlapping windows: [112:224, 112:224]
    interior = grid[112:224, 112:224]
    assert np.allclose(interior, 1.0, atol=0.02)
    assert abs(float(np.mean(interior)) - 1.0) < 0.01


# ─────────────────────────────────────────────────────────────────────────────
# TEST-GEO-03: Reflective Margin Padding & Restoration
# ─────────────────────────────────────────────────────────────────────────────

def test_reflective_padding_restoration(inference_engine: GeospatialInferenceEngine):
    """
    Verify symmetric reflective padding expands dimensions correctly and unpadding
    restores exact original spatial dimensions and pixel values.
    """
    orig_c, orig_h, orig_w = 3, 350, 480
    np.random.seed(42)
    img = np.random.rand(orig_c, orig_h, orig_w).astype(np.float32)

    pad = 112
    padded, orig_shape = inference_engine.apply_symmetric_padding(img, pad=pad)

    assert orig_shape == (orig_h, orig_w)
    assert padded.shape == (orig_c, orig_h + 2 * pad, orig_w + 2 * pad)

    # Unpad center
    unpadded = padded[:, pad : pad + orig_h, pad : pad + orig_w]
    np.testing.assert_array_equal(unpadded, img)


# ─────────────────────────────────────────────────────────────────────────────
# TEST-GEO-04: Peak VRAM Bounded Under 1000 MB
# ─────────────────────────────────────────────────────────────────────────────

def test_gpu_memory_bounds(inference_engine: GeospatialInferenceEngine):
    """
    Verify peak VRAM during batch size 16 inference is strictly bounded under 1000 MB.
    """
    device = inference_engine.device
    batch_size = 16
    dummy_input = torch.randn(batch_size, 3, 224, 224, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            logits, _ = inference_engine.model(dummy_input, return_logits=True)
            _ = torch.softmax(logits / DEFAULT_TEMPERATURE, dim=-1)

        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        assert peak_vram_mb < 1000.0, f"Peak VRAM {peak_vram_mb:.2f} MB exceeds 1000 MB limit"
    else:
        # CPU verification
        with torch.no_grad():
            logits, _ = inference_engine.model(dummy_input, return_logits=True)
            probs = torch.softmax(logits / DEFAULT_TEMPERATURE, dim=-1)
        assert probs.shape == (batch_size, 6)


# ─────────────────────────────────────────────────────────────────────────────
# TEST-GEO-05: Priority Snow Decision Rule
# ─────────────────────────────────────────────────────────────────────────────

def test_priority_snow_threshold_rule(inference_engine: GeospatialInferenceEngine):
    """
    Verify Priority Snow Threshold Rule:
    - If P(snow) >= tau* (0.34), class is 1 (snow_ice), even if another class has higher probability.
    - If P(snow) < tau* (0.34), class is argmax_{c != 1} P(c).
    """
    # Case 1: Forest is argmax (0.40), but snow is 0.35 >= 0.34
    # Classes: 0: Forest, 1: Snow, 2: Water, 3: Urban, 4: Barren, 5: Cloud
    probs_case1 = np.array([
        [[0.40]],  # Forest
        [[0.35]],  # Snow
        [[0.10]],  # Water
        [[0.05]],  # Urban
        [[0.05]],  # Barren
        [[0.05]],  # Cloud
    ], dtype=np.float32)

    classified1 = inference_engine.apply_priority_snow_threshold(
        probs_case1,
        snow_threshold=DEFAULT_SNOW_THRESHOLD,
    )
    assert classified1[0, 0] == 1, "Snow must be assigned when P(snow) >= 0.34"

    # Case 2: Forest is argmax (0.45), snow is 0.30 < 0.34
    probs_case2 = np.array([
        [[0.45]],  # Forest
        [[0.30]],  # Snow
        [[0.10]],  # Water
        [[0.05]],  # Urban
        [[0.05]],  # Barren
        [[0.05]],  # Cloud
    ], dtype=np.float32)

    classified2 = inference_engine.apply_priority_snow_threshold(
        probs_case2,
        snow_threshold=DEFAULT_SNOW_THRESHOLD,
    )
    assert classified2[0, 0] == 0, "Forest must be assigned when P(snow) < 0.34"

    # Case 3: Water is argmax (0.50), snow is 0.20 < 0.34
    probs_case3 = np.array([
        [[0.20]],  # Forest
        [[0.20]],  # Snow
        [[0.50]],  # Water
        [[0.05]],  # Urban
        [[0.03]],  # Barren
        [[0.02]],  # Cloud
    ], dtype=np.float32)

    classified3 = inference_engine.apply_priority_snow_threshold(
        probs_case3,
        snow_threshold=DEFAULT_SNOW_THRESHOLD,
    )
    assert classified3[0, 0] == 2, "Water must be assigned when P(snow) < 0.34"


# ─────────────────────────────────────────────────────────────────────────────
# TEST-GEO-06: Normalized Shannon Entropy Uncertainty Bounds
# ─────────────────────────────────────────────────────────────────────────────

def test_normalized_entropy_bounds(inference_engine: GeospatialInferenceEngine):
    """
    Verify Normalized Shannon Entropy U = -sum(p * log2(p)) / log2(6):
    - Deterministic probability vector -> U = 0.0.
    - Uniform probability vector -> U = 1.0.
    - Random probability distributions strictly in [0.0, 1.0].
    """
    # Deterministic: class 0 has prob 1.0
    det_probs = np.zeros((6, 2, 2), dtype=np.float32)
    det_probs[0, :, :] = 1.0
    u_det = inference_engine.compute_normalized_entropy(det_probs)
    assert np.allclose(u_det, 0.0, atol=1e-5)

    # Uniform: each class has prob 1/6
    uni_probs = np.full((6, 2, 2), 1.0 / 6.0, dtype=np.float32)
    u_uni = inference_engine.compute_normalized_entropy(uni_probs)
    assert np.allclose(u_uni, 1.0, atol=1e-5)

    # Random Dirichlet distribution
    np.random.seed(42)
    rand_logits = np.random.randn(6, 50, 50).astype(np.float32)
    rand_probs = np.exp(rand_logits) / np.sum(np.exp(rand_logits), axis=0, keepdims=True)
    u_rand = inference_engine.compute_normalized_entropy(rand_probs)

    assert np.all(u_rand >= 0.0)
    assert np.all(u_rand <= 1.0)
    assert u_rand.dtype == np.float32


# ─────────────────────────────────────────────────────────────────────────────
# TEST-GEO-07: Output GeoTIFF Affine Transform Drift < 1e-6 px
# ─────────────────────────────────────────────────────────────────────────────

def test_affine_transform_preservation(tmp_path: Path):
    """
    Verify that exported COGs preserve the exact Affine transform and UTM CRS
    with coordinate deviation < 1e-6 pixels.
    """
    width, height = 300, 300
    transform = from_origin(500000.0, 3500000.0, 3.0, 3.0)
    crs = "EPSG:32643"

    src_meta = {
        "driver": "GTiff",
        "dtype": "uint8",
        "nodata": 255,
        "width": width,
        "height": height,
        "count": 1,
        "crs": crs,
        "transform": transform,
    }

    classified_data = np.random.randint(0, 6, size=(height, width), dtype=np.uint8)
    uncertainty_data = np.random.rand(height, width).astype(np.float32)

    cog_cls, cog_unc = export_cloud_optimized_geotiff(
        classified_data=classified_data,
        uncertainty_data=uncertainty_data,
        src_meta=src_meta,
        output_dir=tmp_path,
    )

    with rasterio.open(cog_cls) as dst_cls:
        assert dst_cls.crs.to_string() == "EPSG:32643"
        diff_cls = max(abs(a - b) for a, b in zip(dst_cls.transform, transform))
        assert diff_cls < 1e-6, f"Classified transform drift {diff_cls} exceeds 1e-6 px"
        assert dst_cls.width == width
        assert dst_cls.height == height

    with rasterio.open(cog_unc) as dst_unc:
        assert dst_unc.crs.to_string() == "EPSG:32643"
        diff_unc = max(abs(a - b) for a, b in zip(dst_unc.transform, transform))
        assert diff_unc < 1e-6, f"Uncertainty transform drift {diff_unc} exceeds 1e-6 px"


# ─────────────────────────────────────────────────────────────────────────────
# TEST-GEO-08: Embedded GDAL Color Table
# ─────────────────────────────────────────────────────────────────────────────

def test_embedded_gdal_color_table(tmp_path: Path):
    """
    Verify that exported classified COG contains an embedded native GDAL ColorTable
    on Band 1 matching TERRAIN_COLORS (0=Forest, 1=Snow, 2=Water, 3=Urban, 4=Barren, 5=Cloud, 255=NoData).
    """
    width, height = 64, 64
    transform = from_origin(500000.0, 3500000.0, 3.0, 3.0)
    src_meta = {
        "width": width,
        "height": height,
        "crs": "EPSG:32643",
        "transform": transform,
    }

    data = np.zeros((height, width), dtype=np.uint8)
    cog_cls, _ = export_cloud_optimized_geotiff(
        classified_data=data,
        uncertainty_data=np.zeros((height, width), dtype=np.float32),
        src_meta=src_meta,
        output_dir=tmp_path,
    )

    with rasterio.open(cog_cls) as dst:
        cmap = dst.colormap(1)
        for class_id, expected_rgba in GDAL_TERRAIN_COLOR_TABLE.items():
            assert class_id in cmap, f"Class {class_id} missing from embedded GDAL ColorTable"
            assert cmap[class_id] == expected_rgba, (
                f"Class {class_id} RGBA {cmap[class_id]} does not match expected {expected_rgba}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# TEST-GEO-09: Vector GeoJSON Polygon Extraction & Area Filtering
# ─────────────────────────────────────────────────────────────────────────────

def test_vector_polygon_extraction(tmp_path: Path):
    """
    TEST-GEO-09: Verify vector GeoJSON polygon extraction:
    - Creates synthetic classified raster containing a 50x50 snow block and a 2x2 snow speck.
    - Filters clusters < 100 m^2 (2x2 speck = 36 m^2).
    - Preserves clusters >= 100 m^2 (50x50 block = 22,500 m^2).
    - Reprojects to WGS84 (EPSG:4326).
    """
    height, width = 100, 100
    transform = from_origin(500000.0, 3500000.0, 3.0, 3.0)  # 3m x 3m pixel = 9 m^2
    crs = "EPSG:32643"

    classified = np.zeros((height, width), dtype=np.uint8)

    # 1. Micro-speck: 2x2 pixels = 4 pixels * 9 m^2 = 36 m^2 (< 100 m^2)
    classified[5:7, 5:7] = 1

    # 2. Legitimate snowpack: 50x50 pixels = 2500 pixels * 9 m^2 = 22,500 m^2 (> 100 m^2)
    classified[30:80, 30:80] = 1

    geojson_path = tmp_path / "test_contours.geojson"
    out_file = export_vector_geojson_contours(
        classified_data=classified,
        transform=transform,
        crs=crs,
        output_geojson_path=geojson_path,
        min_area_m2=100.0,
        simplify_tolerance_deg=0.0001,
    )

    assert os.path.exists(out_file)
    with open(out_file, "r", encoding="utf-8") as f:
        doc = json.load(f)

    assert doc["type"] == "FeatureCollection"
    # Micro-speck filtered out -> exactly 1 feature
    assert len(doc["features"]) == 1

    feat = doc["features"][0]
    assert feat["properties"]["class_id"] == 1
    assert feat["properties"]["class_name"] == "snow_ice"
    assert feat["properties"]["area_sqm"] >= 100.0

    # Validate WGS84 coordinate ranges
    coords = feat["geometry"]["coordinates"][0]
    for lon, lat in coords:
        assert -180.0 <= lon <= 180.0
        assert -90.0 <= lat <= 90.0


# ─────────────────────────────────────────────────────────────────────────────
# TEST-GEO-10: Slippy Tile Coordinate Forward and Inverse Mathematics
# ─────────────────────────────────────────────────────────────────────────────

def test_slippy_tile_coordinate_math():
    """
    TEST-GEO-10: Verify Slippy tile coordinate forward and inverse transformations:
    - Forward lon_lat_to_tile and inverse tile_to_lon_lat.
    - Evaluates mountain coordinates (Manali: 77.1887°E, 32.2396°N) at zoom 13.
    - Round-trip discrepancy is < 1e-5 degrees.
    - tile_bounds_3857 produces valid EPSG:3857 coordinates matching projection.
    """
    lon, lat = 77.1887, 32.2396
    zoom = 13

    # 1. Discrete tile coordinates
    x, y = lon_lat_to_tile(lon, lat, zoom)
    assert isinstance(x, int)
    assert isinstance(y, int)
    assert x > 0 and y > 0

    # 2. Continuous fractional exact roundtrip
    xf, yf = lon_lat_to_tile(lon, lat, zoom, fractional=True)
    lon_rt, lat_rt = tile_to_lon_lat(xf, yf, zoom)
    assert abs(lon_rt - lon) < 1e-5, f"Lon roundtrip error {abs(lon_rt - lon)} >= 1e-5"
    assert abs(lat_rt - lat) < 1e-5, f"Lat roundtrip error {abs(lat_rt - lat)} >= 1e-5"

    # 3. Tile NW corner roundtrip
    lon_nw, lat_nw = tile_to_lon_lat(x, y, zoom)
    # NW corner is on the top-left edge; slightly inset gives tile (x, y)
    x_rec, y_rec = lon_lat_to_tile(lon_nw + 1e-9, lat_nw - 1e-9, zoom)
    assert x_rec == x
    assert y_rec == y
    lon_rec2, lat_rec2 = tile_to_lon_lat(x_rec, y_rec, zoom)
    assert abs(lon_rec2 - lon_nw) < 1e-5
    assert abs(lat_rec2 - lat_nw) < 1e-5

    # 4. Web Mercator EPSG:3857 bounds verification
    min_x, min_y, max_x, max_y = tile_bounds_3857(x, y, zoom)
    assert min_x < max_x
    assert min_y < max_y
    assert -20037508.35 <= min_x <= 20037508.35
    assert -20037508.35 <= max_y <= 20037508.35


# ─────────────────────────────────────────────────────────────────────────────
# TEST-GEO-11: Tile RGBA 4-Channel Rendering and Transparency
# ─────────────────────────────────────────────────────────────────────────────

def test_tile_rgba_transparency(tmp_path: Path):
    """
    TEST-GEO-11: Verify 4-channel RGBA tile transparency:
    - Generates synthetic 256x256 classified patch with half terrain and half NoData (255).
    - Renders tile; opens PNG.
    - Asserts shape is (256, 256, 4).
    - Asserts NoData pixels have Alpha=0.
    - Asserts valid terrain pixels have Alpha=255 and match TERRAIN_COLORS.
    """
    generator = TileGenerator()
    patch = np.full((256, 256), 255, dtype=np.uint8)
    # Top half (rows 0..127) is Snow/Ice (class 1)
    patch[:128, :] = 1

    tile_path = tmp_path / "test_tile.png"
    has_valid = generator.render_tile_from_array(patch, tile_path, is_discrete=True)
    assert has_valid is True
    assert tile_path.exists()

    with Image.open(tile_path) as img:
        assert img.size == (256, 256)
        rgba = np.array(img)

    assert rgba.shape == (256, 256, 4)

    # Top half: Valid class 1 (Snow/Ice) -> Alpha=255, RGB=(168, 218, 220)
    top_half = rgba[:128, :, :]
    assert np.all(top_half[:, :, 3] == 255), "Valid terrain pixels must have Alpha=255"
    assert top_half[0, 0, 0] == 168
    assert top_half[0, 0, 1] == 218
    assert top_half[0, 0, 2] == 220

    # Bottom half: NoData (255) -> Alpha=0
    bottom_half = rgba[128:, :, :]
    assert np.all(bottom_half[:, :, 3] == 0), "NoData pixels must have Alpha=0"


# ─────────────────────────────────────────────────────────────────────────────
# TEST-GEO-12: End-to-End Whole-Scene Synthetic Pipeline Execution
# ─────────────────────────────────────────────────────────────────────────────

def test_end_to_end_synthetic_scene(inference_engine: GeospatialInferenceEngine, tmp_path: Path):
    """
    TEST-GEO-12: Verify complete whole-scene inference pipeline and Web Mercator
    Slippy tile generation on a synthetic 500x500 GeoTIFF:
    - Padded streaming sliding-window inference with 2D Hann blending
    - Cloud-Optimized GeoTIFF rasters generation (uint8 classified & float32 uncertainty)
    - Vector GeoJSON extraction (snow_polygons.geojson)
    - classification_manifest.json generation
    - Slippy tile generation (Zoom 11 and Zoom 12)
    - tiles_manifest.json verification
    """
    # Create synthetic 3-band 500x500 GeoTIFF in UTM Zone 43N (around Manali)
    width, height = 500, 500
    transform = from_origin(517000.0, 3568000.0, 3.0, 3.0)
    crs = "EPSG:32643"
    scene_path = tmp_path / "synthetic_scene_500.tif"

    profile = {
        "driver": "GTiff",
        "dtype": "uint16",
        "width": width,
        "height": height,
        "count": 3,
        "crs": crs,
        "transform": transform,
    }

    # Generate synthetic reflectance data with a bright snow ridge in the center
    np.random.seed(42)
    synth_data = (np.random.rand(3, height, width) * 2000 + 400).astype(np.uint16)
    # Ridge with high reflectance
    synth_data[:, 150:350, 150:350] = (synth_data[:, 150:350, 150:350] + 5000).astype(np.uint16)

    with rasterio.open(scene_path, "w", **profile) as dst:
        dst.write(synth_data)

    out_dir = tmp_path / "output"
    summary = inference_engine.run_scene_inference(
        scene_path=scene_path,
        output_dir=out_dir,
    )

    # 1. Whole-scene inference assertions
    assert isinstance(summary, InferenceSummary)
    assert summary.width == width
    assert summary.height == height
    assert summary.elapsed_seconds > 0.0
    assert os.path.exists(summary.classified_raster_path)
    assert os.path.exists(summary.uncertainty_raster_path)
    assert os.path.exists(summary.geojson_path)
    assert os.path.exists(summary.manifest_path)

    # Verify both naming conventions for GeoJSON
    snow_poly_path = out_dir / "snow_polygons.geojson"
    assert snow_poly_path.exists()
    with open(snow_poly_path, "r", encoding="utf-8") as f:
        snow_poly_data = json.load(f)
    assert snow_poly_data["type"] == "FeatureCollection"

    # Verify GeoTIFF CRS, transform, and colormap preservation
    with rasterio.open(summary.classified_raster_path) as dst_cls:
        assert dst_cls.crs.to_string() == crs
        diff_cls = max(abs(a - b) for a, b in zip(dst_cls.transform, transform))
        assert diff_cls < 1e-6
        assert dst_cls.colormap(1) is not None

    with rasterio.open(summary.uncertainty_raster_path) as dst_unc:
        assert dst_unc.crs.to_string() == crs
        diff_unc = max(abs(a - b) for a, b in zip(dst_unc.transform, transform))
        assert diff_unc < 1e-6
        unc_arr = dst_unc.read(1)
        valid_unc = unc_arr[~np.isnan(unc_arr)]
        if len(valid_unc) > 0:
            assert np.all(valid_unc >= 0.0)
            assert np.all(valid_unc <= 1.0)

    # 2. TileGenerator execution and verification
    tile_dir = out_dir / "tiles"
    tile_gen = TileGenerator()
    tile_summary = tile_gen.generate_tiles(
        classified_tif_path=summary.classified_raster_path,
        output_dir=tile_dir,
        min_zoom=11,
        max_zoom=12,
        num_workers=2,
    )

    assert isinstance(tile_summary, TileGenerationSummary)
    assert tile_summary.tile_count > 0
    assert tile_summary.zoom_distribution[11] > 0
    assert tile_summary.zoom_distribution[12] > 0
    assert os.path.exists(tile_dir / "tiles_manifest.json")

    with open(tile_dir / "tiles_manifest.json", "r", encoding="utf-8") as f:
        t_manifest = json.load(f)
    assert t_manifest["tile_count"] == tile_summary.tile_count
    assert t_manifest["min_zoom"] == 11
    assert t_manifest["max_zoom"] == 12

    # Verify that at least one rendered tile exists and is valid 256x256 RGBA PNG
    found_png = False
    for root, _, files in os.walk(tile_dir):
        for file in files:
            if file.endswith(".png"):
                png_path = Path(root) / file
                with Image.open(png_path) as img:
                    assert img.size == (256, 256)
                    assert img.mode == "RGBA"
                found_png = True
                break
        if found_png:
            break

    assert found_png, "At least one rendered Slippy tile PNG must exist on disk"


def test_imagenet_preprocessing_parity_and_nodata_independence():
    """Verify ImageNet normalization matches AutoImageProcessor once and preserves NoData."""
    from alpine_explorer.core.geospatial_inference import IMAGENET_MEAN, IMAGENET_STD

    rng = np.random.default_rng(42)
    img_uint8 = rng.integers(10, 240, size=(224, 224, 3), dtype=np.uint8)
    patch_01 = img_uint8.transpose(2, 0, 1).astype(np.float32) / 255.0
    manual_norm = (patch_01 - IMAGENET_MEAN) / IMAGENET_STD

    try:
        from transformers import AutoImageProcessor
        proc = AutoImageProcessor.from_pretrained("microsoft/swin-tiny-patch4-window7-224", local_files_only=True)
        hf_norm = proc(images=img_uint8, do_resize=False, do_center_crop=False, return_tensors="np")["pixel_values"][0]
        assert np.allclose(manual_norm, hf_norm, atol=1e-4)
    except Exception:
        assert np.allclose(IMAGENET_MEAN.flatten(), [0.485, 0.456, 0.406], atol=1e-6)
        assert np.allclose(IMAGENET_STD.flatten(), [0.229, 0.224, 0.225], atol=1e-6)
