from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services.terrain_analysis import compute_analytics_from_outputs

client = TestClient(app)


def test_terrain_models_endpoint():
    """Verify compatible historical checkpoint discovery and EXPERIMENTAL label."""
    res = client.get("/api/v1/terrain/models")
    assert res.status_code == 200
    models = res.json()
    assert len(models) >= 3
    by_id = {m["model_id"]: m for m in models}
    assert "spectral_physics_v1" in by_id
    assert "phase6_4_best" in by_id
    assert "udm2_observation_v1" in by_id
    m = by_id["phase6_4_best"]
    assert m["available"] is True
    assert m["experimental"] is True
    assert "34.62%" in m["benchmark_note"]


def test_terrain_analytics_and_csv_export(tmp_path, monkeypatch):
    """Verify per-class pixel counts, percentages, km^2 area, NoData exclusion, and CSV export."""
    region_dir = tmp_path / "Manali"
    region_dir.mkdir(parents=True, exist_ok=True)
    cls_path = region_dir / "classified.tif"
    unc_path = region_dir / "uncertainty.tif"
    geo_path = region_dir / "snow_contours.geojson"

    # 10x10 raster at 10m pixel size (each pixel = 100 m^2 = 0.0001 km^2)
    # 50 pixels snow_ice (1), 25 pixels forest (0), 25 pixels NoData (255)
    arr = np.full((10, 10), 255, dtype=np.uint8)
    arr[:5, :] = 1
    arr[5:7, :] = 0
    arr[7, :5] = 0

    transform = from_origin(700000.0, 3570000.0, 10.0, 10.0)
    with rasterio.open(
        cls_path, "w", driver="GTiff", height=10, width=10, count=1,
        dtype="uint8", crs="EPSG:32643", transform=transform, nodata=255
    ) as dst:
        dst.write(arr, 1)

    with rasterio.open(
        unc_path, "w", driver="GTiff", height=10, width=10, count=1,
        dtype="float32", crs="EPSG:32643", transform=transform
    ) as dst:
        dst.write(np.full((10, 10), 0.25, dtype=np.float32), 1)

    geo_path.write_text('{"type":"FeatureCollection","features":[]}', encoding="utf-8")

    summary = compute_analytics_from_outputs(
        region_id="Manali",
        scene_id="manali_jun26",
        model_id="phase6_4_best",
        classified_path=cls_path,
        uncertainty_path=unc_path,
        geojson_path=geo_path,
    )
    assert summary.total_valid_pixels == 75
    assert summary.valid_coverage_pct == 75.0
    assert summary.mean_entropy == 0.25
    assert summary.experimental_label == "EXPERIMENTAL"
    by_name = {s.class_name: s for s in summary.class_stats}
    assert by_name["snow_ice"].pixel_count == 50
    assert by_name["snow_ice"].area_km2 == 0.005
    assert by_name["forest"].pixel_count == 25

    manifest = region_dir / summary.result_key / "classification_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "result_key": summary.result_key,
                "region_id": "Manali",
                "scene_id": "manali_jun26",
                "model_id": "phase6_4_best",
                "model_fingerprint": summary.model_fingerprint,
                "inference_config": summary.inference_config,
                "classified_cog_path": str(cls_path),
                "uncertainty_cog_path": str(unc_path),
                "geojson_path": str(geo_path),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "TILES_DIR", tmp_path)

    res_get = client.get("/api/v1/terrain/results/Manali?scene_id=manali_jun26&model_id=phase6_4_best")
    assert res_get.status_code == 200
    assert res_get.json()["total_valid_pixels"] == 75
    assert res_get.json()["result_key"] == summary.result_key

    # Switching scene_id must NOT return stale manali_jun26 results
    res_other = client.get("/api/v1/terrain/results/Manali?scene_id=manali_jan26&model_id=phase6_4_best")
    assert res_other.status_code == 200
    assert res_other.json() is None

    res_csv = client.get(f"/api/v1/terrain/export/Manali/csv?result_key={summary.result_key}")
    assert res_csv.status_code == 200
    assert "snow_ice,50" in res_csv.text


def test_single_class_dominance_diagnostic_warning(tmp_path):
    """Verify diagnostic warning triggers when one class >= 90% of valid pixels."""
    cls_path = tmp_path / "cls.tif"
    unc_path = tmp_path / "unc.tif"
    geo_path = tmp_path / "snow.geojson"
    arr = np.ones((10, 10), dtype=np.uint8)
    transform = from_origin(700000.0, 3570000.0, 10.0, 10.0)
    with rasterio.open(
        cls_path, "w", driver="GTiff", height=10, width=10, count=1,
        dtype="uint8", crs="EPSG:32643", transform=transform, nodata=255
    ) as dst:
        dst.write(arr, 1)
    with rasterio.open(
        unc_path, "w", driver="GTiff", height=10, width=10, count=1,
        dtype="float32", crs="EPSG:32643", transform=transform
    ) as dst:
        dst.write(np.full((10, 10), 0.5, dtype=np.float32), 1)
    geo_path.write_text('{"type":"FeatureCollection","features":[]}', encoding="utf-8")
    summary = compute_analytics_from_outputs(
        "Manali", "manali_jun26", "phase6_4_best", cls_path, unc_path, geo_path
    )
    assert summary.diagnostic_warning is not None
    assert "Single-class dominance" in summary.diagnostic_warning


def test_terrain_job_cancel(monkeypatch, tmp_path):
    """Verify background job creation and cancellation endpoint."""
    monkeypatch.setattr(settings, "TILES_DIR", tmp_path)
    res = client.post(
        "/api/v1/terrain/analyze",
        json={"region_id": "Manali", "scene_id": "manali_jun26", "model_id": "phase6_4_best"},
    )
    assert res.status_code == 200
    job_id = res.json()["job_id"]
    cancel = client.post(f"/api/v1/terrain/jobs/{job_id}/cancel")
    assert cancel.status_code == 200
    assert cancel.json()["status"] in {"CANCELLED", "COMPLETED", "FAILED"}


def test_non_neural_entropy_unavailable(tmp_path):
    """Verify non-neural spectral physics and UDM2 modes never report fabricated neural Shannon entropy."""
    cls_path = tmp_path / "cls.tif"
    unc_path = tmp_path / "unc.tif"
    geo_path = tmp_path / "snow.geojson"
    arr = np.ones((8, 8), dtype=np.uint8)
    transform = from_origin(700000.0, 3570000.0, 3.0, 3.0)
    with rasterio.open(
        cls_path, "w", driver="GTiff", height=8, width=8, count=1,
        dtype="uint8", crs="EPSG:32643", transform=transform, nodata=255
    ) as dst:
        dst.write(arr, 1)
    with rasterio.open(
        unc_path, "w", driver="GTiff", height=8, width=8, count=1,
        dtype="float32", crs="EPSG:32643", transform=transform, nodata=float("nan")
    ) as dst:
        dst.write(np.full((8, 8), np.nan, dtype=np.float32), 1)
    geo_path.write_text('{"type":"FeatureCollection","features":[]}', encoding="utf-8")

    for mode in ("spectral_physics_v1", "udm2_observation_v1"):
        summary = compute_analytics_from_outputs(
            "Manali", "manali_jun26", mode, cls_path, unc_path, geo_path
        )
        assert summary.entropy_available is False
        assert summary.mean_entropy is None


def test_udm2_observation_taxonomy_and_overlap_policy(tmp_path, monkeypatch):
    """Verify UDM2 uses its 7-class observation taxonomy, decodes udm1/flags, and resolves overlaps."""
    from backend.app.core.hybrid_spectral import run_udm2_observational_assessment

    transform = from_origin(700000.0, 3570000.0, 3.0, 3.0)
    scene_p = tmp_path / "scene.tif"
    udm2_p = tmp_path / "udm2.tif"
    out_dir = tmp_path / "Manali" / "manali_2026-02-23_8618270__udm2_observation_v1__test"

    # 1x8 valid RGB image
    with rasterio.open(
        scene_p, "w", driver="GTiff", height=1, width=8, count=3,
        dtype="uint16", crs="EPSG:32643", transform=transform
    ) as dst:
        dst.write(np.full((3, 1, 8), 1000, dtype=np.uint16))

    # 8-band Planet UDM2 with overlapping / conflicting flags:
    # px0: clear=1
    # px1: clear=1 & snow=1 -> snow (overlap!)
    # px2: cloud=1 & snow=1 -> cloud
    # px3: shadow=1 & clear=1 -> shadow
    # px4: haze_light=1 & shadow=1 -> light_haze
    # px5: haze_heavy=1 & haze_light=1 -> heavy_haze
    # px6: clear=1 & udm1=4 -> unknown_unusable
    # px7: no flags b1..b6 set -> unknown_unusable
    udm = np.zeros((8, 1, 8), dtype=np.uint8)
    udm[0, 0, [0, 1, 3, 6]] = 1  # clear
    udm[1, 0, [1, 2]] = 1        # snow
    udm[2, 0, [3, 4]] = 1        # shadow
    udm[3, 0, [4, 5]] = 1        # haze_light
    udm[4, 0, 5] = 1             # haze_heavy
    udm[5, 0, 2] = 1             # cloud
    udm[6, 0, :] = 90            # confidence
    udm[7, 0, 6] = 4             # udm1 unusable

    descs = ("clear", "snow", "shadow", "haze_light", "haze_heavy", "cloud", "confidence", "udm1")
    with rasterio.open(
        udm2_p, "w", driver="GTiff", height=1, width=8, count=8,
        dtype="uint8", crs="EPSG:32643", transform=transform
    ) as dst:
        dst.write(udm)
        for i, d in enumerate(descs, start=1):
            dst.set_band_description(i, d)

    inf_summary, diag = run_udm2_observational_assessment(scene_p, udm2_p, out_dir)
    assert diag["udm2_raw_clear_pct"] == 50.0
    assert diag["udm2_exclusive_clear_pct"] == 12.5
    assert diag["udm2_clear_snow_overlap_pct"] == 12.5
    assert set(inf_summary.class_distribution.keys()) == {
        "clear", "snow", "cloud", "shadow", "light_haze", "heavy_haze", "unknown_unusable"
    }
    assert inf_summary.class_distribution["clear"]["pixels"] == 1
    assert inf_summary.class_distribution["snow"]["pixels"] == 1
    assert inf_summary.class_distribution["cloud"]["pixels"] == 1
    assert inf_summary.class_distribution["shadow"]["pixels"] == 1
    assert inf_summary.class_distribution["light_haze"]["pixels"] == 1
    assert inf_summary.class_distribution["heavy_haze"]["pixels"] == 1
    assert inf_summary.class_distribution["unknown_unusable"]["pixels"] == 2

    analytics = compute_analytics_from_outputs(
        region_id="Manali",
        scene_id="manali_2026-02-23_8618270",
        model_id="udm2_observation_v1",
        classified_path=Path(inf_summary.classified_raster_path),
        uncertainty_path=Path(inf_summary.uncertainty_raster_path),
        geojson_path=Path(inf_summary.geojson_path),
        result_key=out_dir.name,
        spectral_diagnostics=diag,
    )
    assert analytics.experimental_label == "OBSERVATIONAL_UDM2"
    assert analytics.abstention_config.get("denominator") == "valid_pixels"
    assert analytics.aoi_bounds_wgs84 is not None and len(analytics.aoi_bounds_wgs84) == 4
    w_b, s_b, e_b, n_b = analytics.aoi_bounds_wgs84
    assert w_b < e_b and s_b < n_b
    assert "forest" not in {c.class_name for c in analytics.class_stats}
    assert "unclassified_uncertain" not in {c.class_name for c in analytics.class_stats}
    assert sum(c.percentage for c in analytics.class_stats) == 100.0

    manifest = out_dir / "classification_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "result_key": out_dir.name,
                "region_id": "Manali",
                "scene_id": "manali_2026-02-23_8618270",
                "model_id": "udm2_observation_v1",
                "model_fingerprint": analytics.model_fingerprint,
                "inference_config": analytics.inference_config,
                "spectral_diagnostics": diag,
                "classified_cog_path": inf_summary.classified_raster_path,
                "uncertainty_cog_path": inf_summary.uncertainty_raster_path,
                "geojson_path": inf_summary.geojson_path,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "TILES_DIR", tmp_path)

    csv_res = client.get(f"/api/v1/terrain/export/Manali/csv?result_key={out_dir.name}")
    assert csv_res.status_code == 200
    assert "clear,1,12.5" in csv_res.text
    assert "unknown_unusable,2,25.0" in csv_res.text
    assert "forest" not in csv_res.text

    meta_res = client.get(f"/api/v1/tiles/metadata/Manali?result_key={out_dir.name}")
    assert meta_res.status_code == 200
    palette_labels = {v["label"] for v in meta_res.json()["color_palette"].values()}
    assert palette_labels == {
        "clear", "snow", "cloud", "shadow", "light_haze", "heavy_haze", "unknown_unusable"
    }
