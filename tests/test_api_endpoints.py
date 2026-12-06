from __future__ import annotations

import time
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.main import app

client = TestClient(app)


def test_health_and_metadata():
    """TEST-APP-01: GET /api/v1/health returns HEALTHY, device, and engine readiness."""
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "HEALTHY"
    assert body["version"] == "2.0.0"
    assert body["engines"]["suitability_engine"] == "READY"
    assert body["engines"]["historical_climate_engine"] == "READY"
    assert body["engines"]["tile_generator"] == "READY"
    assert "device" in body


def test_suitability_evaluation_with_fallback():
    """TEST-APP-02: POST /api/v1/suitability/evaluate falls back to regional baselines."""
    res = client.post("/api/v1/suitability/evaluate", json={"region_id": "Manali", "month": 6})
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["final_score"] <= 100.0
    assert body["verdict"] in {"SAFE", "CAUTION", "HAZARDOUS", "DATA_INSUFFICIENT"}
    assert body["data_provenance"]["terrain"] == "REGIONAL_BASELINE_FALLBACK"
    assert body["data_provenance"]["weather"] == "HISTORICAL_CLIMATE_FALLBACK"
    assert body["data_provenance"]["road"] == "SEASONAL_NORM_FALLBACK"


def test_suitability_evaluation_acute_clamp():
    """TEST-APP-03: Closed pass or active landslide triggers acute safety clamp <= 20.0."""
    res = client.post(
        "/api/v1/suitability/evaluate",
        json={
            "region_id": "Manali",
            "month": 6,
            "road": {"pass_status": "CLOSED", "active_landslide": True},
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["final_score"] <= 20.0
    assert body["verdict"] == "HAZARDOUS"
    assert body["diagnostics"]["acute_clamp_applied"] is True
    assert body["data_provenance"]["road"] == "CLIENT_TELEMETRY"


def test_suitability_evaluation_uncertainty_gate():
    """TEST-APP-04: Cloud > 50% triggers Tier-2 hard safety gate (0.0, DATA_INSUFFICIENT)."""
    res = client.post(
        "/api/v1/suitability/evaluate",
        json={
            "region_id": "Manali",
            "month": 6,
            "terrain": {"cloud_fraction": 0.65, "mean_entropy": 0.25},
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["final_score"] == 0.0
    assert body["verdict"] == "DATA_INSUFFICIENT"
    assert body["data_provenance"]["terrain"] == "CLIENT_TELEMETRY"


def test_traveler_profiles_endpoint():
    """TEST-APP-05: GET /api/v1/suitability/profiles returns 3 profiles with CR < 0.10."""
    res = client.get("/api/v1/suitability/profiles")
    assert res.status_code == 200
    profiles = res.json()
    assert len(profiles) == 3
    for p in profiles:
        assert p["consistency_ratio"] < 0.10
        assert abs(sum(p["weights"].values()) - 1.0) < 0.01


def test_tile_streaming_and_caching_headers(tmp_path, monkeypatch):
    """TEST-APP-06: Slippy tile streams synthetic PNG fixture or transparent fallback with immutable cache."""
    # 1. Missing tile returns 1x1 transparent PNG fallback + immutable cache header
    res_miss = client.get("/api/v1/tiles/classified/Manali/12/3012/1654.png")
    assert res_miss.status_code == 200
    assert res_miss.headers["content-type"] == "image/png"
    assert res_miss.headers["cache-control"] == "public, max-age=86400, immutable"
    assert res_miss.headers["x-tile-status"] == "missing-fallback"

    # 2. Synthetic tile fixture on disk streams with hit header
    synthetic_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\rIDATx\x9cc`\x00\x00\x00"
        b"\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    tile_file = tmp_path / "Manali" / "12" / "3012" / "1654.png"
    tile_file.parent.mkdir(parents=True, exist_ok=True)
    tile_file.write_bytes(synthetic_png)
    monkeypatch.setattr(settings, "TILES_DIR", tmp_path)

    res_hit = client.get("/api/v1/tiles/classified/Manali/12/3012/1654.png")
    assert res_hit.status_code == 200
    assert res_hit.headers["content-type"] == "image/png"
    assert res_hit.headers["cache-control"] == "public, max-age=86400, immutable"
    assert res_hit.headers["x-tile-status"] == "hit"


def test_vector_geojson_endpoint():
    """TEST-APP-07: Vector GeoJSON endpoint returns valid FeatureCollection and cache header."""
    res = client.get("/api/v1/tiles/vectors/Manali/snow_contours.geojson")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("application/geo+json")
    assert res.headers["cache-control"] == "public, max-age=86400, immutable"
    body = res.json()
    assert body["type"] == "FeatureCollection"
    assert isinstance(body["features"], list)


def test_tile_metadata_endpoint():
    """TEST-APP-08: Tile metadata returns bounds, zoom range 11..14, and palette."""
    res = client.get("/api/v1/tiles/metadata/Manali")
    assert res.status_code == 200
    body = res.json()
    assert body["region_id"] == "Manali"
    assert body["min_zoom"] == 11
    assert body["max_zoom"] == 14
    assert body["tile_size"] == 256
    assert "0" in body["color_palette"]


def test_regions_catalog_endpoint():
    """TEST-APP-09: GET /api/v1/regions returns 4 canonical regions."""
    res = client.get("/api/v1/regions")
    assert res.status_code == 200
    regions = res.json()
    assert len(regions) == 4
    ids = {r["region_id"] for r in regions}
    assert ids == {"Manali", "Solang_Valley", "Rohtang_Pass", "Leh_Manali_Corridor"}


def test_regions_annual_climatology():
    """TEST-APP-10: Annual climatology returns 12 monthly profiles with valid stats."""
    res = client.get("/api/v1/regions/Manali/climate/annual")
    assert res.status_code == 200
    months = res.json()
    assert len(months) == 12
    assert months[0]["month"] == 1
    assert months[11]["month"] == 12
    assert all(m["precip_mean_mm"] >= 0.0 for m in months)


def test_rfc7807_validation_error():
    """TEST-APP-11: Invalid month=13 returns 422 with RFC 7807 problem details."""
    res = client.post("/api/v1/suitability/evaluate", json={"region_id": "Manali", "month": 13})
    assert res.status_code == 422
    body = res.json()
    assert body["status"] == 422
    assert body["code"] == "VALIDATION_ERROR"
    assert "detail" in body


def test_rfc7807_resource_not_found():
    """TEST-APP-12: Unknown region returns 404 with RFC 7807 problem details."""
    res = client.get("/api/v1/regions/NonExistent/climate/1")
    assert res.status_code == 404
    body = res.json()
    assert body["status"] == 404
    assert body["code"] == "RESOURCE_NOT_FOUND"


def test_tile_path_traversal_blocked():
    """Path traversal attempts on tile endpoints must be rejected cleanly."""
    res = client.get("/api/v1/tiles/classified/..%2F..%2Fetc/12/1/1.png")
    assert res.status_code == 404


def test_cors_allowlist():
    """CORS preflight allows configured localhost:3000 origin."""
    res = client.options(
        "/api/v1/health",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_api_latency_benchmarks():
    """Tile responses < 50ms and suitability evaluations < 100ms over 10 requests."""
    t0 = time.perf_counter()
    for _ in range(10):
        r = client.get("/api/v1/tiles/classified/Manali/12/3012/1654.png")
        assert r.status_code == 200
    tile_avg_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
    assert tile_avg_ms < 50.0, f"Tile avg latency {tile_avg_ms:.2f}ms >= 50ms"

    t1 = time.perf_counter()
    for _ in range(10):
        r = client.post("/api/v1/suitability/evaluate", json={"region_id": "Manali", "month": 6})
        assert r.status_code == 200
    eval_avg_ms = ((time.perf_counter() - t1) / 10.0) * 1000.0
    assert eval_avg_ms < 100.0, f"Suitability avg latency {eval_avg_ms:.2f}ms >= 100ms"


def test_study_regions_from_phase1_registry():
    """GET /api/v1/regions/study returns Manali, Munsyari, Darjeeling, Ooty with real scenes."""
    res = client.get("/api/v1/regions/study")
    assert res.status_code == 200
    regions = res.json()
    assert [r["region_id"] for r in regions] == ["Manali", "Munsyari", "Darjeeling", "Ooty"]
    by_id = {r["region_id"]: r for r in regions}
    assert by_id["Manali"]["scene_count"] == 19
    strips = [s for s in by_id["Manali"]["scenes"] if s["asset_type"] == "superdove_strip"]
    assert len(strips) == 9
    assert all(s["has_udm2"] is True for s in strips)
    assert by_id["Manali"]["has_climate_baseline"] is True
    assert by_id["Munsyari"]["scene_count"] == 3
    assert by_id["Munsyari"]["has_climate_baseline"] is False
    assert by_id["Darjeeling"]["scene_count"] == 2
    assert by_id["Ooty"]["scene_count"] == 2
    for rid in ("Manali", "Munsyari", "Darjeeling", "Ooty"):
        meta_res = client.get(f"/api/v1/tiles/metadata/{rid}")
        assert meta_res.status_code == 200
        assert meta_res.json()["region_id"] == rid


def test_planetscope_manali_metadata_and_windowed_tile():
    """Verify PlanetScope metadata and lazy windowed RGB tile for Manali (4-band)."""
    meta = client.get("/api/v1/tiles/planetscope/metadata/Manali/manali_jun26")
    assert meta.status_code == 200
    body = meta.json()
    assert body["sensor_type"] == "PlanetScope Dove Classic (4-band)"
    assert body["resolution_m"] == 3.0
    assert body["imagery_available"] is True
    assert "Planet Labs PBC" in body["license_notice"]

    # Center of Manali at z=12: lon=77.1887, lat=32.2396 -> x=2926, y=1660
    tile = client.get("/api/v1/tiles/planetscope/Manali/manali_jun26/12/2926/1660.png")
    assert tile.status_code == 200
    assert tile.headers["content-type"] == "image/png"
    assert tile.headers["x-tile-status"] == "planetscope-hit"
    assert len(tile.content) > 200


