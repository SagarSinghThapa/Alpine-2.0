from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, Path as ApiPath, Query, Response
from fastapi.responses import FileResponse, JSONResponse

from alpine_explorer.config import TERRAIN_CLASSES, TERRAIN_COLORS
from alpine_explorer.core.historical_engine import HistoricalClimateEngine
from backend.app.core.config import settings
from backend.app.core.dependencies import get_climate_engine
from backend.app.core.hybrid_spectral import UDM2_OBS_CLASSES, UDM2_OBS_COLORS
from backend.app.core.planetscope_tiler import (
    render_planetscope_rgb_tile,
    render_udm2_tile,
    resolve_scene_paths,
)
from backend.app.core.registry_service import get_study_region_map
from backend.app.routers.regions import REGION_CATALOG
from backend.app.schemas.tiles import (
    BoundsWGS84,
    ColorEntry,
    PlanetScopeSceneMetadata,
    TileMetadata,
)

router = APIRouter()

TRANSPARENT_1X1_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _normalize_any_region(region: str, climate_engine: HistoricalClimateEngine) -> str:
    """Resolve either a Phase 1 satellite study region or an AHP travel corridor."""
    study_map = get_study_region_map()
    for canonical in study_map:
        if canonical.lower() == region.strip().lower():
            return canonical
    return climate_engine.normalize_region_id(region)


def _safe_region_dir(region: str, climate_engine: HistoricalClimateEngine) -> tuple[str, Path]:
    """Validate region against known catalogs and resolve safe subdirectory."""
    canonical = _normalize_any_region(region, climate_engine)
    base = settings.TILES_DIR.resolve()
    target = (base / canonical).resolve()
    if not target.is_relative_to(base):
        raise KeyError(f"Invalid tile region path '{region}'")
    return canonical, target


def _resolve_result_dir(region_dir: Path, result_key: Optional[str]) -> Path:
    if not result_key:
        return region_dir
    cand = (region_dir / result_key).resolve()
    if not cand.is_relative_to(region_dir):
        raise KeyError("Invalid result_key path")
    return cand


@router.get(
    "/classified/{region}/{z}/{x}/{y}.png",
    summary="Stream Web Mercator classified terrain Slippy tile",
)
def get_classified_tile(
    region: str,
    z: int = ApiPath(..., ge=0, le=22),
    x: int = ApiPath(..., ge=0),
    y: int = ApiPath(..., ge=0),
    result_key: Optional[str] = Query(default=None),
    climate_engine: HistoricalClimateEngine = Depends(get_climate_engine),
):
    """Stream cached 256x256 classified PNG tile or transparent 1x1 fallback."""
    _, region_dir = _safe_region_dir(region, climate_engine)
    target_dir = _resolve_result_dir(region_dir, result_key)
    if 11 <= z <= 14:
        tile_path = (target_dir / str(z) / str(x) / f"{y}.png").resolve()
        if tile_path.is_relative_to(target_dir) and tile_path.is_file():
            return FileResponse(
                path=tile_path,
                media_type="image/png",
                headers={
                    "Cache-Control": settings.CACHE_CONTROL_TILES,
                    "X-Tile-Status": "hit",
                },
            )

    return Response(
        content=TRANSPARENT_1X1_PNG,
        media_type="image/png",
        headers={
            "Cache-Control": settings.CACHE_CONTROL_TILES,
            "X-Tile-Status": "missing-fallback",
        },
    )


@router.get(
    "/vectors/{region}/snow_contours.geojson",
    summary="Stream vector snowpack contour GeoJSON overlay",
)
def get_snow_contours(
    region: str,
    result_key: Optional[str] = Query(default=None),
    climate_engine: HistoricalClimateEngine = Depends(get_climate_engine),
):
    """Stream GeoJSON FeatureCollection of snowpack contours or empty collection."""
    _, region_dir = _safe_region_dir(region, climate_engine)
    target_dir = _resolve_result_dir(region_dir, result_key)
    geojson_path = (target_dir / "snow_contours.geojson").resolve()
    if geojson_path.is_relative_to(target_dir) and geojson_path.is_file():
        return FileResponse(
            path=geojson_path,
            media_type="application/geo+json",
            headers={
                "Cache-Control": settings.CACHE_CONTROL_TILES,
                "X-Vector-Status": "hit",
            },
        )

    return JSONResponse(
        content={"type": "FeatureCollection", "features": []},
        media_type="application/geo+json",
        headers={
            "Cache-Control": settings.CACHE_CONTROL_TILES,
            "X-Vector-Status": "missing-fallback",
        },
    )


@router.get(
    "/metadata/{region}",
    response_model=TileMetadata,
    summary="Get tile layer bounds, zoom range, and terrain color palette",
)
def get_tile_metadata(
    region: str,
    result_key: Optional[str] = Query(default=None),
    climate_engine: HistoricalClimateEngine = Depends(get_climate_engine),
) -> TileMetadata:
    """Return bounds, zoom constraints, availability flags, and terrain palette."""
    canonical, region_dir = _safe_region_dir(region, climate_engine)
    target_dir = _resolve_result_dir(region_dir, result_key)
    study_map = get_study_region_map()
    if canonical in study_map:
        west, south, east, north = study_map[canonical].bbox_wgs84
    else:
        west, south, east, north = REGION_CATALOG[canonical].bbox_wgs84

    tiles_available = target_dir.is_dir() and any(target_dir.rglob("*.png"))
    uncertainty_dir = target_dir / "uncertainty"
    uncertainty_available = uncertainty_dir.is_dir() and any(uncertainty_dir.rglob("*.png"))

    is_udm2 = False
    manifest_path = target_dir / "classification_manifest.json"
    if manifest_path.is_file():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            is_udm2 = manifest_data.get("model_id") == "udm2_observation_v1"
        except Exception:
            pass
    elif result_key and "__udm2_observation_v1__" in result_key:
        is_udm2 = True

    if is_udm2:
        palette = {
            str(idx): ColorEntry(label=cls_name, hex=UDM2_OBS_COLORS[cls_name])
            for idx, cls_name in enumerate(UDM2_OBS_CLASSES)
        }
    else:
        palette = {
            str(idx): ColorEntry(label=cls_name, hex=TERRAIN_COLORS[cls_name])
            for idx, cls_name in enumerate(TERRAIN_CLASSES)
        }
    return TileMetadata(
        region_id=canonical,
        min_zoom=11,
        max_zoom=14,
        bounds_wgs84=BoundsWGS84(west=west, south=south, east=east, north=north),
        tile_size=256,
        tiles_available=tiles_available,
        uncertainty_available=uncertainty_available,
        color_palette=palette,
    )


@router.get(
    "/planetscope/metadata/{region}/{scene_id}",
    response_model=PlanetScopeSceneMetadata,
    summary="Get PlanetScope scene sensor, resolution, and licensing metadata",
)
def get_planetscope_metadata(
    region: str,
    scene_id: str,
    climate_engine: HistoricalClimateEngine = Depends(get_climate_engine),
) -> PlanetScopeSceneMetadata:
    """Return sensor type, resolution, availability, and PlanetScope license notice."""
    canonical = _normalize_any_region(region, climate_engine)
    entry, tif_path, udm2_path = resolve_scene_paths(scene_id)
    if not entry:
        raise KeyError(f"Scene '{scene_id}' not found in canonical registry")

    bands = int(entry.get("bands", 4))
    sensor_type = "PlanetScope SuperDove (8-band)" if bands == 8 else "PlanetScope Dove Classic (4-band)"
    return PlanetScopeSceneMetadata(
        scene_id=scene_id,
        region_id=canonical,
        acquisition_date=str(entry.get("acquisition_date") or entry.get("filename_date") or f"{entry['year']}-{entry['month']:02d}"),
        sensor_type=sensor_type,
        bands=bands,
        resolution_m=3.0,
        imagery_available=tif_path is not None,
        has_udm2=udm2_path is not None,
        source_provenance=f"Phase 1 Registry ({entry['filename']})",
        license_notice="PlanetScope imagery © Planet Labs PBC — internal academic/research display only; public redistribution prohibited.",
    )


@router.get(
    "/planetscope/{region}/{scene_id}/{z}/{x}/{y}.png",
    summary="Stream lazy windowed PlanetScope RGB Slippy tile",
)
def get_planetscope_tile(
    region: str,
    scene_id: str,
    z: int = ApiPath(..., ge=0, le=22),
    x: int = ApiPath(..., ge=0),
    y: int = ApiPath(..., ge=0),
    climate_engine: HistoricalClimateEngine = Depends(get_climate_engine),
):
    """Stream 256x256 PlanetScope RGB PNG tile via bounded windowed read."""
    _normalize_any_region(region, climate_engine)
    png_bytes = render_planetscope_rgb_tile(scene_id, z, x, y) if 10 <= z <= 16 else None
    if png_bytes is not None:
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": settings.CACHE_CONTROL_TILES, "X-Tile-Status": "planetscope-hit"},
        )
    return Response(
        content=TRANSPARENT_1X1_PNG,
        media_type="image/png",
        headers={"Cache-Control": settings.CACHE_CONTROL_TILES, "X-Tile-Status": "missing-fallback"},
    )


@router.get(
    "/udm2/{region}/{scene_id}/{z}/{x}/{y}.png",
    summary="Stream lazy windowed UDM2 quality-mask overlay tile",
)
def get_udm2_tile(
    region: str,
    scene_id: str,
    z: int = ApiPath(..., ge=0, le=22),
    x: int = ApiPath(..., ge=0),
    y: int = ApiPath(..., ge=0),
    climate_engine: HistoricalClimateEngine = Depends(get_climate_engine),
):
    """Stream 256x256 UDM2 quality-mask PNG tile (snow/cloud/shadow/haze)."""
    _normalize_any_region(region, climate_engine)
    png_bytes = render_udm2_tile(scene_id, z, x, y) if 10 <= z <= 16 else None
    if png_bytes is not None:
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": settings.CACHE_CONTROL_TILES, "X-Tile-Status": "udm2-hit"},
        )
    return Response(
        content=TRANSPARENT_1X1_PNG,
        media_type="image/png",
        headers={"Cache-Control": settings.CACHE_CONTROL_TILES, "X-Tile-Status": "missing-fallback"},
    )
