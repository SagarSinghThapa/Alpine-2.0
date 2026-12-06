from __future__ import annotations

import io
import json
import math
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds

_SATELLITE_DATA_ROOT = (
    Path(__file__).resolve().parents[3] / "alpine_explorer" / "satellite_data"
)
_SCENES_JSON = (
    Path(__file__).resolve().parents[3]
    / "alpine_explorer"
    / "data"
    / "registry"
    / "scenes.json"
)
_STRIPS_JSON = (
    Path(__file__).resolve().parents[3]
    / "alpine_explorer"
    / "data"
    / "registry"
    / "strips.json"
)

_ORIGIN_SHIFT = 20037508.342789244
_MAX_CACHE_TILES = 128
_tile_cache: OrderedDict[str, bytes] = OrderedDict()


def _tile_to_mercator_bounds(z: int, x: int, y: int) -> Tuple[float, float, float, float]:
    """Convert Slippy XYZ tile coordinates to EPSG:3857 (left, bottom, right, top)."""
    n = 2**z
    lon_left = x / n * 360.0 - 180.0
    lon_right = (x + 1) / n * 360.0 - 180.0
    lat_top = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    lat_bottom = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n))))

    def _to_mx(lon: float) -> float:
        return lon * _ORIGIN_SHIFT / 180.0

    def _to_my(lat: float) -> float:
        lat_c = max(-85.05112878, min(85.05112878, lat))
        return math.log(math.tan((90.0 + lat_c) * math.pi / 360.0)) * _ORIGIN_SHIFT / math.pi

    return (_to_mx(lon_left), _to_my(lat_bottom), _to_mx(lon_right), _to_my(lat_top))


@lru_cache(maxsize=1)
def get_scene_index() -> Dict[str, dict]:
    """Index canonical scenes.json and strips.json by scene_id."""
    merged: Dict[str, dict] = {}
    if _SCENES_JSON.exists():
        raw_s = json.loads(_SCENES_JSON.read_text(encoding="utf-8"))
        for entry in raw_s.values():
            merged[entry["scene_id"]] = entry
    if _STRIPS_JSON.exists():
        raw_st = json.loads(_STRIPS_JSON.read_text(encoding="utf-8"))
        for entry in raw_st.values():
            norm = dict(entry)
            norm["relative_path"] = entry["image_relative_path"]
            norm["has_udm2"] = bool(entry.get("udm2_aligned", False))
            norm["udm2_path"] = entry.get("udm2_relative_path")
            merged[entry["scene_id"]] = norm
    return merged


def resolve_scene_paths(scene_id: str) -> Tuple[Optional[dict], Optional[Path], Optional[Path]]:
    """Resolve scene metadata, GeoTIFF path, and optional UDM2 path safely."""
    entry = get_scene_index().get(scene_id)
    if not entry:
        return None, None, None

    base = _SATELLITE_DATA_ROOT.resolve()
    tif_path = (base / entry["relative_path"]).resolve()
    if not tif_path.is_relative_to(base) or not tif_path.is_file():
        tif_path = None

    udm2_path = None
    if entry.get("has_udm2") and entry.get("udm2_path"):
        cand = (base / entry["udm2_path"]).resolve()
        if cand.is_relative_to(base) and cand.is_file():
            udm2_path = cand

    return entry, tif_path, udm2_path


def _cache_get(key: str) -> Optional[bytes]:
    if key in _tile_cache:
        _tile_cache.move_to_end(key)
        return _tile_cache[key]
    return None


def _cache_put(key: str, val: bytes) -> None:
    _tile_cache[key] = val
    _tile_cache.move_to_end(key)
    if len(_tile_cache) > _MAX_CACHE_TILES:
        _tile_cache.popitem(last=False)


def render_planetscope_rgb_tile(
    scene_id: str, z: int, x: int, y: int
) -> Optional[bytes]:
    """Lazily render a 256x256 RGBA PNG tile using bounded windowed raster reads."""
    cache_key = f"ps:{scene_id}:{z}:{x}:{y}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    entry, tif_path, _ = resolve_scene_paths(scene_id)
    if not entry or tif_path is None:
        return None

    rgb_bands: List[int] = [3, 2, 1] if int(entry.get("bands", 4)) == 4 else [6, 4, 2]
    left, bottom, right, top = _tile_to_mercator_bounds(z, x, y)

    with rasterio.open(tif_path) as src:
        with WarpedVRT(src, crs="EPSG:3857", resampling=Resampling.bilinear) as vrt:
            win = from_bounds(left, bottom, right, top, transform=vrt.transform)
            data = vrt.read(
                rgb_bands,
                window=win,
                out_shape=(3, 256, 256),
            )

    if np.all(data == 0):
        return None

    arr = data.astype(np.float32)
    scale = 255.0 if float(np.max(arr)) <= 1.5 else (255.0 / 3000.0)
    rgb = np.clip(arr * scale, 0, 255).astype(np.uint8)
    alpha = np.where(np.any(data > 0, axis=0), 255, 0).astype(np.uint8)
    rgba = np.dstack([rgb[0], rgb[1], rgb[2], alpha])

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=False)
    png_bytes = buf.getvalue()
    _cache_put(cache_key, png_bytes)
    return png_bytes


def render_udm2_tile(scene_id: str, z: int, x: int, y: int) -> Optional[bytes]:
    """Lazily render a 256x256 UDM2 quality-mask overlay (snow/cloud/shadow/haze)."""
    cache_key = f"udm2:{scene_id}:{z}:{x}:{y}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    _, _, udm2_path = resolve_scene_paths(scene_id)
    if udm2_path is None:
        return None

    left, bottom, right, top = _tile_to_mercator_bounds(z, x, y)
    with rasterio.open(udm2_path) as src:
        if src.count < 6:
            return None
        with WarpedVRT(src, crs="EPSG:3857", resampling=Resampling.nearest) as vrt:
            win = from_bounds(left, bottom, right, top, transform=vrt.transform)
            # UDM2 bands: 2=snow, 3=shadow, 4=light_haze, 5=heavy_haze, 6=cloud
            masks = vrt.read(
                [2, 3, 4, 5, 6],
                window=win,
                out_shape=(5, 256, 256),
            )

    rgba = np.zeros((256, 256, 4), dtype=np.uint8)
    snow = masks[0] > 0
    shadow = masks[1] > 0
    haze = (masks[2] > 0) | (masks[3] > 0)
    cloud = masks[4] > 0

    rgba[snow] = [56, 189, 248, 130]     # sky-400
    rgba[shadow] = [100, 116, 139, 130]  # slate-500
    rgba[haze] = [245, 158, 11, 130]     # amber-500
    rgba[cloud] = [226, 232, 240, 165]   # slate-200

    if np.all(rgba[:, :, 3] == 0):
        return None

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=False)
    png_bytes = buf.getvalue()
    _cache_put(cache_key, png_bytes)
    return png_bytes
