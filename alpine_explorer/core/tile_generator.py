"""
Alpine Explorer 2.0 - Web Mercator XYZ Slippy Tile Generator.

Implements requirement GEO-03 and decisions D-13 through D-16:
- Slippy map bounding box coordinate math (lon_lat_to_tile, tile_to_lon_lat, tile_bounds_3857).
- Bounded zoom range levels 11 to 14 (~76 m/px to ~9.5 m/px).
- Windowed reprojection to Web Mercator (EPSG:3857) via rasterio.warp.reproject:
  - Resampling.nearest for discrete uint8 classified terrain rasters.
  - Resampling.bilinear for continuous float32 uncertainty rasters.
- 4-channel RGBA PNG rendering with Alpha=0 for NoData pixels (255) and Alpha=255
  for valid terrain classes from TERRAIN_COLORS.
- Multi-threaded tile rendering using concurrent.futures.ThreadPoolExecutor.
- Static XYZ directory structure {output_dir}/{z}/{x}/{y}.png with latency < 10 ms.
- Provenance manifest generation (tiles_manifest.json).
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
import pyproj
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

from alpine_explorer.config import TERRAIN_CLASSES, TERRAIN_COLORS

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Web Mercator & Slippy Tile Constants
# ─────────────────────────────────────────────────────────────────────────────

WEB_MERCATOR_CRS: str = "EPSG:3857"
WGS84_CRS: str = "EPSG:4326"
EARTH_RADIUS_METERS: float = 6378137.0
WEB_MERCATOR_HALF_CIRCUMFERENCE: float = 20037508.342789244  # pi * R
TILE_SIZE: int = 256
NODATA_VALUE: int = 255
MAX_LATITUDE: float = 85.05112877980659  # Lat limit where Mercator y reaches pole bounds

# Default 4-channel RGBA palette matching TERRAIN_COLORS
DEFAULT_TILE_COLOR_TABLE: Dict[int, Tuple[int, int, int, int]] = {
    0: (45, 106, 79, 255),    # Forest (#2d6a4f)
    1: (168, 218, 220, 255),  # Snow/Ice (#a8dadc)
    2: (69, 123, 157, 255),   # Water (#457b9d)
    3: (233, 196, 106, 255),  # Urban (#e9c46a)
    4: (108, 88, 76, 255),    # Barren (#6c584c)
    5: (176, 190, 197, 255),  # Cloud (#b0bec5)
    255: (0, 0, 0, 0),        # NoData transparent
}


class TileGenerationSummary(BaseModel):
    """Metadata summary of Web Mercator XYZ Slippy tile generation."""
    scene_id: str
    min_zoom: int
    max_zoom: int
    tile_count: int
    output_dir: str
    elapsed_seconds: float
    manifest_path: Optional[str] = None
    zoom_distribution: Dict[int, int] = Field(default_factory=dict)
    bounds_wgs84: Dict[str, float] = Field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Slippy Map Coordinate Mathematics
# ─────────────────────────────────────────────────────────────────────────────

def lon_lat_to_tile(
    lon: float,
    lat: float,
    zoom: int,
    fractional: bool = False,
) -> Tuple[Union[int, float], Union[int, float]]:
    r"""
    Converts WGS84 geographic coordinates (longitude, latitude in degrees)
    to Web Mercator Slippy tile coordinates (x, y) at a given zoom level:

    .. math::
        x = \frac{\text{lon} + 180}{360} \cdot 2^{\text{zoom}}
        y = \left(1 - \frac{\ln(\tan(\text{lat}\cdot\frac{\pi}{180}) + \sec(\text{lat}\cdot\frac{\pi}{180}))}{\pi}\right) \cdot 2^{\text{zoom}-1}

    Parameters:
        lon: Longitude in degrees [-180, 180].
        lat: Latitude in degrees [-85.0511, 85.0511].
        zoom: Integer zoom level (e.g. 11 to 14).
        fractional: If True, returns exact continuous float tile coordinates;
                    if False, returns discrete floored integer tile coordinates.

    Returns:
        (x, y) tile coordinates.
    """
    clamped_lat = max(min(float(lat), MAX_LATITUDE), -MAX_LATITUDE)
    lat_rad = math.radians(clamped_lat)
    n = 2.0 ** zoom

    x_val = ((float(lon) + 180.0) / 360.0) * n
    # y calculation: sec(theta) + tan(theta) = 1/cos(theta) + tan(theta)
    sec_tan = (1.0 / math.cos(lat_rad)) + math.tan(lat_rad)
    y_val = (1.0 - (math.log(max(sec_tan, 1e-12)) / math.pi)) * (2.0 ** (zoom - 1))

    if fractional:
        return float(x_val), float(y_val)
    return int(math.floor(x_val)), int(math.floor(y_val))


def tile_to_lon_lat(
    x: Union[int, float],
    y: Union[int, float],
    zoom: int,
) -> Tuple[float, float]:
    r"""
    Inverse Slippy tile coordinate mapping: converts tile coordinates (x, y)
    at a given zoom level back to WGS84 geographic coordinates (lon, lat) in degrees:

    .. math::
        \text{lon} = \frac{x}{2^{\text{zoom}}} \cdot 360 - 180
        \text{lat} = \frac{180}{\pi} \arctan\left(\sinh\left(\pi \left(1 - 2\frac{y}{2^{\text{zoom}}}\right)\right)\right)

    For integer tile coordinates, this evaluates to the north-west corner of the tile.
    For continuous fractional tile coordinates, this exactly inverts lon_lat_to_tile.
    """
    n = 2.0 ** zoom
    lon = (float(x) / n) * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - (2.0 * float(y)) / n)))
    lat = math.degrees(lat_rad)
    return float(lon), float(lat)


def tile_bounds_3857(
    x: int,
    y: int,
    zoom: int,
) -> Tuple[float, float, float, float]:
    r"""
    Computes the bounding box of a Slippy tile in EPSG:3857 (Web Mercator meters):
    Returns (min_x, min_y, max_x, max_y) / (west, south, east, north).
    """
    c = WEB_MERCATOR_HALF_CIRCUMFERENCE
    tile_size_m = (2.0 * c) / (2.0 ** zoom)

    min_x = float(x) * tile_size_m - c
    max_x = float(x + 1) * tile_size_m - c
    max_y = c - float(y) * tile_size_m
    min_y = c - float(y + 1) * tile_size_m

    return min_x, min_y, max_x, max_y


# ─────────────────────────────────────────────────────────────────────────────
# 3. TileGenerator Implementation
# ─────────────────────────────────────────────────────────────────────────────

class TileGenerator:
    """
    Generates static Web Mercator (EPSG:3857) XYZ Slippy tiles from classified
    terrain and uncertainty GeoTIFF rasters with transparent NoData margins.
    """

    def __init__(
        self,
        color_table: Optional[Dict[int, Tuple[int, int, int, int]]] = None,
    ) -> None:
        """
        Initializes TileGenerator with an RGBA color lookup table.
        If color_table is not specified, defaults to DEFAULT_TILE_COLOR_TABLE.
        """
        if color_table is not None:
            self.color_table = dict(color_table)
        else:
            self.color_table = dict(DEFAULT_TILE_COLOR_TABLE)

    def _compute_scene_tile_bounds(
        self,
        src_bounds: Any,
        src_crs: Any,
        zoom: int,
    ) -> Tuple[int, int, int, int]:
        """
        Computes the bounding tile coordinates (min_x, max_x, min_y, max_y)
        covering the source bounding box at the specified zoom level.
        """
        if hasattr(src_bounds, "left"):
            left, bottom, right, top = (
                src_bounds.left,
                src_bounds.bottom,
                src_bounds.right,
                src_bounds.top,
            )
        else:
            left, bottom, right, top = src_bounds

        src_crs_str = src_crs.to_string() if hasattr(src_crs, "to_string") else str(src_crs)
        transformer = pyproj.Transformer.from_crs(src_crs_str, WGS84_CRS, always_xy=True)

        xs = [left, left, right, right]
        ys = [bottom, top, bottom, top]
        lons, lats = transformer.transform(xs, ys)

        min_lon, max_lon = min(lons), max(lons)
        min_lat, max_lat = min(lats), max(lats)

        # Tile coordinate conversions
        x_min, y_max_tile = lon_lat_to_tile(min_lon, min_lat, zoom)
        x_max, y_min_tile = lon_lat_to_tile(max_lon, max_lat, zoom)

        max_tile_idx = (2 ** zoom) - 1
        min_x = max(0, min(int(x_min), int(x_max)))
        max_x = min(max_tile_idx, max(int(x_min), int(x_max)))
        min_y = max(0, min(int(y_min_tile), int(y_max_tile)))
        max_y = min(max_tile_idx, max(int(y_min_tile), int(y_max_tile)))

        return min_x, max_x, min_y, max_y

    def render_tile_from_array(
        self,
        tile_data: np.ndarray,
        output_tile_path: Union[str, Path],
        is_discrete: bool = True,
        skip_empty: bool = True,
    ) -> bool:
        """
        Converts a 2D tile array into a 4-channel RGBA image and saves it as a PNG:
        - Discrete: uint8 classes 0..5 mapped to RGBA, NoData=255 has Alpha=0.
        - Continuous: float32 uncertainty in [0, 1] mapped to RGBA gradient, NaN has Alpha=0.
        Returns True if tile contains valid (non-NoData) pixels.
        """
        out_p = Path(output_tile_path)
        h, w = tile_data.shape[-2], tile_data.shape[-1]
        rgba = np.zeros((h, w, 4), dtype=np.uint8)

        if is_discrete:
            has_valid = bool(np.any(tile_data != NODATA_VALUE))
            if not has_valid and skip_empty:
                return False

            for class_id, (r, g, b, a) in self.color_table.items():
                mask = (tile_data == class_id)
                if np.any(mask):
                    rgba[mask] = [r, g, b, a]
        else:
            valid_mask = ~np.isnan(tile_data)
            has_valid = bool(np.any(valid_mask))
            if not has_valid and skip_empty:
                return False

            if has_valid:
                vals = np.clip(tile_data[valid_mask], 0.0, 1.0)
                # Gradient: low uncertainty=amber/gold, high uncertainty=magenta/red
                rgba[valid_mask, 0] = (vals * 230 + (1.0 - vals) * 50).astype(np.uint8)
                rgba[valid_mask, 1] = ((1.0 - vals) * 180).astype(np.uint8)
                rgba[valid_mask, 2] = (vals * 80 + (1.0 - vals) * 120).astype(np.uint8)
                rgba[valid_mask, 3] = (vals * 180 + 70).astype(np.uint8)

        out_p.parent.mkdir(parents=True, exist_ok=True)
        img = Image.fromarray(rgba, "RGBA")
        img.save(str(out_p), "PNG", optimize=True)
        return has_valid

    def render_single_tile(
        self,
        src_tif_path: Union[str, Path, rasterio.io.DatasetReader, np.ndarray],
        z: int,
        x: int,
        y: int,
        output_tile_path: Union[str, Path],
        is_discrete: bool = True,
        skip_empty: bool = True,
    ) -> bool:
        """
        Renders a single Web Mercator XYZ tile (256x256) by windowed reprojection.
        - Discrete: Resampling.nearest to strictly prevent artificial class interpolation.
        - Continuous: Resampling.bilinear for smooth uncertainty surface reprojection.
        """
        # If passed a raw numpy array directly (e.g. for synthetic unit tests)
        if isinstance(src_tif_path, np.ndarray):
            return self.render_tile_from_array(
                tile_data=src_tif_path,
                output_tile_path=output_tile_path,
                is_discrete=is_discrete,
                skip_empty=skip_empty,
            )

        min_x, min_y, max_x, max_y = tile_bounds_3857(x, y, z)
        dst_transform = from_bounds(min_x, min_y, max_x, max_y, TILE_SIZE, TILE_SIZE)

        if is_discrete:
            dst_array = np.full((TILE_SIZE, TILE_SIZE), NODATA_VALUE, dtype=np.uint8)
            resampling = Resampling.nearest
            dst_nodata: Union[int, float] = NODATA_VALUE
        else:
            dst_array = np.full((TILE_SIZE, TILE_SIZE), np.nan, dtype=np.float32)
            resampling = Resampling.bilinear
            dst_nodata = float("nan")

        def _do_reproject(src_ds: rasterio.io.DatasetReader) -> None:
            src_nd = src_ds.nodata if src_ds.nodata is not None else dst_nodata
            reproject(
                source=rasterio.band(src_ds, 1),
                destination=dst_array,
                src_transform=src_ds.transform,
                src_crs=src_ds.crs,
                dst_transform=dst_transform,
                dst_crs=WEB_MERCATOR_CRS,
                resampling=resampling,
                src_nodata=src_nd,
                dst_nodata=dst_nodata,
            )

        if isinstance(src_tif_path, (str, Path)):
            with rasterio.open(str(src_tif_path)) as src_ds:
                _do_reproject(src_ds)
        else:
            _do_reproject(src_tif_path)

        return self.render_tile_from_array(
            tile_data=dst_array,
            output_tile_path=output_tile_path,
            is_discrete=is_discrete,
            skip_empty=skip_empty,
        )

    def generate_tiles(
        self,
        classified_tif_path: Union[str, Path],
        output_dir: Union[str, Path],
        min_zoom: int = 11,
        max_zoom: int = 14,
        num_workers: int = 4,
        is_discrete: bool = True,
    ) -> TileGenerationSummary:
        """
        Generates static Web Mercator Slippy tiles across zoom levels [min_zoom, max_zoom]
        using multi-threaded concurrency. Writes tiles_manifest.json upon completion.
        """
        start_time = time.time()
        src_p = Path(classified_tif_path)
        out_d = Path(output_dir)
        out_d.mkdir(parents=True, exist_ok=True)

        with rasterio.open(src_p) as src:
            src_bounds = src.bounds
            src_crs = src.crs

        # Compute scene WGS84 bounds
        src_crs_str = src_crs.to_string() if hasattr(src_crs, "to_string") else str(src_crs)
        transformer = pyproj.Transformer.from_crs(src_crs_str, WGS84_CRS, always_xy=True)
        xs = [src_bounds.left, src_bounds.left, src_bounds.right, src_bounds.right]
        ys = [src_bounds.bottom, src_bounds.top, src_bounds.bottom, src_bounds.top]
        lons, lats = transformer.transform(xs, ys)
        bounds_wgs84 = {
            "min_lon": round(float(min(lons)), 6),
            "max_lon": round(float(max(lons)), 6),
            "min_lat": round(float(min(lats)), 6),
            "max_lat": round(float(max(lats)), 6),
        }

        # Build task list across all zoom levels
        tasks: List[Tuple[int, int, int, Path]] = []
        for z in range(min_zoom, max_zoom + 1):
            min_x, max_x, min_y, max_y = self._compute_scene_tile_bounds(src_bounds, src_crs, z)
            for x in range(min_x, max_x + 1):
                col_dir = out_d / str(z) / str(x)
                col_dir.mkdir(parents=True, exist_ok=True)
                for y in range(min_y, max_y + 1):
                    tile_path = col_dir / f"{y}.png"
                    tasks.append((z, x, y, tile_path))

        total_rendered = 0
        zoom_dist: Dict[int, int] = {z: 0 for z in range(min_zoom, max_zoom + 1)}

        def _worker_task(task_spec: Tuple[int, int, int, Path]) -> Tuple[int, bool]:
            tz, tx, ty, tpath = task_spec
            written = self.render_single_tile(
                src_tif_path=str(src_p),
                z=tz,
                x=tx,
                y=ty,
                output_tile_path=tpath,
                is_discrete=is_discrete,
                skip_empty=True,
            )
            return tz, written

        # Multi-threaded execution
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = executor.map(_worker_task, tasks)
            for tz, written in results:
                if written:
                    total_rendered += 1
                    zoom_dist[tz] += 1

        elapsed = time.time() - start_time

        # Write manifest
        manifest_path = out_d / "tiles_manifest.json"
        manifest_data = {
            "scene_id": src_p.stem,
            "source_raster_path": str(src_p.resolve()),
            "min_zoom": min_zoom,
            "max_zoom": max_zoom,
            "tile_count": total_rendered,
            "zoom_distribution": zoom_dist,
            "output_dir": str(out_d.resolve()),
            "bounds_wgs84": bounds_wgs84,
            "elapsed_seconds": round(elapsed, 2),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)

        return TileGenerationSummary(
            scene_id=src_p.stem,
            min_zoom=min_zoom,
            max_zoom=max_zoom,
            tile_count=total_rendered,
            output_dir=str(out_d.resolve()),
            elapsed_seconds=elapsed,
            manifest_path=str(manifest_path),
            zoom_distribution=zoom_dist,
            bounds_wgs84=bounds_wgs84,
        )
