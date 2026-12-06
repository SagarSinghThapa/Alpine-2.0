from __future__ import annotations

from typing import Dict
from pydantic import BaseModel


class BoundsWGS84(BaseModel):
    """Geographic bounding box in WGS84."""

    west: float
    south: float
    east: float
    north: float


class ColorEntry(BaseModel):
    """Terrain class label and hex color entry."""

    label: str
    hex: str


class TileMetadata(BaseModel):
    """Metadata for Web Mercator XYZ Slippy tile layer."""

    region_id: str
    min_zoom: int = 11
    max_zoom: int = 14
    bounds_wgs84: BoundsWGS84
    tile_size: int = 256
    tiles_available: bool = False
    uncertainty_available: bool = False
    color_palette: Dict[str, ColorEntry]


class PlanetScopeSceneMetadata(BaseModel):
    """Metadata and licensing provenance for a PlanetScope GeoTIFF scene."""

    scene_id: str
    region_id: str
    acquisition_date: str
    sensor_type: str
    bands: int
    resolution_m: float = 3.0
    imagery_available: bool
    has_udm2: bool
    source_provenance: str
    license_notice: str
