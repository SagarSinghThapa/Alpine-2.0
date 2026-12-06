from __future__ import annotations

from typing import List
from pydantic import BaseModel, Field


class GeoPoint(BaseModel):
    """Geographic coordinate in WGS84 decimal degrees."""

    lat: float
    lon: float


class RegionMetadata(BaseModel):
    """Canonical AHP travel corridor metadata with 10-year climate baselines."""

    region_id: str
    name: str
    elevation_m: int
    center: GeoPoint
    bbox_wgs84: List[float]  # [min_lon, min_lat, max_lon, max_lat]
    description: str


class SceneAcquisition(BaseModel):
    """Single satellite scene or SuperDove strip acquisition from Phase 1 registries."""

    scene_id: str
    filename: str
    asset_type: str = "composite"
    year: int
    month: int = Field(ge=1, le=12)
    acquisition_date: str
    date_provenance: str
    bands: int
    crs: str
    bbox_wgs84: List[float]
    has_udm2: bool
    is_duplicate: bool
    exclude_from_splits: bool


class StudyRegionMetadata(BaseModel):
    """Satellite study region backed by Phase 1 canonical registry."""

    region_id: str
    name: str
    state: str
    elevation_m: int
    center: GeoPoint
    bbox_wgs84: List[float]
    scene_count: int
    has_climate_baseline: bool
    scenes: List[SceneAcquisition]


class MonthlyClimateProfile(BaseModel):
    """10-year monthly climatological baseline profile."""

    region_id: str
    month: int = Field(ge=1, le=12)
    month_name: str
    temp_mean_c: float
    temp_std_c: float
    temp_min_c: float
    temp_max_c: float
    precip_mean_mm: float
    precip_std_mm: float
    snow_likelihood_pct: float
    wind_mean_kmh: float
    wind_std_kmh: float
    seasonal_norm_score: float
