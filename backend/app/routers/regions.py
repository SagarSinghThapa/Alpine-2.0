from __future__ import annotations

from typing import Dict, List
from fastapi import APIRouter, Depends, Path as ApiPath

from alpine_explorer.core.historical_engine import HistoricalClimateEngine
from backend.app.core.dependencies import get_climate_engine
from backend.app.core.registry_service import get_study_regions
from backend.app.schemas.regions import (
    GeoPoint,
    MonthlyClimateProfile,
    RegionMetadata,
    StudyRegionMetadata,
)

router = APIRouter()

REGION_CATALOG: Dict[str, RegionMetadata] = {
    "Manali": RegionMetadata(
        region_id="Manali",
        name="Manali",
        elevation_m=2050,
        center=GeoPoint(lat=32.2396, lon=77.1887),
        bbox_wgs84=[77.16, 32.22, 77.22, 32.26],
        description="Valley floor resort hub and transit gateway to high passes.",
    ),
    "Solang_Valley": RegionMetadata(
        region_id="Solang_Valley",
        name="Solang Valley",
        elevation_m=2560,
        center=GeoPoint(lat=32.3167, lon=77.1583),
        bbox_wgs84=[77.12, 32.28, 77.18, 32.34],
        description="Adventure tourism and winter sports hub with severe snow/avalanche exposure.",
    ),
    "Rohtang_Pass": RegionMetadata(
        region_id="Rohtang_Pass",
        name="Rohtang Pass",
        elevation_m=3978,
        center=GeoPoint(lat=32.3716, lon=77.2466),
        bbox_wgs84=[77.20, 32.34, 77.28, 32.40],
        description="Critical Himalayan ridge crest pass with seasonal blizzard and wind chill closures.",
    ),
    "Leh_Manali_Corridor": RegionMetadata(
        region_id="Leh_Manali_Corridor",
        name="Leh-Manali Corridor",
        elevation_m=3400,
        center=GeoPoint(lat=32.5500, lon=77.2000),
        bbox_wgs84=[77.10, 32.35, 77.40, 32.70],
        description="Strategic high-altitude military and expedition transit route.",
    ),
}


def _to_monthly_profile(region_id: str, month: int, raw: dict) -> MonthlyClimateProfile:
    return MonthlyClimateProfile(
        region_id=region_id,
        month=month,
        month_name=raw["month_name"],
        temp_mean_c=float(raw["temp_mean_c"]),
        temp_std_c=float(raw["temp_std_c"]),
        temp_min_c=float(raw["temp_min_c"]),
        temp_max_c=float(raw["temp_max_c"]),
        precip_mean_mm=float(raw["precip_mean_mm"]),
        precip_std_mm=float(raw["precip_std_mm"]),
        snow_likelihood_pct=float(raw["snow_likelihood_pct"]),
        wind_mean_kmh=float(raw["wind_mean_kmh"]),
        wind_std_kmh=float(raw["wind_std_kmh"]),
        seasonal_norm_score=float(raw["seasonal_norm_score"]),
    )


@router.get("", response_model=List[RegionMetadata], summary="List AHP travel destinations")
def list_regions() -> List[RegionMetadata]:
    """Return metadata for the 4 AHP travel corridors with 10-year climate baselines."""
    return list(REGION_CATALOG.values())


@router.get(
    "/study",
    response_model=List[StudyRegionMetadata],
    summary="List satellite study regions from Phase 1 canonical registry",
)
def list_study_regions() -> List[StudyRegionMetadata]:
    """Return the 4 satellite study regions (Manali, Munsyari, Darjeeling, Ooty) and scenes."""
    return get_study_regions()


@router.get(
    "/{region_id}/climate/annual",
    response_model=List[MonthlyClimateProfile],
    summary="Get 12-month climatology profile for a region",
)
def get_annual_climate(
    region_id: str,
    climate_engine: HistoricalClimateEngine = Depends(get_climate_engine),
) -> List[MonthlyClimateProfile]:
    """Return 12 monthly 10-year statistical climate profiles for the requested region."""
    canonical = climate_engine.normalize_region_id(region_id)
    return [
        _to_monthly_profile(canonical, m, climate_engine.get_profile(canonical, m))
        for m in range(1, 13)
    ]


@router.get(
    "/{region_id}/climate/{month}",
    response_model=MonthlyClimateProfile,
    summary="Get single-month climatology profile for a region",
)
def get_monthly_climate(
    region_id: str,
    month: int = ApiPath(..., ge=1, le=12, description="Month index 1..12"),
    climate_engine: HistoricalClimateEngine = Depends(get_climate_engine),
) -> MonthlyClimateProfile:
    """Return 10-year statistical climate profile for a region and month."""
    canonical = climate_engine.normalize_region_id(region_id)
    raw = climate_engine.get_profile(canonical, month)
    return _to_monthly_profile(canonical, month, raw)
