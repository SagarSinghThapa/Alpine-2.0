from __future__ import annotations

from typing import List
from fastapi import APIRouter, Depends

from alpine_explorer.core.ahp_engine import AHPEngine
from alpine_explorer.core.suitability_engine import EnvironmentalSuitabilityEngine
from alpine_explorer.models.suitability_schemas import (
    SuitabilityResult,
    TerrainObservation,
    TravelerProfile,
)
from backend.app.core.dependencies import get_suitability_engine
from backend.app.schemas.suitability import (
    EvaluateSuitabilityRequest,
    ProfileWeightResponse,
)

router = APIRouter()

_PROFILE_DESCRIPTIONS = {
    TravelerProfile.CASUAL_TOURIST: "Prioritizes pass/road accessibility and comfortable weather over steep terrain exposure.",
    TravelerProfile.HIGH_ALTITUDE_TREKKER: "Prioritizes terrain stability and weather safety; tolerates trail/pass restrictions.",
    TravelerProfile.EMERGENCY_TRANSPORT: "Heavily prioritizes corridor passability and rapid transit viability under strict safety gates.",
}


@router.post(
    "/evaluate",
    response_model=SuitabilityResult,
    summary="Evaluate multi-criteria environmental travel suitability",
)
def evaluate_suitability(
    req: EvaluateSuitabilityRequest,
    engine: EnvironmentalSuitabilityEngine = Depends(get_suitability_engine),
) -> SuitabilityResult:
    """
    Evaluate AHP travel suitability for a mountain region and month.
    Falls back to 10-year monthly baselines when telemetry overrides are omitted.
    """
    canonical_region = engine.climate_engine.normalize_region_id(req.region_id)

    if req.terrain is None:
        profile = engine.climate_engine.get_profile(canonical_region, req.month)
        snow_frac = min(0.65, max(0.0, float(profile["snow_likelihood_pct"]) / 100.0 * 0.7))
        terrain = TerrainObservation(
            forest_fraction=max(0.05, round(0.45 - snow_frac * 0.4, 3)),
            snow_ice_fraction=round(snow_frac, 3),
            water_fraction=0.08,
            urban_fraction=0.07,
            barren_fraction=round(max(0.05, 1.0 - (0.45 - snow_frac * 0.4) - snow_frac - 0.15 - 0.10), 3),
            cloud_fraction=0.10,
            mean_entropy=0.15,
            p95_entropy=0.25,
            slope_steepness_deg=18.0,
        )
        terrain_provenance = "REGIONAL_BASELINE_FALLBACK"
    else:
        terrain = req.terrain
        terrain_provenance = "CLIENT_TELEMETRY"

    result = engine.evaluate(
        terrain=terrain,
        weather=req.weather,
        road=req.road,
        region_id=canonical_region,
        month=req.month,
        profile=req.traveler_profile,
    )

    result.data_provenance["terrain"] = terrain_provenance
    if req.weather is not None:
        result.data_provenance["weather"] = "CLIENT_TELEMETRY"
    if req.road is not None:
        result.data_provenance["road"] = "CLIENT_TELEMETRY"

    return result


@router.get(
    "/profiles",
    response_model=List[ProfileWeightResponse],
    summary="List calibrated AHP traveler profiles and consistency ratios",
)
def list_profiles() -> List[ProfileWeightResponse]:
    """Return the 3 pre-calibrated AHP traveler profiles with normalized weights and CR."""
    responses: List[ProfileWeightResponse] = []
    for prof in (
        TravelerProfile.CASUAL_TOURIST,
        TravelerProfile.HIGH_ALTITUDE_TREKKER,
        TravelerProfile.EMERGENCY_TRANSPORT,
    ):
        ahp = AHPEngine(prof)
        weights_dict = {
            name: round(float(w), 4) for name, w in zip(ahp.CRITERIA_NAMES, ahp.weights)
        }
        responses.append(
            ProfileWeightResponse(
                profile=prof,
                description=_PROFILE_DESCRIPTIONS[prof],
                weights=weights_dict,
                consistency_ratio=round(float(ahp.cr), 4),
            )
        )
    return responses
