from __future__ import annotations

from typing import Dict, Optional
from pydantic import BaseModel, Field

from alpine_explorer.models.suitability_schemas import (
    ClimateAnomalyAlert,
    PassStatus,
    RiskLevel,
    RoadStatusReport,
    SuitabilityDiagnostic,
    SuitabilityResult,
    TerrainObservation,
    TravelerProfile,
    VerdictEnum,
    WeatherConditions,
)

__all__ = [
    "TravelerProfile",
    "VerdictEnum",
    "PassStatus",
    "RiskLevel",
    "TerrainObservation",
    "WeatherConditions",
    "RoadStatusReport",
    "ClimateAnomalyAlert",
    "SuitabilityDiagnostic",
    "SuitabilityResult",
    "EvaluateSuitabilityRequest",
    "ProfileWeightResponse",
]


class EvaluateSuitabilityRequest(BaseModel):
    """Request contract for multi-criteria environmental suitability evaluation."""

    region_id: str = Field(default="Manali", description="Target mountain region identifier")
    month: int = Field(default=6, ge=1, le=12, description="Travel month index (1=Jan, 12=Dec)")
    traveler_profile: TravelerProfile = Field(
        default=TravelerProfile.CASUAL_TOURIST,
        description="Traveler archetype",
    )
    terrain: Optional[TerrainObservation] = Field(
        default=None,
        description="Optional terrain observation override",
    )
    weather: Optional[WeatherConditions] = Field(
        default=None,
        description="Optional weather conditions override",
    )
    road: Optional[RoadStatusReport] = Field(
        default=None,
        description="Optional road status report override",
    )


class ProfileWeightResponse(BaseModel):
    """AHP traveler profile priority weight vector and Saaty consistency ratio."""

    profile: TravelerProfile
    description: str
    weights: Dict[str, float]
    consistency_ratio: float
