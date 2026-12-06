from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field

from alpine_explorer.models.suitability_schemas import (
    RoadStatusReport,
    TerrainObservation,
    TravelerProfile,
    WeatherConditions,
)


class AssistantQueryRequest(BaseModel):
    """Request payload for the grounded agentic travel assistant."""

    query: str = Field(..., min_length=1, max_length=1000)
    region_id: str = Field(default="Manali")
    study_region_id: Optional[str] = Field(default=None)
    month: int = Field(default=6, ge=1, le=12)
    traveler_profile: TravelerProfile = Field(default=TravelerProfile.CASUAL_TOURIST)
    terrain: Optional[TerrainObservation] = None
    weather: Optional[WeatherConditions] = None
    road: Optional[RoadStatusReport] = None


class ToolCallTrace(BaseModel):
    """Sandboxed tool execution trace for full answer grounding."""

    tool_name: str
    arguments: Dict[str, object]
    provenance: str


class AssistantQueryResponse(BaseModel):
    """Grounded response with tool traces, provenance, and safety refusal flag."""

    answer: str
    safety_refusal: bool = False
    refusal_reason: Optional[str] = None
    tool_calls_used: List[ToolCallTrace] = Field(default_factory=list)
    provenance: Dict[str, str] = Field(default_factory=dict)
    verdict: Optional[str] = None
    final_score: Optional[float] = None
