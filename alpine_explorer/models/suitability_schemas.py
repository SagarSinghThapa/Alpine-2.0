from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class TravelerProfile(str, Enum):
    CASUAL_TOURIST = "CASUAL_TOURIST"
    HIGH_ALTITUDE_TREKKER = "HIGH_ALTITUDE_TREKKER"
    EMERGENCY_TRANSPORT = "EMERGENCY_TRANSPORT"
    CUSTOM = "CUSTOM"


class VerdictEnum(str, Enum):
    SAFE = "SAFE"
    CAUTION = "CAUTION"
    HAZARDOUS = "HAZARDOUS"
    DATA_INSUFFICIENT = "DATA_INSUFFICIENT"


class PassStatus(str, Enum):
    OPEN = "OPEN"
    RESTRICTED = "RESTRICTED"
    CLOSED = "CLOSED"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    EXTREME = "EXTREME"


class InconsistentAHPMatrixError(ValueError):
    """Raised when an AHP pairwise comparison matrix exceeds the Saaty Consistency Ratio threshold (CR >= 0.10)."""
    pass


class TerrainObservation(BaseModel):
    """Machine learning raster inference outputs and spatial terrain features."""
    forest_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    snow_ice_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    water_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    urban_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    barren_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    cloud_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    mean_entropy: float = Field(default=0.0, ge=0.0, le=1.0)
    p95_entropy: float = Field(default=0.0, ge=0.0, le=1.0)
    slope_steepness_deg: float = Field(default=0.0, ge=0.0, le=90.0)


class WeatherConditions(BaseModel):
    """External live or forecast weather telemetry."""
    temperature_c: float
    wind_speed_kmh: float = Field(ge=0.0)
    precipitation_rate_mmh: float = Field(default=0.0, ge=0.0)
    visibility_m: float = Field(default=10000.0, ge=0.0)
    blizzard_warning: bool = False
    avalanche_risk: RiskLevel = RiskLevel.LOW


class RoadStatusReport(BaseModel):
    """External road, trail, and infrastructure reports."""
    pass_status: PassStatus = PassStatus.OPEN
    active_landslide: bool = False
    surface_ice: bool = False
    trail_viable: bool = True


class ClimateAnomalyAlert(BaseModel):
    """Climatological statistical anomaly descriptor against 10-year monthly baselines."""
    taxonomy_key: str
    variable_name: str
    observed_value: float
    baseline_mean: float
    baseline_std: float
    z_score: Optional[float] = None
    surge_ratio: Optional[float] = None
    severity: str  # "MODERATE" or "SEVERE"
    narrative: str


class SuitabilityDiagnostic(BaseModel):
    """Mathematical explainability breakdown for suitability scoring."""
    raw_score: float
    uncertainty_deduction: float = 0.0
    cloud_deduction: float = 0.0
    acute_clamp_applied: bool = False
    acute_clamp_reasons: List[str] = Field(default_factory=list)
    sensitivity_gradients: Dict[str, float] = Field(default_factory=dict)
    tipping_point_margins: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    sub_reasons: Dict[str, List[str]] = Field(default_factory=dict)


class SuitabilityResult(BaseModel):
    """Public data contract for environmental travel suitability evaluation."""
    final_score: float = Field(ge=0.0, le=100.0)
    verdict: VerdictEnum
    traveler_profile: TravelerProfile
    criteria_weights: Dict[str, float]
    sub_scores: Dict[str, float]
    diagnostics: SuitabilityDiagnostic
    anomaly_alerts: List[ClimateAnomalyAlert] = Field(default_factory=list)
    data_provenance: Dict[str, str] = Field(default_factory=dict)
    narrative_advisory: str
