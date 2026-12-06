from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from alpine_explorer.core.ahp_engine import AHPEngine
from alpine_explorer.core.historical_engine import HistoricalClimateEngine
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


class EnvironmentalSuitabilityEngine:
    """
    Multi-Criteria Environmental Suitability Engine for Alpine Explorer 2.0.
    Synthesizes Phase 9 ML terrain rasters, live weather telemetry, civil road/trail
    infrastructure reports, and 10-year regional climatological baselines into
    explainable, safety-hardened travel suitability decisions.
    """

    def __init__(
        self,
        ahp_engine: Optional[AHPEngine] = None,
        climate_engine: Optional[HistoricalClimateEngine] = None,
        logger: Any = None,
    ):
        self.climate_engine = climate_engine or HistoricalClimateEngine()
        self.logger = logger

        # Cache pre-instantiated AHP engines per profile for microsecond evaluation
        self._ahp_engines: Dict[TravelerProfile, AHPEngine] = {}
        for p in [
            TravelerProfile.CASUAL_TOURIST,
            TravelerProfile.HIGH_ALTITUDE_TREKKER,
            TravelerProfile.EMERGENCY_TRANSPORT,
        ]:
            self._ahp_engines[p] = AHPEngine(p)

        self.default_ahp = ahp_engine or self._ahp_engines[TravelerProfile.CASUAL_TOURIST]

    def _get_ahp_engine(
        self, profile: TravelerProfile, custom_matrix: Optional[np.ndarray] = None
    ) -> AHPEngine:
        """Retrieves or instantiates the AHP engine for the requested profile."""
        if profile == TravelerProfile.CUSTOM:
            return AHPEngine(TravelerProfile.CUSTOM, custom_matrix=custom_matrix)
        if profile in self._ahp_engines:
            return self._ahp_engines[profile]
        return self.default_ahp

    # ── Hierarchical Fallback Cascades with Data Provenance (Decision D-03) ──
    def _fallback_weather(self, region_id: str, month: int) -> WeatherConditions:
        """Fallback to 10-year monthly climatological baseline when live weather API is offline."""
        profile = self.climate_engine.get_profile(region_id, month)
        return WeatherConditions(
            temperature_c=float(profile["temp_mean_c"]),
            wind_speed_kmh=float(profile["wind_mean_kmh"]),
            precipitation_rate_mmh=0.0,
            visibility_m=10000.0,
            blizzard_warning=False,
            avalanche_risk=RiskLevel.LOW,
        )

    def _fallback_road(self, region_id: str, month: int) -> RoadStatusReport:
        """Fallback to seasonal norms for mountain passes when road reports are unavailable."""
        canonical = self.climate_engine.normalize_region_id(region_id)
        if canonical in ["Rohtang_Pass", "Leh_Manali_Corridor"]:
            # Closed in winter & early spring (Nov to Apr)
            is_winter_closure = month in [1, 2, 3, 4, 11, 12]
            status = PassStatus.CLOSED if is_winter_closure else PassStatus.OPEN
        else:
            status = PassStatus.OPEN

        return RoadStatusReport(
            pass_status=status,
            active_landslide=False,
            surface_ice=False,
            trail_viable=True,
        )

    # ── Continuous Criterion Sub-Score Transfer Functions (Decision D-02) ──
    def _score_terrain(self, terrain: TerrainObservation) -> Tuple[float, List[str]]:
        """
        Continuous scoring function for Terrain Safety Criterion C1 in [0.0, 100.0].
        Evaluates snow/ice coverage, steep slope avalanche terrain, barren scree,
        and protective forest stability.
        """
        s0 = 80.0
        reasons: List[str] = [f"Base terrain score: {s0:.1f}"]
        p_snow = 0.0

        if terrain.snow_ice_fraction > 0.40:
            p_snow = 70.0
            reasons.append(f"Severe snow/ice cover ({terrain.snow_ice_fraction*100:.1f}% > 40%): -{p_snow:.1f}")
        elif terrain.snow_ice_fraction > 0.20:
            p_snow = 40.0 * ((terrain.snow_ice_fraction - 0.10) / 0.10)
            reasons.append(f"Moderate snow/ice cover ({terrain.snow_ice_fraction*100:.1f}%): -{p_snow:.1f}")
        elif terrain.snow_ice_fraction >= 0.05:
            p_snow = 15.0 * (terrain.snow_ice_fraction / 0.20)
            reasons.append(f"Light snow/ice patches ({terrain.snow_ice_fraction*100:.1f}%): -{p_snow:.1f}")

        # Steep slope snow penalty
        p_slope_snow = 0.0
        if terrain.slope_steepness_deg > 30.0 and terrain.snow_ice_fraction > 0.15:
            p_slope_snow = 25.0 * ((terrain.slope_steepness_deg - 30.0) / 20.0)
            reasons.append(
                f"Steep snow slope ({terrain.slope_steepness_deg:.1f}° with {terrain.snow_ice_fraction*100:.1f}% snow): -{p_slope_snow:.1f}"
            )

        # Barren rockfall penalty
        p_barren = 0.0
        if terrain.barren_fraction > 0.35:
            p_barren = 25.0 * ((terrain.barren_fraction - 0.35) / 0.35)
            reasons.append(f"Loose scree / rockfall zone ({terrain.barren_fraction*100:.1f}%): -{p_barren:.1f}")

        # Water / flood penalty
        p_water = 0.0
        if terrain.water_fraction > 0.20:
            p_water = 35.0 * ((terrain.water_fraction - 0.20) / 0.30)
            reasons.append(f"Waterlogged / flood margin ({terrain.water_fraction*100:.1f}%): -{p_water:.1f}")

        # Forest stability bonus
        b_forest = 0.0
        if terrain.forest_fraction > 0.30:
            b_forest = 10.0 * min(1.0, (terrain.forest_fraction - 0.30) / 0.30)
            reasons.append(f"Dense forest ground stabilization ({terrain.forest_fraction*100:.1f}%): +{b_forest:.1f}")

        score = max(0.0, min(100.0, s0 - p_snow - p_slope_snow - p_barren - p_water + b_forest))
        return round(score, 1), reasons

    def _score_weather(self, weather: WeatherConditions) -> Tuple[float, List[str]]:
        """
        Continuous scoring function for Current Weather Criterion C2 in [0.0, 100.0].
        Incorporates Environment Canada / NOAA wind chill formula, gale wind penalties,
        precipitation rates, and visibility degradation.
        """
        s0 = 85.0
        reasons: List[str] = [f"Base weather score: {s0:.1f}"]

        # Wind chill temperature Twc via NOAA formula
        t = weather.temperature_c
        v = weather.wind_speed_kmh

        if v > 4.8:
            v_pow = v ** 0.16
            t_wc = 13.12 + (0.6215 * t) - (11.37 * v_pow) + (0.3965 * t * v_pow)
        else:
            t_wc = t

        p_cold = 0.0
        if t_wc < -20.0:
            p_cold = min(50.0, 20.0 + 1.5 * (-20.0 - t_wc))
            reasons.append(f"Extreme sub-zero wind chill ({t_wc:.1f}°C): -{p_cold:.1f}")
        elif t_wc < -10.0:
            p_cold = 15.0
            reasons.append(f"Severe wind chill ({t_wc:.1f}°C): -{p_cold:.1f}")
        elif t_wc < 0.0:
            p_cold = 5.0
            reasons.append(f"Mild freezing frost ({t_wc:.1f}°C): -{p_cold:.1f}")

        # Gale wind penalty
        p_wind = 0.0
        if v > 60.0:
            p_wind = 50.0
            reasons.append(f"Gale-force ridge winds ({v:.1f} km/h > 60 km/h): -{p_wind:.1f}")
        elif v > 35.0:
            p_wind = 25.0 * ((v - 35.0) / 25.0)
            reasons.append(f"Strong alpine winds ({v:.1f} km/h): -{p_wind:.1f}")

        # Precipitation penalty
        r = weather.precipitation_rate_mmh
        p_precip = 0.0
        if r > 10.0:
            p_precip = 40.0
            reasons.append(f"Torrential rain/snow ({r:.1f} mm/h): -{p_precip:.1f}")
        elif r > 3.0:
            p_precip = 20.0
            reasons.append(f"Moderate rain/snow ({r:.1f} mm/h): -{p_precip:.1f}")
        elif r > 0.5:
            p_precip = 8.0
            reasons.append(f"Light rain/snow ({r:.1f} mm/h): -{p_precip:.1f}")

        # Visibility penalty
        vis = weather.visibility_m
        p_vis = 0.0
        if vis < 500.0:
            p_vis = 35.0
            reasons.append(f"Whiteout / dense fog visibility ({vis:.0f}m < 500m): -{p_vis:.1f}")
        elif vis < 2000.0:
            p_vis = 15.0
            reasons.append(f"Restricted visibility ({vis:.0f}m < 2000m): -{p_vis:.1f}")

        score = max(0.0, min(100.0, s0 - p_cold - p_wind - p_precip - p_vis))
        return round(score, 1), reasons

    def _score_road(self, road: RoadStatusReport) -> Tuple[float, List[str]]:
        """
        Continuous scoring function for Road & Infrastructure Criterion C3 in [0.0, 100.0].
        Evaluates pass clearance status, active landslides, surface icing, and trail viability.
        """
        reasons: List[str] = []
        if road.pass_status == PassStatus.OPEN:
            s0 = 90.0
            reasons.append("Pass status is OPEN: base 90.0")
        elif road.pass_status == PassStatus.RESTRICTED:
            s0 = 55.0
            reasons.append("Pass status is RESTRICTED (chains/4x4 required): base 55.0")
        else:  # CLOSED
            s0 = 0.0
            reasons.append("Pass status is CLOSED: base 0.0")

        p_landslide = 0.0
        if road.active_landslide:
            p_landslide = 50.0
            reasons.append(f"Active landslide / debris flow blockage: -{p_landslide:.1f}")

        p_ice = 0.0
        if road.surface_ice:
            p_ice = 35.0
            reasons.append(f"Black ice / compacted sheet ice on surface: -{p_ice:.1f}")

        p_trail = 0.0
        if not road.trail_viable:
            p_trail = 40.0
            reasons.append(f"Trail washed out / impassable for foot travel: -{p_trail:.1f}")

        score = max(0.0, min(100.0, s0 - p_landslide - p_ice - p_trail))
        return round(score, 1), reasons

    # ── Acute Hazard Detection (Decision D-12) ──
    def _check_acute_hazards(
        self,
        terrain: TerrainObservation,
        weather: WeatherConditions,
        road: RoadStatusReport,
    ) -> Tuple[bool, List[str]]:
        """
        Evaluates the five non-overridable acute hazard trigger conditions.
        If triggered, final score is clamped <= 20.0 and verdict is forced to HAZARDOUS.
        """
        reasons: List[str] = []

        # 1. Pass closed
        if road.pass_status == PassStatus.CLOSED:
            reasons.append("Mountain pass is officially CLOSED by transport authorities.")

        # 2. Active blizzard
        if weather.blizzard_warning:
            reasons.append("Active BLIZZARD WARNING in effect.")
        elif weather.wind_speed_kmh > 80.0:
            reasons.append(f"Violent storm winds ({weather.wind_speed_kmh:.1f} km/h > 80 km/h) creating blizzard conditions.")
        elif weather.visibility_m < 100.0:
            reasons.append(f"Whiteout visibility ({weather.visibility_m:.0f}m < 100m) preventing navigation.")

        # 3. Avalanche warning
        if weather.avalanche_risk in [RiskLevel.HIGH, RiskLevel.EXTREME]:
            reasons.append(f"Avalanche danger rating is {weather.avalanche_risk.value}.")

        # 4. Steep slope snow/ice danger
        if terrain.slope_steepness_deg > 35.0 and terrain.snow_ice_fraction > 0.40:
            reasons.append(
                f"Lethal avalanche slope hazard: {terrain.slope_steepness_deg:.1f}° slope with "
                f"{terrain.snow_ice_fraction*100:.1f}% snow/ice coverage."
            )

        # 5. Active landslide
        if road.active_landslide:
            reasons.append("Active landslide or rockfall currently blocking route corridor.")

        is_acute = len(reasons) > 0
        return is_acute, reasons

    # ── Explainable Narrative Advisory Generator (Decision D-04) ──
    def _generate_advisory(
        self,
        final_score: float,
        verdict: VerdictEnum,
        clamp_reasons: List[str],
        anomalies: List[ClimateAnomalyAlert],
        profile: TravelerProfile,
    ) -> str:
        """Synthesizes human-readable travel guidance explaining the verdict."""
        if verdict == VerdictEnum.DATA_INSUFFICIENT:
            return (
                "DATA INSUFFICIENT: Observation confidence is compromised by heavy cloud cover (>50%) "
                "or high model classification entropy (>0.70). Travel safety cannot be reliably evaluated."
            )

        lines: List[str] = []
        if clamp_reasons:
            lines.append(f"CRITICAL SAFETY WARNING: Acute alpine hazards detected — {'; '.join(clamp_reasons)}")
            lines.append(f"Travel is strictly HAZARDOUS regardless of other favorable conditions.")
            return " ".join(lines)

        if verdict == VerdictEnum.SAFE:
            lines.append(f"Conditions are favorable (Score: {final_score:.1f}/100 - SAFE) for {profile.value}.")
        elif verdict == VerdictEnum.CAUTION:
            lines.append(f"Caution advised (Score: {final_score:.1f}/100 - CAUTION) for {profile.value}.")
        else:
            lines.append(f"Conditions are hazardous (Score: {final_score:.1f}/100 - HAZARDOUS) for {profile.value}.")

        if anomalies:
            severe_alerts = [a.taxonomy_key for a in anomalies if a.severity == "SEVERE"]
            if severe_alerts:
                lines.append(f"Climatological alert: {', '.join(severe_alerts)} detected vs 10-year norms.")

        return " ".join(lines)

    # ── Primary Public Interface ──
    def evaluate(
        self,
        terrain: TerrainObservation,
        weather: Optional[WeatherConditions] = None,
        road: Optional[RoadStatusReport] = None,
        region_id: str = "Manali",
        month: int = 6,
        profile: TravelerProfile = TravelerProfile.CASUAL_TOURIST,
        custom_matrix: Optional[np.ndarray] = None,
    ) -> SuitabilityResult:
        """
        Evaluates comprehensive multi-criteria travel suitability:
        1. Ingests or falls back to 10-year climate baselines and seasonal road reports.
        2. Evaluates continuous sub-scores across the 4 orthogonal criteria.
        3. Applies AHP priority weights for the requested profile.
        4. Applies Two-Tier uncertainty gating & proportional multiplicative attenuation.
        5. Enforces non-overridable acute hazard safety clamps.
        6. Computes sensitivity gradients, tipping-point margins, and narrative advisory.
        """
        provenance: Dict[str, str] = {}

        # Fallback handling
        if weather is None:
            weather_eff = self._fallback_weather(region_id, month)
            provenance["weather"] = "HISTORICAL_CLIMATE_FALLBACK"
        else:
            weather_eff = weather
            provenance["weather"] = "LIVE_TELEMETRY"

        if road is None:
            road_eff = self._fallback_road(region_id, month)
            provenance["road"] = "SEASONAL_NORM_FALLBACK"
        else:
            road_eff = road
            provenance["road"] = "AUTHORITY_REPORT"

        # 1. Compute Criterion Sub-Scores
        s_terrain, t_reasons = self._score_terrain(terrain)
        s_weather, w_reasons = self._score_weather(weather_eff)
        s_road, r_reasons = self._score_road(road_eff)

        # 2. Climatological Anomalies & Sub-Score
        anomalies = self.climate_engine.detect_anomalies(weather_eff, region_id, month)

        # Spatial 95th-Percentile Peak Risk Guard (Decision D-11)
        if terrain.p95_entropy > 0.75:
            anomalies.append(
                ClimateAnomalyAlert(
                    taxonomy_key="LOCALIZED_UNCERTAINTY_HOTSPOT",
                    variable_name="p95_entropy",
                    observed_value=round(terrain.p95_entropy, 3),
                    baseline_mean=0.25,
                    baseline_std=0.15,
                    z_score=round((terrain.p95_entropy - 0.25) / 0.15, 2),
                    severity="SEVERE",
                    narrative=(
                        f"Spatial 95th-percentile classification entropy U95 = {terrain.p95_entropy:.2f} exceeds 0.75. "
                        f"Localized corridor contains severe terrain ambiguity (hidden crevasse, cliff band, or deep shadow)."
                    ),
                )
            )

        s_climate, c_reasons = self.climate_engine.compute_subscore(region_id, month, anomalies)

        sub_scores: Dict[str, float] = {
            "terrain": s_terrain,
            "weather": s_weather,
            "road": s_road,
            "climate": s_climate,
        }
        sub_vec = np.array([s_terrain, s_weather, s_road, s_climate], dtype=float)

        # 3. AHP Multi-Profile Weighting
        ahp = self._get_ahp_engine(profile, custom_matrix=custom_matrix)
        weights = ahp.weights
        s_raw = float(np.dot(weights, sub_vec))
        criteria_weights = dict(zip(ahp.CRITERIA_NAMES, [round(float(w), 4) for w in weights]))

        # 4. Two-Tier Uncertainty & Cloud Gating (Decisions D-09, D-10)
        # Tier 2: Hard Safety Gate
        if terrain.cloud_fraction > 0.50 or terrain.mean_entropy > 0.70:
            gate_reasons = []
            if terrain.cloud_fraction > 0.50:
                gate_reasons.append(f"Cloud fraction {terrain.cloud_fraction*100:.1f}% exceeds 50% safety limit")
            if terrain.mean_entropy > 0.70:
                gate_reasons.append(f"Mean classification entropy {terrain.mean_entropy:.2f} exceeds 0.70 ceiling")

            return SuitabilityResult(
                final_score=0.0,
                verdict=VerdictEnum.DATA_INSUFFICIENT,
                traveler_profile=profile,
                criteria_weights=criteria_weights,
                sub_scores=sub_scores,
                diagnostics=SuitabilityDiagnostic(
                    raw_score=round(s_raw, 1),
                    uncertainty_deduction=0.0,
                    cloud_deduction=0.0,
                    acute_clamp_applied=False,
                    acute_clamp_reasons=[],
                    sensitivity_gradients={},
                    tipping_point_margins={},
                    sub_reasons={"gating": gate_reasons},
                ),
                anomaly_alerts=anomalies,
                data_provenance=provenance,
                narrative_advisory=self._generate_advisory(0.0, VerdictEnum.DATA_INSUFFICIENT, gate_reasons, anomalies, profile),
            )

        # Tier 1: Proportional Multiplicative Attenuation
        u_discount = 0.40 * terrain.mean_entropy
        c_discount = 0.50 * terrain.cloud_fraction
        s_att = s_raw * (1.0 - u_discount) * (1.0 - c_discount)

        # Orthogonal component deduction decomposition: Delta S_unc + Delta S_cloud == S_raw - S_att
        u_ded = s_raw * u_discount
        c_ded = s_raw * (1.0 - u_discount) * c_discount

        # 5. Non-Overridable Acute Hazard Safety Clamps (Decision D-12)
        clamp_applied, clamp_reasons = self._check_acute_hazards(terrain, weather_eff, road_eff)

        if clamp_applied:
            s_final = min(s_att, 20.0)
            verdict = VerdictEnum.HAZARDOUS
        else:
            s_final = s_att
            if s_final >= 70.0:
                verdict = VerdictEnum.SAFE
            elif s_final >= 40.0:
                verdict = VerdictEnum.CAUTION
            else:
                verdict = VerdictEnum.HAZARDOUS

        # 6. Diagnostics, Sensitivity Gradients & Tipping Margins
        gradients = ahp.calculate_sensitivity_gradients(sub_vec)
        tipping = ahp.calculate_tipping_margins(s_raw, sub_vec)

        advisory = self._generate_advisory(
            round(s_final, 1), verdict, clamp_reasons, anomalies, profile
        )

        return SuitabilityResult(
            final_score=round(s_final, 1),
            verdict=verdict,
            traveler_profile=profile,
            criteria_weights=criteria_weights,
            sub_scores=sub_scores,
            diagnostics=SuitabilityDiagnostic(
                raw_score=round(s_raw, 1),
                uncertainty_deduction=round(u_ded, 1),
                cloud_deduction=round(c_ded, 1),
                acute_clamp_applied=clamp_applied,
                acute_clamp_reasons=clamp_reasons,
                sensitivity_gradients=gradients,
                tipping_point_margins=tipping,
                sub_reasons={
                    "terrain": t_reasons,
                    "weather": w_reasons,
                    "road": r_reasons,
                    "climate": c_reasons,
                },
            ),
            anomaly_alerts=anomalies,
            data_provenance=provenance,
            narrative_advisory=advisory,
        )
