from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from alpine_explorer.models.suitability_schemas import (
    ClimateAnomalyAlert,
    WeatherConditions,
)
try:
    from alpine_explorer.config import HILL_STATIONS
except ImportError:
    try:
        from config import HILL_STATIONS
    except ImportError:
        HILL_STATIONS = {}


class HistoricalClimateEngine:
    """
    10-Year Regional Climate Baselines Manager, Z-Score Anomaly Detector,
    and Climatological Suitability Evaluator.
    """

    REGION_ALIASES: Dict[str, str] = {
        "manali": "Manali",
        "solang": "Solang_Valley",
        "solang_valley": "Solang_Valley",
        "solang valley": "Solang_Valley",
        "rohtang": "Rohtang_Pass",
        "rohtang_pass": "Rohtang_Pass",
        "rohtang pass": "Rohtang_Pass",
        "leh_manali": "Leh_Manali_Corridor",
        "leh-manali": "Leh_Manali_Corridor",
        "leh manali": "Leh_Manali_Corridor",
        "leh_manali_corridor": "Leh_Manali_Corridor",
        "leh-manali-corridor": "Leh_Manali_Corridor",
        "leh manali corridor": "Leh_Manali_Corridor",
    }

    REQUIRED_REGIONS: List[str] = [
        "Manali",
        "Solang_Valley",
        "Rohtang_Pass",
        "Leh_Manali_Corridor",
    ]

    def __init__(
        self,
        baselines_json_path: Optional[Union[Path, str, Any]] = None,
        logger: Any = None,
    ):
        # Support legacy caller convention: HistoricalEngine(logger)
        if baselines_json_path is not None and hasattr(baselines_json_path, "log"):
            logger = baselines_json_path
            baselines_json_path = None

        self.logger = logger

        if baselines_json_path is None:
            default_path = (
                Path(__file__).resolve().parent.parent
                / "data"
                / "climate"
                / "historical_climate_baselines.json"
            )
            self.baselines_path = default_path
        else:
            self.baselines_path = Path(baselines_json_path)

        self.baselines_db: Dict[str, Any] = self._load_baselines()

    def _load_baselines(self) -> Dict[str, Any]:
        """Loads and validates the 10-year monthly historical climate baselines JSON."""
        if not self.baselines_path.exists():
            raise FileNotFoundError(
                f"Historical climate baselines database not found at {self.baselines_path}"
            )

        with open(self.baselines_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Validate required regions and months
        for region in self.REQUIRED_REGIONS:
            if region not in data:
                raise ValueError(f"Required region '{region}' missing from baselines DB")
            monthly = data[region].get("monthly_profiles", {})
            for m in range(1, 13):
                if str(m) not in monthly and m not in monthly:
                    raise ValueError(f"Month {m} missing for region '{region}' in baselines DB")

        if self.logger and hasattr(self.logger, "log"):
            self.logger.log(
                "CLIMATE",
                "Baselines Loaded",
                f"Loaded 10-year baselines from {self.baselines_path.name}",
                "📚",
            )

        return data

    def normalize_region_id(self, region_id: str) -> str:
        """Normalizes freeform region identifiers to canonical baseline keys."""
        cleaned = region_id.strip().lower()
        if cleaned in self.REGION_ALIASES:
            return self.REGION_ALIASES[cleaned]
        for canonical in self.REQUIRED_REGIONS:
            if canonical.lower() == cleaned:
                return canonical
        # Fallback to direct key if present
        if region_id in self.baselines_db:
            return region_id
        raise KeyError(
            f"Unknown region '{region_id}'. Supported regions: {', '.join(self.REQUIRED_REGIONS)}"
        )

    def get_profile(self, region_id: str, month: int) -> Dict[str, Any]:
        """
        Retrieves the 10-year monthly climatological profile for a given region and month (1..12).
        """
        canonical_region = self.normalize_region_id(region_id)
        if not (1 <= month <= 12):
            raise ValueError(f"Month must be between 1 and 12, got {month}")

        monthly_profiles = self.baselines_db[canonical_region]["monthly_profiles"]
        key = str(month) if str(month) in monthly_profiles else month
        return monthly_profiles[key]

    def detect_anomalies(
        self, weather: WeatherConditions, region_id: str, month: int
    ) -> List[ClimateAnomalyAlert]:
        """
        Calculates standardized Z-scores and precipitation surge ratios against 10-year
        regional monthly baselines, emitting standardized ClimateAnomalyAlert descriptors.
        """
        profile = self.get_profile(region_id, month)
        alerts: List[ClimateAnomalyAlert] = []

        mu_t = profile["temp_mean_c"]
        sigma_t = profile["temp_std_c"]
        mu_v = profile["wind_mean_kmh"]
        sigma_v = profile["wind_std_kmh"]
        mu_p = profile["precip_mean_mm"]
        sigma_p = profile["precip_std_mm"]

        # Standardized Z-scores
        z_temp = (weather.temperature_c - mu_t) / (sigma_t if sigma_t > 0 else 1.0)
        z_wind = (weather.wind_speed_kmh - mu_v) / (sigma_v if sigma_v > 0 else 1.0)

        # Precipitation surge ratio: monthly projection from mm/h
        # 1 mm/h continuous rate = 24 * 30 = 720 mm/month
        projected_monthly_p = weather.precipitation_rate_mmh * 24.0 * 30.0
        surge_precip = projected_monthly_p / (mu_p + 1e-6)

        summer_autumn_months = {5, 6, 7, 8, 9, 10}

        # 1. Unseasonal Heavy Snow: month in 5..10 and (T < 2.0°C and precip_rate > 3.0 mm/h)
        if month in summer_autumn_months and weather.temperature_c < 2.0 and weather.precipitation_rate_mmh > 3.0:
            alerts.append(
                ClimateAnomalyAlert(
                    taxonomy_key="UNSEASONAL_HEAVY_SNOW",
                    variable_name="snowfall_rate",
                    observed_value=weather.precipitation_rate_mmh,
                    baseline_mean=mu_p,
                    baseline_std=sigma_p,
                    z_score=round(z_temp, 2),
                    surge_ratio=round(surge_precip, 2),
                    severity="SEVERE",
                    narrative=(
                        f"Unseasonal heavy snowfall/freezing precipitation ({weather.precipitation_rate_mmh:.1f} mm/h at "
                        f"{weather.temperature_c:.1f}°C) detected during summer/autumn window (month {month}). "
                        f"Extreme hazard of tourist strandings, hypothermia, and blocked high passes."
                    ),
                )
            )

        # 2. Extreme Heatwave: Z_temp >= +2.0
        if z_temp >= 2.0:
            severity = "SEVERE" if z_temp >= 3.0 else "MODERATE"
            alerts.append(
                ClimateAnomalyAlert(
                    taxonomy_key="EXTREME_HEATWAVE",
                    variable_name="temperature",
                    observed_value=weather.temperature_c,
                    baseline_mean=mu_t,
                    baseline_std=sigma_t,
                    z_score=round(z_temp, 2),
                    severity=severity,
                    narrative=(
                        f"Observed temperature of {weather.temperature_c:.1f}°C deviates by {z_temp:+.1f}σ above "
                        f"the 10-year monthly baseline (mean {mu_t:.1f}°C ± {sigma_t:.1f}°C). "
                        f"Accelerates glacial and snowpack melt, slush avalanches, and flash flooding."
                    ),
                )
            )

        # 3. Unseasonal Freeze: Z_temp <= -2.0 and month in 5..10
        elif z_temp <= -2.0 and month in summer_autumn_months:
            alerts.append(
                ClimateAnomalyAlert(
                    taxonomy_key="UNSEASONAL_FREEZE",
                    variable_name="temperature",
                    observed_value=weather.temperature_c,
                    baseline_mean=mu_t,
                    baseline_std=sigma_t,
                    z_score=round(z_temp, 2),
                    severity="SEVERE",
                    narrative=(
                        f"Sudden sub-zero or freeze event ({weather.temperature_c:.1f}°C, {z_temp:+.1f}σ) during the "
                        f"summer/autumn trekking season. Severe black ice risk on mountain passes and hypothermia danger."
                    ),
                )
            )

        # 4. Moderate Temperature Anomaly: 1.5 <= |Z_temp| < 2.0 (if not already triggered above)
        elif 1.5 <= abs(z_temp) < 2.0:
            alerts.append(
                ClimateAnomalyAlert(
                    taxonomy_key="MODERATE_TEMPERATURE_ANOMALY",
                    variable_name="temperature",
                    observed_value=weather.temperature_c,
                    baseline_mean=mu_t,
                    baseline_std=sigma_t,
                    z_score=round(z_temp, 2),
                    severity="MODERATE",
                    narrative=(
                        f"Temperature departure of {z_temp:+.1f}σ from 10-year monthly norm ({mu_t:.1f}°C). "
                        f"Observed {weather.temperature_c:.1f}°C."
                    ),
                )
            )

        # 5. High Wind Event: Z_wind >= +2.0 OR wind_speed > 70.0 km/h
        if z_wind >= 2.0 or weather.wind_speed_kmh > 70.0:
            alerts.append(
                ClimateAnomalyAlert(
                    taxonomy_key="HIGH_WIND_EVENT",
                    variable_name="wind_speed",
                    observed_value=weather.wind_speed_kmh,
                    baseline_mean=mu_v,
                    baseline_std=sigma_v,
                    z_score=round(z_wind, 2),
                    severity="SEVERE",
                    narrative=(
                        f"Gale-force ridge wind detected ({weather.wind_speed_kmh:.1f} km/h, {z_wind:+.1f}σ). "
                        f"Exceeds 10-year climatological thresholds; extreme wind chill and vehicle instability hazard."
                    ),
                )
            )
        # 6. Moderate Wind Anomaly: 1.5 <= Z_wind < 2.0 and wind <= 70.0
        elif 1.5 <= z_wind < 2.0:
            alerts.append(
                ClimateAnomalyAlert(
                    taxonomy_key="MODERATE_WIND_ANOMALY",
                    variable_name="wind_speed",
                    observed_value=weather.wind_speed_kmh,
                    baseline_mean=mu_v,
                    baseline_std=sigma_v,
                    z_score=round(z_wind, 2),
                    severity="MODERATE",
                    narrative=(
                        f"Elevated wind speeds ({weather.wind_speed_kmh:.1f} km/h, {z_wind:+.1f}σ) "
                        f"exceeding normal monthly variance."
                    ),
                )
            )

        # 7. Monsoon Deluge Surge: surge_precip > 2.0 and month in {7, 8}
        if month in {7, 8} and surge_precip > 2.0:
            alerts.append(
                ClimateAnomalyAlert(
                    taxonomy_key="MONSOON_DELUGE_SURGE",
                    variable_name="precipitation_rate",
                    observed_value=weather.precipitation_rate_mmh,
                    baseline_mean=mu_p,
                    baseline_std=sigma_p,
                    surge_ratio=round(surge_precip, 2),
                    severity="SEVERE",
                    narrative=(
                        f"Monsoon rainfall surge ({weather.precipitation_rate_mmh:.1f} mm/h, {surge_precip*100:.0f}% of monthly norm). "
                        f"High probability of debris torrents, slope washouts, and active landslides."
                    ),
                )
            )

        return alerts

    def compute_subscore(
        self, region_id: str, month: int, anomalies: List[ClimateAnomalyAlert]
    ) -> Tuple[float, List[str]]:
        """
        Derives the Historical Climate sub-score s_climate in [0.0, 100.0] from the seasonal norm
        base score minus graduated deductions for identified climatological anomalies.
        """
        profile = self.get_profile(region_id, month)
        base_score = float(profile["seasonal_norm_score"])
        reasons: List[str] = [
            f"Seasonal norm baseline for {profile['month_name']} in {self.normalize_region_id(region_id)}: {base_score:.1f}"
        ]

        total_deduction = 0.0
        for alert in anomalies:
            if alert.taxonomy_key == "UNSEASONAL_HEAVY_SNOW":
                ded = 35.0
                reasons.append(f"Unseasonal heavy snow surge: -{ded:.1f} ({alert.narrative})")
            elif alert.taxonomy_key == "MONSOON_DELUGE_SURGE":
                ded = 30.0
                reasons.append(f"Monsoon deluge surge: -{ded:.1f} ({alert.narrative})")
            elif alert.severity == "SEVERE":
                ded = 25.0
                reasons.append(f"Severe anomaly ({alert.taxonomy_key}): -{ded:.1f} ({alert.narrative})")
            else:  # MODERATE
                ded = 12.0
                reasons.append(f"Moderate anomaly ({alert.taxonomy_key}): -{ded:.1f} ({alert.narrative})")
            total_deduction += ded

        final_subscore = max(0.0, min(100.0, base_score - total_deduction))
        return round(final_subscore, 1), reasons

    # ── Backward-Compatible Legacy Methods for app.py ──
    def validate(
        self, city_name: str, month: int, predicted_probs: Dict[str, float]
    ) -> Dict[str, Any]:
        """Backward-compatible validation against legacy config.HILL_STATIONS baselines."""
        if self.logger and hasattr(self.logger, "log"):
            self.logger.log("VALIDATION", "Baselines", f"Loading historical baselines for {city_name}...", "📚")

        if city_name not in HILL_STATIONS or "baselines" not in HILL_STATIONS[city_name]:
            return {"variances": {}, "anomalies": [], "narrative": "No legacy baseline data."}

        baselines = HILL_STATIONS[city_name]["baselines"].get(month, {})
        variances = {}
        anomalies = []

        for cls_name, predicted in predicted_probs.items():
            base = baselines.get(cls_name, 0.0)
            diff = predicted - base
            variances[cls_name] = diff
            if abs(diff) > 0.10:
                anomalies.append(f"{cls_name.capitalize()} deviation: {diff*100:+.1f}%")

        if self.logger and hasattr(self.logger, "log"):
            self.logger.log("VALIDATION", "Variance Search", f"Found {len(anomalies)} anomalies.", "🔍")

        if anomalies:
            narrative = f"Unusual conditions detected vs baseline. {'; '.join(anomalies)}."
        else:
            narrative = "Conditions are within expected historical ranges. Typical patterns observed."

        return {
            "variances": variances,
            "anomalies": anomalies,
            "narrative": narrative,
        }

    def get_monthly_trend(self, city_name: str) -> Dict[Any, Any]:
        """Backward-compatible monthly trend lookup for app.py charts."""
        if city_name in HILL_STATIONS and "baselines" in HILL_STATIONS[city_name]:
            return HILL_STATIONS[city_name]["baselines"]
        return {}


# Backward-compatible class alias
HistoricalEngine = HistoricalClimateEngine
