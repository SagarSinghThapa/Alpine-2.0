"""
Unit Tests for 10-Year Historical Climate Engine & Z-Score Anomaly Detector.
Validates Task 1 requirements and TEST-AHP-10, TEST-AHP-11.
"""
import pytest
from alpine_explorer.core.historical_engine import HistoricalClimateEngine, HistoricalEngine
from alpine_explorer.models.suitability_schemas import WeatherConditions


def test_historical_baseline_loading():
    """
    Validates that:
    1. HistoricalClimateEngine loads regional baselines JSON properly.
    2. All 4 required regions are present: Manali, Solang_Valley, Rohtang_Pass, Leh_Manali_Corridor.
    3. Each region contains all 12 calendar months (1..12).
    4. Mathematical variance criteria hold: sigma_T > 0, sigma_P > 0, sigma_V > 0.
    5. Bounds criteria hold: temp_min <= temp_mean <= temp_max.
    6. Region name aliases and case-insensitivity normalize correctly.
    """
    engine = HistoricalClimateEngine()

    assert len(engine.baselines_db) >= 4
    for reg in engine.REQUIRED_REGIONS:
        assert reg in engine.baselines_db
        profiles = engine.baselines_db[reg]["monthly_profiles"]
        assert len(profiles) == 12
        for m in range(1, 13):
            prof = engine.get_profile(reg, m)
            assert prof["month_name"] is not None
            assert prof["temp_std_c"] > 0.0
            assert prof["precip_std_mm"] > 0.0
            assert prof["wind_std_kmh"] > 0.0
            assert prof["temp_min_c"] <= prof["temp_mean_c"] <= prof["temp_max_c"]
            assert 0.0 <= prof["snow_likelihood_pct"] <= 100.0
            assert 0.0 <= prof["extreme_event_frequency"] <= 1.0
            assert 0.0 <= prof["seasonal_norm_score"] <= 100.0

    # Test alias normalization
    assert engine.normalize_region_id("rohtang") == "Rohtang_Pass"
    assert engine.normalize_region_id("Rohtang Pass") == "Rohtang_Pass"
    assert engine.normalize_region_id("solang") == "Solang_Valley"
    assert engine.normalize_region_id("manali") == "Manali"
    assert engine.normalize_region_id("leh-manali") == "Leh_Manali_Corridor"
    assert engine.normalize_region_id("leh_manali_corridor") == "Leh_Manali_Corridor"

    with pytest.raises(KeyError):
        engine.normalize_region_id("invalid_antarctica_box")

    with pytest.raises(ValueError):
        engine.get_profile("Manali", 13)


def test_zscore_anomaly_detection():
    """
    Validates standardized Z-score computation and ClimateAnomalyAlert taxonomy:
    1. EXTREME_HEATWAVE: T = 32°C in Rohtang July or T = 5°C in Rohtang Jan.
    2. HIGH_WIND_EVENT: V = 85 km/h.
    3. UNSEASONAL_FREEZE: T = -3°C in Rohtang July.
    4. UNSEASONAL_HEAVY_SNOW: T = 0.5°C and precipitation rate = 5.0 mm/h in July.
    5. MONSOON_DELUGE_SURGE: precipitation rate = 1.0 mm/h (720 mm/month) in July.
    6. MODERATE_TEMPERATURE_ANOMALY: Z_temp between 1.5 and 2.0.
    7. MODERATE_WIND_ANOMALY: Z_wind between 1.5 and 2.0.
    """
    engine = HistoricalClimateEngine()

    # 1. Rohtang July Heatwave: T = 32°C (mean=11.2, std=2.1 -> Z = +9.9)
    w_heat = WeatherConditions(temperature_c=32.0, wind_speed_kmh=10.0)
    alerts = engine.detect_anomalies(w_heat, "Rohtang_Pass", 7)
    keys = {a.taxonomy_key for a in alerts}
    assert "EXTREME_HEATWAVE" in keys
    heat_alert = next(a for a in alerts if a.taxonomy_key == "EXTREME_HEATWAVE")
    assert heat_alert.severity == "SEVERE"
    assert heat_alert.z_score is not None and heat_alert.z_score > 3.0

    # 2. Rohtang Jan Heatwave: T = 5.0°C (mean=-12.4, std=3.8 -> Z = +4.58)
    w_jan_heat = WeatherConditions(temperature_c=5.0, wind_speed_kmh=15.0)
    alerts_jan = engine.detect_anomalies(w_jan_heat, "Rohtang_Pass", 1)
    keys_jan = {a.taxonomy_key for a in alerts_jan}
    assert "EXTREME_HEATWAVE" in keys_jan

    # 3. Rohtang High Wind Event: V = 85 km/h
    w_wind = WeatherConditions(temperature_c=10.0, wind_speed_kmh=85.0)
    alerts_wind = engine.detect_anomalies(w_wind, "Rohtang_Pass", 6)
    keys_wind = {a.taxonomy_key for a in alerts_wind}
    assert "HIGH_WIND_EVENT" in keys_wind
    wind_alert = next(a for a in alerts_wind if a.taxonomy_key == "HIGH_WIND_EVENT")
    assert wind_alert.severity == "SEVERE"

    # 4. Unseasonal July Freeze: T = -3.0°C in Rohtang July (mean=11.2, std=2.1 -> Z = -6.76)
    w_freeze = WeatherConditions(temperature_c=-3.0, wind_speed_kmh=15.0)
    alerts_freeze = engine.detect_anomalies(w_freeze, "Rohtang_Pass", 7)
    keys_freeze = {a.taxonomy_key for a in alerts_freeze}
    assert "UNSEASONAL_FREEZE" in keys_freeze

    # 5. Unseasonal Heavy Snow: T = 0.5°C, precip = 5.0 mm/h in July
    w_snow = WeatherConditions(temperature_c=0.5, wind_speed_kmh=15.0, precipitation_rate_mmh=5.0)
    alerts_snow = engine.detect_anomalies(w_snow, "Rohtang_Pass", 7)
    keys_snow = {a.taxonomy_key for a in alerts_snow}
    assert "UNSEASONAL_HEAVY_SNOW" in keys_snow

    # 6. Monsoon Deluge Surge: precip = 1.0 mm/h in July (720 mm vs mean=210 mm -> surge = 3.43 > 2.0)
    w_deluge = WeatherConditions(temperature_c=12.0, wind_speed_kmh=10.0, precipitation_rate_mmh=1.0)
    alerts_deluge = engine.detect_anomalies(w_deluge, "Rohtang_Pass", 7)
    keys_deluge = {a.taxonomy_key for a in alerts_deluge}
    assert "MONSOON_DELUGE_SURGE" in keys_deluge

    # 7. Moderate Temperature Anomaly: Z_temp = +1.7 in Manali May (mean=19.2, std=2.4 -> T = 19.2 + 1.7*2.4 = 23.28)
    w_mod_t = WeatherConditions(temperature_c=23.3, wind_speed_kmh=10.0)
    alerts_mod_t = engine.detect_anomalies(w_mod_t, "Manali", 5)
    keys_mod_t = {a.taxonomy_key for a in alerts_mod_t}
    assert "MODERATE_TEMPERATURE_ANOMALY" in keys_mod_t

    # 8. Moderate Wind Anomaly: Z_wind = +1.8 in Manali May (mean=10.0, std=3.0 -> V = 15.4 km/h)
    w_mod_v = WeatherConditions(temperature_c=19.2, wind_speed_kmh=15.5)
    alerts_mod_v = engine.detect_anomalies(w_mod_v, "Manali", 5)
    keys_mod_v = {a.taxonomy_key for a in alerts_mod_v}
    assert "MODERATE_WIND_ANOMALY" in keys_mod_v


def test_climate_subscore_derivation():
    """
    Validates climate subscore derivation and graduated anomaly deductions:
    1. Pristine conditions (mean weather, zero anomalies) return exact seasonal norm score.
    2. Moderate anomaly triggers -12.0 deduction.
    3. Severe anomaly triggers -25.0 deduction.
    4. Unseasonal snow surge triggers -35.0 deduction.
    5. Monsoon deluge surge triggers -30.0 deduction.
    6. Score clamping: score cannot drop below 0.0 or exceed 100.0.
    """
    engine = HistoricalClimateEngine()
    profile = engine.get_profile("Rohtang_Pass", 7)  # July: seasonal_norm_score = 55.0

    # 1. Pristine baseline (no anomalies)
    subscore_clean, reasons_clean = engine.compute_subscore("Rohtang_Pass", 7, [])
    assert subscore_clean == profile["seasonal_norm_score"]
    assert any("Seasonal norm baseline" in r for r in reasons_clean)

    # 2. Moderate temperature anomaly (-12.0)
    w_mod = WeatherConditions(temperature_c=15.0, wind_speed_kmh=14.0)  # Z = (15-11.2)/2.1 = 1.81
    anomalies_mod = engine.detect_anomalies(w_mod, "Rohtang_Pass", 7)
    sub_mod, _ = engine.compute_subscore("Rohtang_Pass", 7, anomalies_mod)
    assert sub_mod == round(profile["seasonal_norm_score"] - 12.0, 1)

    # 3. Severe temperature heatwave (-25.0)
    w_sev = WeatherConditions(temperature_c=30.0, wind_speed_kmh=14.0)  # Z = (30-11.2)/2.1 = 8.95
    anomalies_sev = engine.detect_anomalies(w_sev, "Rohtang_Pass", 7)
    sub_sev, _ = engine.compute_subscore("Rohtang_Pass", 7, anomalies_sev)
    assert sub_sev == round(profile["seasonal_norm_score"] - 25.0, 1)

    # 4. Unseasonal snow surge (-35.0)
    w_snow = WeatherConditions(temperature_c=0.0, wind_speed_kmh=14.0, precipitation_rate_mmh=4.0)
    anomalies_snow = engine.detect_anomalies(w_snow, "Rohtang_Pass", 7)
    sub_snow, reasons_snow = engine.compute_subscore("Rohtang_Pass", 7, anomalies_snow)
    assert any("Unseasonal heavy snow surge: -35.0" in r for r in reasons_snow)

    # 5. Monsoon deluge surge (-30.0)
    w_rain = WeatherConditions(temperature_c=12.0, wind_speed_kmh=14.0, precipitation_rate_mmh=1.0)
    anomalies_rain = engine.detect_anomalies(w_rain, "Rohtang_Pass", 7)
    sub_rain, reasons_rain = engine.compute_subscore("Rohtang_Pass", 7, anomalies_rain)
    assert any("Monsoon deluge surge: -30.0" in r for r in reasons_rain)

    # 6. Clamping bounds check: January baseline 25.0 with multiple severe anomalies
    w_multi = WeatherConditions(temperature_c=10.0, wind_speed_kmh=90.0)  # Extreme heatwave + high wind
    anomalies_multi = engine.detect_anomalies(w_multi, "Rohtang_Pass", 1)
    sub_clamped, _ = engine.compute_subscore("Rohtang_Pass", 1, anomalies_multi)
    assert sub_clamped >= 0.0
    assert sub_clamped <= 100.0


def test_legacy_class_alias_compatibility():
    """
    Validates backward-compatibility with legacy callers using HistoricalEngine(logger).
    """
    class MockLogger:
        def __init__(self):
            self.logs = []
        def log(self, category, event, details, emoji=""):
            self.logs.append((category, event, details))

    mock = MockLogger()
    legacy_engine = HistoricalEngine(mock)
    assert isinstance(legacy_engine, HistoricalClimateEngine)
    res = legacy_engine.validate("Manali", 6, {"forest": 0.45, "snow_ice": 0.05})
    assert "variances" in res
    assert "narrative" in res
    trend = legacy_engine.get_monthly_trend("Manali")
    assert isinstance(trend, dict)
