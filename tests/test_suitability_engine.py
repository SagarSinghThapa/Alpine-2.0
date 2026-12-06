"""
Automated End-to-End Test Suite for Environmental Suitability Engine (Phase 10 Wave 2).
Validates TEST-AHP-06 through TEST-AHP-13 and canonical alpine travel scenarios.
"""
import time
import pytest

from alpine_explorer.core.suitability_engine import EnvironmentalSuitabilityEngine
from alpine_explorer.models.suitability_schemas import (
    PassStatus,
    RiskLevel,
    RoadStatusReport,
    TerrainObservation,
    TravelerProfile,
    VerdictEnum,
    WeatherConditions,
)


@pytest.fixture
def engine():
    return EnvironmentalSuitabilityEngine()


def test_uncertainty_cloud_attenuation(engine):
    """
    TEST-AHP-07: Validates bounded multiplicative attenuation:
    S_att = S_raw * (1 - 0.40 * U) * (1 - 0.50 * C)
    1. Checks smooth monotonic decay: dS/dU < 0 and dS/dC < 0.
    2. Validates exact point deduction identity: Delta S_unc + Delta S_cloud == S_raw - S_att.
    """
    benign_terrain_clean = TerrainObservation(forest_fraction=0.5, mean_entropy=0.0, cloud_fraction=0.0)
    weather = WeatherConditions(temperature_c=20.0, wind_speed_kmh=10.0)
    road = RoadStatusReport(pass_status=PassStatus.OPEN)

    res_clean = engine.evaluate(benign_terrain_clean, weather, road, region_id="Manali", month=6)
    s_raw = res_clean.diagnostics.raw_score

    # Increasing entropy U
    res_u1 = engine.evaluate(
        TerrainObservation(forest_fraction=0.5, mean_entropy=0.20, cloud_fraction=0.0),
        weather, road, region_id="Manali", month=6
    )
    res_u2 = engine.evaluate(
        TerrainObservation(forest_fraction=0.5, mean_entropy=0.40, cloud_fraction=0.0),
        weather, road, region_id="Manali", month=6
    )
    assert res_clean.final_score > res_u1.final_score > res_u2.final_score

    # Increasing cloud fraction C
    res_c1 = engine.evaluate(
        TerrainObservation(forest_fraction=0.5, mean_entropy=0.0, cloud_fraction=0.20),
        weather, road, region_id="Manali", month=6
    )
    res_c2 = engine.evaluate(
        TerrainObservation(forest_fraction=0.5, mean_entropy=0.0, cloud_fraction=0.40),
        weather, road, region_id="Manali", month=6
    )
    assert res_clean.final_score > res_c1.final_score > res_c2.final_score

    # Check exact deduction identity with combined U=0.40, C=0.30
    res_combined = engine.evaluate(
        TerrainObservation(forest_fraction=0.5, mean_entropy=0.40, cloud_fraction=0.30),
        weather, road, region_id="Manali", month=6
    )
    diag = res_combined.diagnostics
    expected_s_att = s_raw * (1.0 - 0.40 * 0.40) * (1.0 - 0.50 * 0.30)
    expected_u_ded = s_raw * 0.40 * 0.40
    expected_c_ded = s_raw * (1.0 - 0.40 * 0.40) * 0.50 * 0.30

    assert pytest.approx(res_combined.final_score, abs=0.2) == expected_s_att
    assert pytest.approx(diag.uncertainty_deduction + diag.cloud_deduction, abs=0.2) == (s_raw - res_combined.final_score)


def test_two_tier_threshold_gate(engine):
    """
    TEST-AHP-06: Verifies Two-Tier threshold policy:
    1. Cloud fraction C > 0.50 triggers immediate halt with S_final = 0.0 and DATA_INSUFFICIENT.
    2. Mean classification entropy U > 0.70 triggers immediate halt with S_final = 0.0 and DATA_INSUFFICIENT.
    """
    weather = WeatherConditions(temperature_c=20.0, wind_speed_kmh=10.0)
    road = RoadStatusReport(pass_status=PassStatus.OPEN)

    # Overcast C = 0.55 > 0.50
    t_cloud = TerrainObservation(forest_fraction=0.5, mean_entropy=0.10, cloud_fraction=0.55)
    res_cloud = engine.evaluate(t_cloud, weather, road, region_id="Manali", month=6)
    assert res_cloud.final_score == 0.0
    assert res_cloud.verdict == VerdictEnum.DATA_INSUFFICIENT
    assert "gating" in res_cloud.diagnostics.sub_reasons

    # High entropy U = 0.75 > 0.70
    t_entropy = TerrainObservation(forest_fraction=0.5, mean_entropy=0.75, cloud_fraction=0.10)
    res_entropy = engine.evaluate(t_entropy, weather, road, region_id="Manali", month=6)
    assert res_entropy.final_score == 0.0
    assert res_entropy.verdict == VerdictEnum.DATA_INSUFFICIENT
    assert "gating" in res_entropy.diagnostics.sub_reasons


def test_peak_entropy_risk_guard(engine):
    """
    TEST-AHP-08: Verifies Spatial 95th-Percentile Peak Risk Guard:
    When mean entropy is low (U_mean = 0.20) but peak entropy U95 = 0.82 > 0.75,
    engine emits LOCALIZED_UNCERTAINTY_HOTSPOT diagnostic alert and safety warning.
    """
    terrain = TerrainObservation(
        forest_fraction=0.4,
        mean_entropy=0.20,
        p95_entropy=0.82,
        cloud_fraction=0.05,
    )
    weather = WeatherConditions(temperature_c=18.0, wind_speed_kmh=12.0)
    road = RoadStatusReport(pass_status=PassStatus.OPEN)

    res = engine.evaluate(terrain, weather, road, region_id="Manali", month=6)
    anomaly_keys = [a.taxonomy_key for a in res.anomaly_alerts]
    assert "LOCALIZED_UNCERTAINTY_HOTSPOT" in anomaly_keys

    hotspot_alert = next(a for a in res.anomaly_alerts if a.taxonomy_key == "LOCALIZED_UNCERTAINTY_HOTSPOT")
    assert hotspot_alert.severity == "SEVERE"
    assert hotspot_alert.observed_value == 0.82


def test_acute_hazard_safety_clamp(engine):
    """
    TEST-AHP-09: Verifies Non-Overridable Acute Hazard Safety Clamps:
    Under pristine baseline conditions (S_raw > 85), asserts each acute hazard independently
    hard-clamps S_final <= 20.0 and forces verdict = HAZARDOUS.
    """
    pristine_terrain = TerrainObservation(forest_fraction=0.6, mean_entropy=0.05, cloud_fraction=0.02)
    pristine_weather = WeatherConditions(temperature_c=22.0, wind_speed_kmh=10.0)
    pristine_road = RoadStatusReport(pass_status=PassStatus.OPEN)

    # 1. Closed Mountain Pass
    road_closed = RoadStatusReport(pass_status=PassStatus.CLOSED)
    res_pass = engine.evaluate(pristine_terrain, pristine_weather, road_closed, region_id="Manali", month=6)
    assert res_pass.final_score <= 20.0
    assert res_pass.verdict == VerdictEnum.HAZARDOUS
    assert res_pass.diagnostics.acute_clamp_applied is True
    assert any("CLOSED" in r for r in res_pass.diagnostics.acute_clamp_reasons)

    # 2. Blizzard Warning / Severe Gale (wind > 80 km/h)
    weather_blizzard = WeatherConditions(temperature_c=2.0, wind_speed_kmh=85.0)
    res_blizzard = engine.evaluate(pristine_terrain, weather_blizzard, pristine_road, region_id="Manali", month=6)
    assert res_blizzard.final_score <= 20.0
    assert res_blizzard.verdict == VerdictEnum.HAZARDOUS
    assert res_blizzard.diagnostics.acute_clamp_applied is True

    # 3. High / Extreme Avalanche Risk
    weather_avalanche = WeatherConditions(temperature_c=10.0, wind_speed_kmh=15.0, avalanche_risk=RiskLevel.HIGH)
    res_avalanche = engine.evaluate(pristine_terrain, weather_avalanche, pristine_road, region_id="Manali", month=6)
    assert res_avalanche.final_score <= 20.0
    assert res_avalanche.verdict == VerdictEnum.HAZARDOUS
    assert res_avalanche.diagnostics.acute_clamp_applied is True

    # 4. Steep Slope Snow Hazard (slope > 35° and snow > 40%)
    terrain_steep_snow = TerrainObservation(
        slope_steepness_deg=40.0,
        snow_ice_fraction=0.50,
        mean_entropy=0.10,
        cloud_fraction=0.05,
    )
    res_steep = engine.evaluate(terrain_steep_snow, pristine_weather, pristine_road, region_id="Manali", month=6)
    assert res_steep.final_score <= 20.0
    assert res_steep.verdict == VerdictEnum.HAZARDOUS
    assert res_steep.diagnostics.acute_clamp_applied is True

    # 5. Active Landslide Blockage
    road_landslide = RoadStatusReport(pass_status=PassStatus.OPEN, active_landslide=True)
    res_landslide = engine.evaluate(pristine_terrain, pristine_weather, road_landslide, region_id="Manali", month=6)
    assert res_landslide.final_score <= 20.0
    assert res_landslide.verdict == VerdictEnum.HAZARDOUS
    assert res_landslide.diagnostics.acute_clamp_applied is True


def test_hierarchical_fallback_cascade(engine):
    """
    TEST-AHP-12: Verifies Hierarchical Fallback Cascade with Data Provenance:
    When weather and road reports are None, ingests 10-year monthly baselines
    and tags data_provenance accordingly.
    """
    terrain = TerrainObservation(forest_fraction=0.5, mean_entropy=0.10, cloud_fraction=0.05)

    res = engine.evaluate(terrain, weather=None, road=None, region_id="Rohtang_Pass", month=7)
    assert res.data_provenance["weather"] == "HISTORICAL_CLIMATE_FALLBACK"
    assert res.data_provenance["road"] == "SEASONAL_NORM_FALLBACK"
    assert res.final_score > 0.0

    # Rohtang in January is closed by seasonal norm
    res_jan = engine.evaluate(terrain, weather=None, road=None, region_id="Rohtang_Pass", month=1)
    assert res_jan.final_score <= 20.0
    assert res_jan.verdict == VerdictEnum.HAZARDOUS
    assert res_jan.diagnostics.acute_clamp_applied is True


def test_end_to_end_scenarios(engine):
    """
    Validates the 5 Canonical Alpine Scenarios from 10-RESEARCH.md Section 7.2.
    """
    # ── Scenario 1: Pristine Summer Tourist Day (Solang Valley, June) ──
    t_s1 = TerrainObservation(forest_fraction=0.50, mean_entropy=0.08, cloud_fraction=0.02)
    w_s1 = WeatherConditions(temperature_c=22.0, wind_speed_kmh=10.0)
    r_s1 = RoadStatusReport(pass_status=PassStatus.OPEN)
    res_s1 = engine.evaluate(t_s1, w_s1, r_s1, region_id="Solang_Valley", month=6, profile=TravelerProfile.CASUAL_TOURIST)

    assert res_s1.verdict == VerdictEnum.SAFE
    assert res_s1.final_score >= 82.0

    # ── Scenario 2: Mid-Winter Rohtang Blizzard (Rohtang Pass, January) ──
    t_s2 = TerrainObservation(snow_ice_fraction=0.70, mean_entropy=0.15, cloud_fraction=0.10)
    w_s2 = WeatherConditions(temperature_c=-18.0, wind_speed_kmh=75.0, blizzard_warning=True)
    r_s2 = RoadStatusReport(pass_status=PassStatus.CLOSED)
    res_s2 = engine.evaluate(t_s2, w_s2, r_s2, region_id="Rohtang_Pass", month=1, profile=TravelerProfile.CASUAL_TOURIST)

    assert res_s2.verdict == VerdictEnum.HAZARDOUS
    assert res_s2.final_score <= 20.0
    assert res_s2.diagnostics.acute_clamp_applied is True

    # ── Scenario 3: Unseasonal July Freeze & Snow (Rohtang Pass, July) ──
    t_s3 = TerrainObservation(snow_ice_fraction=0.25, mean_entropy=0.12, cloud_fraction=0.15)
    w_s3 = WeatherConditions(temperature_c=-2.0, wind_speed_kmh=25.0, precipitation_rate_mmh=4.0)
    r_s3 = RoadStatusReport(pass_status=PassStatus.RESTRICTED)
    res_s3 = engine.evaluate(t_s3, w_s3, r_s3, region_id="Rohtang_Pass", month=7, profile=TravelerProfile.HIGH_ALTITUDE_TREKKER)

    alert_keys = {a.taxonomy_key for a in res_s3.anomaly_alerts}
    assert "UNSEASONAL_FREEZE" in alert_keys
    assert "UNSEASONAL_HEAVY_SNOW" in alert_keys
    assert res_s3.verdict in [VerdictEnum.CAUTION, VerdictEnum.HAZARDOUS]

    # ── Scenario 4: Dense Cloud Obscuration (Manali, August) ──
    t_s4 = TerrainObservation(forest_fraction=0.40, mean_entropy=0.30, cloud_fraction=0.65)
    w_s4 = WeatherConditions(temperature_c=20.0, wind_speed_kmh=10.0, precipitation_rate_mmh=15.0)
    r_s4 = RoadStatusReport(pass_status=PassStatus.OPEN)
    res_s4 = engine.evaluate(t_s4, w_s4, r_s4, region_id="Manali", month=8)

    assert res_s4.verdict == VerdictEnum.DATA_INSUFFICIENT
    assert res_s4.final_score == 0.0

    # ── Scenario 5: Compensatory Masking Attack (Lethal Danger with Benign Weather) ──
    # Benign weather and lovely historical baseline, but mountain pass is CLOSED and active landslide
    t_s5 = TerrainObservation(forest_fraction=0.60, mean_entropy=0.05, cloud_fraction=0.02)
    w_s5 = WeatherConditions(temperature_c=22.0, wind_speed_kmh=10.0)
    r_s5 = RoadStatusReport(pass_status=PassStatus.CLOSED, active_landslide=True)
    res_s5 = engine.evaluate(t_s5, w_s5, r_s5, region_id="Manali", month=6, profile=TravelerProfile.CASUAL_TOURIST)

    assert res_s5.verdict == VerdictEnum.HAZARDOUS
    assert res_s5.final_score <= 20.0
    assert res_s5.diagnostics.acute_clamp_applied is True


def test_multi_profile_weight_divergence(engine):
    """
    Verifies that multi-profile AHP archetypes diverge predictably based on matrix priorities:
    1. HIGH_ALTITUDE_TREKKER penalizes technical snow/ice terrain more heavily than CASUAL_TOURIST.
    2. CASUAL_TOURIST penalizes RESTRICTED road pass status more heavily than HIGH_ALTITUDE_TREKKER.
    """
    # 1. Snow Terrain Divergence: Terrain has 30% snow, road is open, weather is mild
    t_snow = TerrainObservation(snow_ice_fraction=0.30, mean_entropy=0.05, cloud_fraction=0.02)
    w_mild = WeatherConditions(temperature_c=15.0, wind_speed_kmh=10.0)
    r_open = RoadStatusReport(pass_status=PassStatus.OPEN)

    res_tourist_snow = engine.evaluate(t_snow, w_mild, r_open, profile=TravelerProfile.CASUAL_TOURIST)
    res_trekker_snow = engine.evaluate(t_snow, w_mild, r_open, profile=TravelerProfile.HIGH_ALTITUDE_TREKKER)

    # Trekker places ~40% weight on terrain vs tourist ~13%.
    # Because terrain subscore is degraded by 30% snow (s_terrain < s_road),
    # trekker raw/final score should be lower than tourist score!
    assert res_tourist_snow.final_score > res_trekker_snow.final_score

    # 2. Road Restriction Divergence: Pristine terrain, mild weather, but road is RESTRICTED
    t_clean = TerrainObservation(forest_fraction=0.6, mean_entropy=0.05, cloud_fraction=0.02)
    r_restricted = RoadStatusReport(pass_status=PassStatus.RESTRICTED)

    res_tourist_road = engine.evaluate(t_clean, w_mild, r_restricted, profile=TravelerProfile.CASUAL_TOURIST)
    res_trekker_road = engine.evaluate(t_clean, w_mild, r_restricted, profile=TravelerProfile.HIGH_ALTITUDE_TREKKER)

    # Tourist places ~50% weight on road vs trekker ~10%.
    # Because road is restricted (score 55 vs terrain 90), tourist is penalized much more!
    assert res_trekker_road.final_score > res_tourist_road.final_score


def test_execution_latency_benchmark(engine):
    """
    TEST-AHP-13: Benchmarks suitability evaluation throughput over 1,000 queries.
    Asserts average evaluation latency < 5.0 ms per query (> 200 queries/sec).
    """
    terrain = TerrainObservation(forest_fraction=0.5, mean_entropy=0.10, cloud_fraction=0.05)
    weather = WeatherConditions(temperature_c=18.0, wind_speed_kmh=12.0)
    road = RoadStatusReport(pass_status=PassStatus.OPEN)

    num_evals = 1000
    start_time = time.perf_counter()
    for _ in range(num_evals):
        engine.evaluate(terrain, weather, road, region_id="Manali", month=6)
    elapsed_time = time.perf_counter() - start_time

    latency_ms = (elapsed_time / num_evals) * 1000.0
    throughput_qps = num_evals / elapsed_time

    assert latency_ms < 5.0, f"Average latency {latency_ms:.2f} ms exceeds 5.0 ms threshold"
    assert throughput_qps > 200.0, f"Throughput {throughput_qps:.1f} qps below 200 qps threshold"
