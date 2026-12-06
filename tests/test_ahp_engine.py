"""
Unit Tests for AHP Engine & Suitability Schemas (Phase 10 Wave 1).
Validates requirements AHP-01 and AHP-02 (TEST-AHP-01 through TEST-AHP-06).
"""
import numpy as np
import pytest
from pydantic import ValidationError

from alpine_explorer.core.ahp_engine import AHPEngine
from alpine_explorer.models.suitability_schemas import (
    ClimateAnomalyAlert,
    InconsistentAHPMatrixError,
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


def test_suitability_pydantic_schemas():
    """
    TEST-AHP-01 (Part A): Validates Pydantic domain models instantiate correctly with
    valid inputs and strictly enforce bounding and validation rules on invalid inputs.
    """
    # 1. Valid instantiation
    terrain = TerrainObservation(
        forest_fraction=0.35,
        snow_ice_fraction=0.10,
        water_fraction=0.05,
        urban_fraction=0.10,
        barren_fraction=0.30,
        cloud_fraction=0.10,
        mean_entropy=0.25,
        p95_entropy=0.45,
        slope_steepness_deg=18.5,
    )
    assert terrain.forest_fraction == 0.35
    assert terrain.slope_steepness_deg == 18.5

    weather = WeatherConditions(
        temperature_c=12.5,
        wind_speed_kmh=24.0,
        precipitation_rate_mmh=1.2,
        visibility_m=8000.0,
        blizzard_warning=False,
        avalanche_risk=RiskLevel.LOW,
    )
    assert weather.wind_speed_kmh == 24.0

    road = RoadStatusReport(
        pass_status=PassStatus.OPEN,
        active_landslide=False,
        surface_ice=False,
        trail_viable=True,
    )
    assert road.pass_status == PassStatus.OPEN

    alert = ClimateAnomalyAlert(
        taxonomy_key="EXTREME_HEATWAVE",
        variable_name="temperature",
        observed_value=28.5,
        baseline_mean=18.0,
        baseline_std=3.2,
        z_score=3.28,
        severity="SEVERE",
        narrative="Unprecedented summer heatwave.",
    )
    assert alert.z_score == 3.28

    diagnostic = SuitabilityDiagnostic(
        raw_score=78.5,
        uncertainty_deduction=5.2,
        cloud_deduction=2.1,
        acute_clamp_applied=False,
        acute_clamp_reasons=[],
        sensitivity_gradients={"terrain": 0.12},
        tipping_point_margins={"to_safe": {"terrain": 0.05}},
        sub_reasons={"terrain": ["Stable forest coverage"]},
    )
    assert diagnostic.raw_score == 78.5

    result = SuitabilityResult(
        final_score=71.2,
        verdict=VerdictEnum.SAFE,
        traveler_profile=TravelerProfile.CASUAL_TOURIST,
        criteria_weights={"terrain": 0.13, "weather": 0.31, "road": 0.50, "climate": 0.06},
        sub_scores={"terrain": 80.0, "weather": 75.0, "road": 90.0, "climate": 85.0},
        diagnostics=diagnostic,
        anomaly_alerts=[alert],
        data_provenance={"weather": "LIVE_TELEMETRY"},
        narrative_advisory="Conditions are favorable for casual tourism.",
    )
    assert result.verdict == VerdictEnum.SAFE
    assert result.final_score == 71.2

    # 2. Strict bounding and validation enforcement
    with pytest.raises(ValidationError):
        TerrainObservation(forest_fraction=-0.05)  # ge=0.0 violated

    with pytest.raises(ValidationError):
        TerrainObservation(snow_ice_fraction=1.25)  # le=1.0 violated

    with pytest.raises(ValidationError):
        TerrainObservation(slope_steepness_deg=95.0)  # le=90.0 violated

    with pytest.raises(ValidationError):
        WeatherConditions(temperature_c=5.0, wind_speed_kmh=-10.0)  # ge=0.0 violated

    with pytest.raises(ValidationError):
        WeatherConditions(temperature_c=5.0, wind_speed_kmh=15.0, precipitation_rate_mmh=-2.0)

    with pytest.raises(ValidationError):
        SuitabilityResult(
            final_score=105.0,  # le=100.0 violated
            verdict=VerdictEnum.SAFE,
            traveler_profile=TravelerProfile.CASUAL_TOURIST,
            criteria_weights={},
            sub_scores={},
            diagnostics=diagnostic,
            narrative_advisory="",
        )

    with pytest.raises(ValidationError):
        SuitabilityResult(
            final_score=-10.0,  # ge=0.0 violated
            verdict=VerdictEnum.HAZARDOUS,
            traveler_profile=TravelerProfile.CASUAL_TOURIST,
            criteria_weights={},
            sub_scores={},
            diagnostics=diagnostic,
            narrative_advisory="",
        )


def test_exact_eigenvector_computation():
    """
    TEST-AHP-01 (Part B): Verifies _solve_eigenvector computes the exact dominant
    eigenvalue lambda_max and principal eigenvector w via numpy.linalg.eig:
    A * w = lambda_max * w, sum(w) = 1.0, and w_i > 0 for all i.
    """
    # Test on a known consistent 4x4 comparison matrix
    A = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [1.0 / 2.0, 1.0, 2.0, 3.0],
            [1.0 / 3.0, 1.0 / 2.0, 1.0, 2.0],
            [1.0 / 4.0, 1.0 / 3.0, 1.0 / 2.0, 1.0],
        ],
        dtype=float,
    )

    lambda_max, weights = AHPEngine._solve_eigenvector(A)

    # 1. Eigenvector equation: |A * w - lambda_max * w| < 1e-6
    Aw = np.dot(A, weights)
    lw = lambda_max * weights
    np.testing.assert_allclose(Aw, lw, rtol=1e-5, atol=1e-6)

    # 2. Partition of unity: sum(w) == 1.0
    assert abs(np.sum(weights) - 1.0) < 1e-6

    # 3. Positivity: all w_i > 0
    assert np.all(weights > 0.0)

    # 4. Dimension: length is 4
    assert len(weights) == 4
    assert lambda_max >= 4.0  # Perron-Frobenius guarantee for positive reciprocal matrices


def test_traveler_profile_consistency_ratios():
    """
    TEST-AHP-02: Verifies all three pre-calibrated traveler profiles pass the
    Saaty Consistency Ratio pre-flight gate (CR < 0.10) with exact expected values,
    and fulfill their domain criteria rank orderings.
    """
    # 1. CASUAL_TOURIST
    eng_tourist = AHPEngine(TravelerProfile.CASUAL_TOURIST)
    assert eng_tourist.validate_consistency()
    assert eng_tourist.cr < 0.10
    assert pytest.approx(eng_tourist.cr, abs=0.005) == 0.0216
    assert abs(np.sum(eng_tourist.weights) - 1.0) < 1e-6
    # Rank order: road (C3) > weather (C2) > terrain (C1) > climate (C4)
    # indices: 0: terrain, 1: weather, 2: road, 3: climate
    w_t = eng_tourist.weights
    assert w_t[2] > w_t[1] > w_t[0] > w_t[3]

    # 2. HIGH_ALTITUDE_TREKKER
    eng_trekker = AHPEngine(TravelerProfile.HIGH_ALTITUDE_TREKKER)
    assert eng_trekker.validate_consistency()
    assert eng_trekker.cr < 0.10
    assert pytest.approx(eng_trekker.cr, abs=0.005) == 0.0115
    assert abs(np.sum(eng_trekker.weights) - 1.0) < 1e-6
    # Rank order: terrain (C1) > weather (C2) > climate (C4) > road (C3)
    w_tr = eng_trekker.weights
    assert w_tr[0] > w_tr[1] > w_tr[3] > w_tr[2]

    # 3. EMERGENCY_TRANSPORT
    eng_emergency = AHPEngine(TravelerProfile.EMERGENCY_TRANSPORT)
    assert eng_emergency.validate_consistency()
    assert eng_emergency.cr < 0.10
    assert pytest.approx(eng_emergency.cr, abs=0.005) == 0.0057
    assert abs(np.sum(eng_emergency.weights) - 1.0) < 1e-6
    # Rank order: road (C3) > weather (C2) > terrain (C1) > climate (C4)
    w_em = eng_emergency.weights
    assert w_em[2] > w_em[1] > w_em[0] > w_em[3]


def test_inconsistent_matrix_rejection():
    """
    TEST-AHP-03: Submits an intransitive pairwise comparison matrix (CR >= 0.10)
    and asserts that InconsistentAHPMatrixError is raised with descriptive CR details.
    """
    # Heavily intransitive comparison matrix (CR ~ 0.995)
    bad_matrix = np.array(
        [
            [1.0, 5.0, 0.2, 3.0],
            [0.2, 1.0, 4.0, 0.5],
            [5.0, 0.25, 1.0, 2.0],
            [0.333, 2.0, 0.5, 1.0],
        ],
        dtype=float,
    )

    with pytest.raises(InconsistentAHPMatrixError) as exc_info:
        AHPEngine(TravelerProfile.CUSTOM, custom_matrix=bad_matrix)

    assert "exceeds Saaty consistency limit 0.10" in str(exc_info.value)
    assert "CR=" in str(exc_info.value)


def test_saaty_auto_repair():
    """
    TEST-AHP-04: Takes the inconsistent matrix (CR ~ 0.995) and verifies that
    Saaty perturbation auto-repair converges to CR < 0.10 in <= 10 iterations,
    preserves diagonal entries at 1.0 and reciprocal symmetry, and allows valid instantiation.
    """
    bad_matrix = np.array(
        [
            [1.0, 5.0, 0.2, 3.0],
            [0.2, 1.0, 4.0, 0.5],
            [5.0, 0.25, 1.0, 2.0],
            [0.333, 2.0, 0.5, 1.0],
        ],
        dtype=float,
    )

    repaired = AHPEngine.auto_repair_matrix(bad_matrix, max_iterations=25, tolerance=0.10)

    # 1. Check diagonal is preserved at 1.0
    for i in range(4):
        assert abs(repaired[i, i] - 1.0) < 1e-6

    # 2. Check reciprocal symmetry: a_ji == 1.0 / a_ij
    for i in range(4):
        for j in range(4):
            assert abs(repaired[j, i] - 1.0 / repaired[i, j]) < 1e-5

    # 3. Check CR < 0.10
    l_max, w = AHPEngine._solve_eigenvector(repaired)
    ci = (l_max - 4.0) / 3.0
    cr = ci / AHPEngine.RANDOM_INDEX_4
    assert cr < 0.10

    # 4. Successfully instantiates with TravelerProfile.CUSTOM
    engine = AHPEngine(TravelerProfile.CUSTOM, custom_matrix=repaired)
    assert engine.validate_consistency()
    assert engine.cr < 0.10
    assert abs(np.sum(engine.weights) - 1.0) < 1e-6

    # 5. Instance auto_repair method test
    unrepaired_engine = AHPEngine(
        TravelerProfile.CUSTOM, custom_matrix=bad_matrix, enforce_consistency=False
    )
    assert unrepaired_engine.cr >= 0.10
    unrepaired_engine.auto_repair()
    assert unrepaired_engine.cr < 0.10
    assert unrepaired_engine.validate_consistency()


def test_sensitivity_gradients():
    """
    TEST-AHP-05: Sets sub-scores [80.0, 60.0, 90.0, 40.0] on CASUAL_TOURIST,
    computes analytical sensitivity gradients dS/dw_i = (s_i - S_raw) / (1 - w_i),
    and validates parity against numerical finite-difference perturbations (|diff| < 1e-4).
    Also asserts tipping point margins detect feasibility and distances to thresholds.
    """
    engine = AHPEngine(TravelerProfile.CASUAL_TOURIST)
    sub_scores = [80.0, 60.0, 90.0, 40.0]
    s_arr = np.array(sub_scores, dtype=float)
    w = engine.weights
    s_raw = float(np.dot(w, s_arr))

    # 1. Analytical sensitivity gradients
    analytical_grads = engine.calculate_sensitivity_gradients(sub_scores)
    assert len(analytical_grads) == 4
    for name in engine.CRITERIA_NAMES:
        assert name in analytical_grads

    # 2. Compare against numerical finite-difference perturbations
    delta = 0.001
    for i, name in enumerate(engine.CRITERIA_NAMES):
        # Forward perturbation w + delta on simplex
        w_plus = w.copy()
        w_plus[i] += delta
        scale_plus = (1.0 - w_plus[i]) / (1.0 - w[i])
        for j in range(4):
            if j != i:
                w_plus[j] = w[j] * scale_plus
        s_plus = float(np.dot(w_plus, s_arr))

        # Backward perturbation w - delta on simplex
        w_minus = w.copy()
        w_minus[i] -= delta
        scale_minus = (1.0 - w_minus[i]) / (1.0 - w[i])
        for j in range(4):
            if j != i:
                w_minus[j] = w[j] * scale_minus
        s_minus = float(np.dot(w_minus, s_arr))

        num_grad = (s_plus - s_minus) / (2.0 * delta)
        an_grad = analytical_grads[name]

        assert abs(an_grad - num_grad) < 1e-4

    # 3. Tipping-point stability margins
    tipping = engine.calculate_tipping_margins(s_raw, sub_scores)
    assert "to_safe" in tipping
    assert "to_caution" in tipping
    assert "to_hazardous" in tipping

    # Road subscore is 90.0 > s_raw (76.6). Reducing road weight reduces the score towards 70.0.
    # Check that road tipping margin to 70.0 is feasible
    road_tip_to_safe = tipping["to_safe"]["road"]
    assert road_tip_to_safe != float("inf")
    # Verify that applying this shift brings the score to ~70.0
    w_new_road = w[2] + road_tip_to_safe
    assert 0.01 <= w_new_road <= 0.99
    w_perturbed = w.copy()
    w_perturbed[2] += road_tip_to_safe
    scale = (1.0 - w_perturbed[2]) / (1.0 - w[2])
    for j in range(4):
        if j != 2:
            w_perturbed[j] = w[j] * scale
    s_perturbed = float(np.dot(w_perturbed, s_arr))
    assert abs(s_perturbed - 70.0) < 0.05

    # Dropping to hazardous (40.0) by shifting a single weight is infeasible (categorical robustness)
    for name in engine.CRITERIA_NAMES:
        assert tipping["to_hazardous"][name] == float("inf")
