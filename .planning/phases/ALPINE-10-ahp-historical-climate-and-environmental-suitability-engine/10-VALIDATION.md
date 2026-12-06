---
phase: "10"
slug: "ahp-historical-climate-and-environmental-suitability-engine"
status: draft
nyquist_compliant: true
wave_0_complete: false
created: "2026-11-22"
---

# Phase 10 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 9.2.0 |
| **Config file** | none — standard pytest discovery |
| **Quick run command** | `.venv\Scripts\python -m pytest tests/test_ahp_engine.py tests/test_historical_climate.py tests/test_suitability_engine.py -v` |
| **Full suite command** | `.venv\Scripts\python -m pytest tests/ -v` |
| **Estimated runtime** | ~15 seconds |

---

## Sampling Rate

- **After every task commit:** Run `.venv\Scripts\python -m pytest tests/test_ahp_engine.py tests/test_historical_climate.py tests/test_suitability_engine.py -v`
- **After every plan wave:** Run `.venv\Scripts\python -m pytest tests/ -v`
- **Before `/gsd-verify-work`:** Full suite must be green (149+ baseline tests + Phase 10 tests passing)
- **Max feedback latency:** 15 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 10-01-01 | 01 | 1 | AHP-01, AHP-02 | — | Pydantic domain models validate inputs & bounds [0, 100] | unit | `.venv\Scripts\python -m pytest tests/test_ahp_engine.py::test_suitability_pydantic_schemas -v` | ❌ W0 | ⬜ pending |
| 10-01-02 | 01 | 1 | AHP-02 | — | Exact dominant eigenvalue $\lambda_{\max}$ & normalized eigenvector $\mathbf{w}$ via numpy | unit | `.venv\Scripts\python -m pytest tests/test_ahp_engine.py::test_exact_eigenvector_computation -v` | ❌ W0 | ⬜ pending |
| 10-01-03 | 01 | 1 | AHP-02 | — | Saaty Consistency Ratio ($CR < 0.10$) verified on all 3 traveler profile archetypes | unit | `.venv\Scripts\python -m pytest tests/test_ahp_engine.py::test_traveler_profile_consistency_ratios -v` | ❌ W0 | ⬜ pending |
| 10-01-04 | 01 | 1 | AHP-02 | — | Inconsistent custom matrix ($CR \ge 0.10$) raises `InconsistentAHPMatrixError` | unit | `.venv\Scripts\python -m pytest tests/test_ahp_engine.py::test_inconsistent_matrix_rejection -v` | ❌ W0 | ⬜ pending |
| 10-01-05 | 01 | 1 | AHP-02 | — | Saaty perturbation auto-repair restores $CR < 0.10$ within $\le 10$ iterations | unit | `.venv\Scripts\python -m pytest tests/test_ahp_engine.py::test_saaty_auto_repair -v` | ❌ W0 | ⬜ pending |
| 10-01-06 | 01 | 1 | AHP-02 | — | Analytical sensitivity gradients ($\partial S / \partial w_i$) match finite-difference perturbation | unit | `.venv\Scripts\python -m pytest tests/test_ahp_engine.py::test_sensitivity_gradients -v` | ❌ W0 | ⬜ pending |
| 10-02-01 | 02 | 2 | AHP-01 | — | 10-year regional monthly climate baselines schema & complete monthly profile loading | unit | `.venv\Scripts\python -m pytest tests/test_historical_climate.py::test_historical_baseline_loading -v` | ❌ W0 | ⬜ pending |
| 10-02-02 | 02 | 2 | AHP-01 | — | Standardized $Z$-score anomaly detection & precipitation/snow surge ratio | unit | `.venv\Scripts\python -m pytest tests/test_historical_climate.py::test_zscore_anomaly_detection -v` | ❌ W0 | ⬜ pending |
| 10-02-03 | 02 | 2 | AHP-01 | — | Climate sub-score calculation ($s_{\text{climate}} \in [0, 100]$) with seasonal norm & anomaly penalties | unit | `.venv\Scripts\python -m pytest tests/test_historical_climate.py::test_climate_subscore_derivation -v` | ❌ W0 | ⬜ pending |
| 10-02-04 | 02 | 2 | AHP-03 | — | Bounded multiplicative uncertainty & cloud attenuation monotonic decay | unit | `.venv\Scripts\python -m pytest tests/test_suitability_engine.py::test_uncertainty_cloud_attenuation -v` | ❌ W0 | ⬜ pending |
| 10-02-05 | 02 | 2 | AHP-03 | — | Two-tier threshold hard gate ($C > 0.50$ or $U > 0.70 \to 0.0$ `DATA_INSUFFICIENT`) | unit | `.venv\Scripts\python -m pytest tests/test_suitability_engine.py::test_two_tier_threshold_gate -v` | ❌ W0 | ⬜ pending |
| 10-02-06 | 02 | 2 | AHP-03 | — | Spatial mean & 95th-percentile peak risk alert across AOI polygons | unit | `.venv\Scripts\python -m pytest tests/test_suitability_engine.py::test_peak_entropy_risk_guard -v` | ❌ W0 | ⬜ pending |
| 10-02-07 | 02 | 2 | AHP-01, AHP-03 | — | Non-overridable acute hazard safety clamp forces verdict `HAZARDOUS` ($S \le 20.0$) | unit | `.venv\Scripts\python -m pytest tests/test_suitability_engine.py::test_acute_hazard_safety_clamp -v` | ❌ W0 | ⬜ pending |
| 10-02-08 | 02 | 2 | AHP-01, AHP-02, AHP-03 | — | End-to-end multi-scenario integration across all 3 traveler profiles | e2e | `.venv\Scripts\python -m pytest tests/test_suitability_engine.py::test_end_to_end_scenarios -v` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/test_ahp_engine.py` — Test suite for Pydantic models, AHP eigenvector math, consistency ratio, traveler profiles, auto-repair, and sensitivity gradients.
- [ ] `tests/test_historical_climate.py` — Test suite for 10-year climate baselines JSON, Z-score anomaly calculations, surge metrics, and climate sub-score derivation.
- [ ] `tests/test_suitability_engine.py` — Test suite for environmental suitability coordinator, uncertainty attenuation, two-tier gating, acute hazard clamp, and end-to-end multi-scenario evaluations.

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 15s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** verified 2026-11-22
