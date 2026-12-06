# Phase 10: AHP, Historical Climate and Environmental Suitability Engine - Context

**Gathered:** 2026-11-22  
**Status:** Ready for planning  

<domain>
## Phase Boundary

Phase 10 delivers the multi-criteria environmental suitability engine for Alpine Explorer 2.0. It bridges machine learning terrain predictions (Phase 9 raster outputs: continuous 6-class land cover, normalized Shannon entropy uncertainty maps, and vectorized hazard zones) with real-world travel safety analysis.

The engine synthesizes four decoupled environmental criteria:
1. **Terrain Safety**: Derived from satellite classification probabilities, slope hazard, and Phase 9 spatial uncertainty ($U \in [0, 1]$).
2. **Current Weather Conditions**: Ingesting ambient temperature, wind chill, wind speed, precipitation, and visibility telemetry.
3. **Road and Trail Accessibility**: Pass status, landslide blockages, trail surface viability, and transit infrastructure reports.
4. **Historical Climate Baseline & Anomalies**: Statistical comparison of current observations against 10-year regional climatological norms ($Z$-score anomalies).

It provides mathematically verified Analytic Hierarchy Process (AHP) weighting with Saaty Consistency Ratio validation ($CR < 0.10$), multi-profile archetypes (`CASUAL_TOURIST`, `HIGH_ALTITUDE_TREKKER`, `EMERGENCY_TRANSPORT`), uncertainty/cloud attenuation discounting, and non-overridable acute hazard safety clamps.
</domain>

<decisions>
## Implementation Decisions

### Area 1: AHP Criteria Hierarchy & Environmental Data Synthesis
- **D-01 (4-Criteria Decoupled Hierarchy):** Evaluates 4 distinct, orthogonal criteria: Terrain Safety ($C_1$), Current Weather ($C_2$), Road & Trail Access ($C_3$), and Historical Climate Baseline ($C_4$). Strictly decouples external telemetry and infrastructure status from satellite land-cover heuristics, eliminating the legacy minor project defect where weather and road status were guessed purely from satellite pixels. — **Reversibility:** costly — Defines core mathematical hierarchy and matrix dimensionality ($4 \times 4$).
- **D-02 (Pydantic Domain Models with Continuous Scoring):** Define strict typed schemas (`TerrainObservation`, `WeatherConditions`, `RoadStatusReport`, `ClimateRecord`, `SuitabilityDiagnostic`, `SuitabilityResult`) using Pydantic v2. Evaluate continuous mathematical scoring functions (e.g., wind chill & precipitation drop weather score; road passes and landslide hazards scale road score; steep snow/ice slope risk drops terrain score) bounded in $[0, 100]$. — **Reversibility:** reversible.
- **D-03 (Hierarchical Fallback Cascade with Provenance Flags):** When live telemetry APIs (weather or road status) are unreachable or missing during mountain operations, automatically degrade to 10-year regional climatological baselines and seasonal road pass status. Record data provenance flags (e.g. `weather_source='historical_baseline_fallback'`, `road_source='seasonal_historical_norm'`) and apply an uncertainty penalty so offline predictions never claim false live certainty. — **Reversibility:** reversible.
- **D-04 (Transparent Diagnostic Breakdown with Narrative Advisory):** Return a rich structured output containing: final composite suitability score ($S_{\text{final}} \in [0, 100]$), categorical verdict (`SAFE`, `CAUTION`, `HAZARDOUS`), criteria weights vector $\mathbf{w}$, criterion sub-scores ($s_i \in [0, 100]$), positive factor bonuses, negative risk penalty traces, data provenance flags, and an explainable travel advisory paragraph for UI widgets. — **Reversibility:** reversible.

### Area 2: Traveler Profiles & Dynamic Comparison Matrices
- **D-05 (Multi-Profile Pre-Calibrated Archetypes):** Support 3 verified traveler profiles with distinct, mathematically validated pairwise comparison matrices ($CR < 0.10$):
  - `CASUAL_TOURIST`: Heavily prioritizes accessible infrastructure and benign weather ($w_{\text{road}} \approx 0.45, w_{\text{weather}} \approx 0.35, w_{\text{terrain}} \approx 0.15, w_{\text{climate}} \approx 0.05$).
  - `HIGH_ALTITUDE_TREKKER`: Balances terrain safety and weather severity ($w_{\text{terrain}} \approx 0.40, w_{\text{weather}} \approx 0.35, w_{\text{climate}} \approx 0.15, w_{\text{road}} \approx 0.10$).
  - `EMERGENCY_TRANSPORT`: Prioritizes road pass viability and acute weather hazards ($w_{\text{road}} \approx 0.50, w_{\text{weather}} \approx 0.30, w_{\text{terrain}} \approx 0.15, w_{\text{climate}} \approx 0.05$). — **Reversibility:** costly — Sets core user interaction model and baseline matrices.
- **D-06 (Exact Principal Eigenvector with Saaty's Empirical RI Table):** Compute the exact dominant eigenvalue $\lambda_{\max}$ and corresponding normalized eigenvector $\mathbf{w}$ via `numpy.linalg.eig`. Calculate Consistency Index $CI = (\lambda_{\max} - n)/(n - 1)$ and Consistency Ratio $CR = CI / RI_n$ (where $RI_4 = 0.90$ from Saaty's standard empirical table). Enforce pre-flight validation failing with an error if $CR \ge 0.10$ for any profile matrix. — **Reversibility:** one-way — Mathematical consistency standard ($CR < 0.10$) is a mandatory scientific invariance.
- **D-07 (Strict Rejection Gate with Diagnostic Feedback & Auto-Repair):** For custom or dynamic matrices submitted at runtime, if $CR \ge 0.10$, raise `InconsistentAHPMatrixError` detailing the conflicting judgment pairs (e.g., $A > B$ and $B > C$ but $C > A$). Provide an optional `auto_repair()` method using Saaty's perturbation method to restore $CR < 0.10$ with minimal element modification. — **Reversibility:** reversible.
- **D-08 (Analytical Sensitivity Gradient & Tipping-Point Diagnostics):** Calculate weight sensitivity gradients ($\partial S / \partial w_i = s_i - \sum_j w_j s_j$) and identify stability margins (i.e., how much criterion weight must shift to alter the categorical verdict between `SAFE`, `CAUTION`, and `HAZARDOUS`). Guarantees scientific explainability. — **Reversibility:** reversible.

### Area 3: Uncertainty & Cloud Discounting Formulation
- **D-09 (Bounded Multiplicative Attenuation with Explicit Point Trace):** Attenuate the raw weighted suitability score $S_{\text{raw}} = \sum_i w_i s_i$ using Phase 9 classification entropy $U \in [0, 1]$ and cloud cover fraction $C \in [0, 1]$:
  $$S_{\text{final}} = S_{\text{raw}} \times (1 - \lambda_{\text{unc}} \cdot U) \times (1 - \lambda_{\text{cloud}} \cdot C)$$
  with default parameters $\lambda_{\text{unc}} = 0.40$ and $\lambda_{\text{cloud}} = 0.50$. Record explicit point deductions in the diagnostic trace (e.g. `uncertainty_deduction: -12.4`, `cloud_deduction: -8.1`). — **Reversibility:** costly — Core mathematical formulation for travel scoring.
- **D-10 (Two-Tier Threshold Policy):** Proportional discount applies when cloud fraction $C \le 0.50$ and mean entropy $U \le 0.70$. If cloud fraction $C > 0.50$ or mean entropy $U > 0.70$, trigger a hard safety gate returning $S_{\text{final}} = 0.0$ and verdict `DATA_INSUFFICIENT`, refusing to certify travel safety under blind or chaotic observation. — **Reversibility:** reversible.
- **D-11 (Spatial Mean with 95th-Percentile Peak Risk Guard):** When evaluating an Area of Interest (AOI) polygon or route corridor from Phase 9 raster outputs, compute both spatial mean and 95th-percentile entropy. If the 95th-percentile entropy exceeds $0.75$, trigger a localized hazard advisory even if the area-wide average entropy appears acceptable. — **Reversibility:** reversible.
- **D-12 (Non-Overridable Acute Hazard Clamp):** If an acute environmental danger is detected (e.g., closed mountain pass, active blizzard, avalanche warning, or severe ice risk on steep terrain), the final verdict is hard-clamped to `HAZARDOUS` ($S_{\text{final}} \le 20.0$). A high weighted average across other benign criteria can never mask acute lethal danger. — **Reversibility:** one-way — Critical alpine life-safety rule.

### Area 4: Historical Climate Baselines & Anomaly Diagnostics
- **D-13 (Regional Monthly Baseline Profiles JSON):** Store 10-year monthly historical climate baseline data for regional bounding boxes (Manali, Rohtang Pass, Solang Valley, Leh-Manali Corridor) in structured JSON format (`alpine_explorer/data/climate/historical_climate_baselines.json`). Each monthly profile contains mean/min/max temperature, precipitation (mm), snow likelihood (%), mean wind speed (km/h), and extreme weather event frequencies. — **Reversibility:** reversible.
- **D-14 (Z-Score Standard Deviation & Percentage Deviation Bounds):** Detect climate anomalies by calculating standard score $Z = (X_{\text{current}} - \mu_{10\text{yr}}) / \sigma_{10\text{yr}}$ for temperature and wind speed. Flag anomalies as `MODERATE_ANOMALY` when $|Z| \ge 1.5$ and `SEVERE_ANOMALY` when $|Z| \ge 2.0$. For precipitation and snowfall, flag surges exceeding $> 150\%$ of monthly norms. — **Reversibility:** reversible.
- **D-15 (Seasonal Norm Base Score Penalized by Anomaly Severity):** Derive the Historical Climate criterion sub-score ($s_{\text{climate}} \in [0, 100]$) from a seasonal norm base score for the calendar month (e.g., high summer tourist season = 85, harsh mid-winter = 40), then apply graduated deductions for identified anomalies (e.g., unseasonal blizzard: $-30$, monsoon deluge surge: $-25$). — **Reversibility:** reversible.
- **D-16 (Structured Anomaly Breakdown with Climatological Context):** Output detailed diagnostic alerts with standardized taxonomy keys (`UNSEASONAL_HEAVY_SNOW`, `EXTREME_HEATWAVE`, `UNPRECEDENTED_PRECIPITATION`, `HIGH_WIND_EVENT`), statistical context ($\mu$, $\sigma$, historical deviation percentage), and clear, human-readable safety advisories for decision-makers. — **Reversibility:** reversible.

### Agent's Discretion & Architecture
- **Pydantic Validation**: All public inputs and outputs use Pydantic models for strict type safety and schema validation.
- **Saaty Auto-Repair**: Auto-repair employs Saaty's perturbation method, identifying the element with the maximum absolute difference between $a_{ij}$ and $w_i / w_j$, adjusting it towards the ideal ratio until $CR < 0.10$.
- **Fast Execution**: Pure NumPy operations for all matrix algebra and vector operations, guaranteeing $< 5\text{ ms}$ evaluation latency per suitability query.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Core Requirements & Roadmaps
- `.planning/REQUIREMENTS.md` — Section "AHP & Environmental Suitability Engine (Phase 10)" for `AHP-01`, `AHP-02`, `AHP-03`.
- `.planning/ROADMAP.md` — Phase 10 objectives, dependencies, deliverables, and success criteria.

### Machine Learning & Geospatial Precedents
- `alpine_explorer/core/geospatial_inference.py` — Phase 9 continuous raster inference, normalized Shannon entropy uncertainty ($U \in [0, 1]$), priority snow thresholding ($\tau^* = 0.34$).
- `alpine_explorer/core/tile_generator.py` — Slippy tile and vector GeoJSON contour generation.
- `alpine_explorer/reports/calibration_parameters.json` — Phase 8 locked temperature scalar ($T^* = 2.3315$) and snow decision threshold ($\tau^* = 0.34$).

### Existing Legacy Code to be Modernized
- `alpine_explorer/core/ahp_engine.py` — Legacy heuristic AHP engine (to be completely replaced with modern decoupled 4-criteria engine).
- `alpine_explorer/core/historical_engine.py` — Legacy static baseline engine (to be upgraded with 10-year statistical norms and Z-score anomaly diagnostics).

</canonical_refs>
