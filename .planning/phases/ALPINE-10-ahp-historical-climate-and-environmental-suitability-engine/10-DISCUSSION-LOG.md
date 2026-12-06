# Phase 10: AHP, Historical Climate and Environmental Suitability Engine - Discussion Log

**Date:** 2026-11-22  
**Participants:** User & Antigravity  

---

## Gray Area 1: AHP Criteria Hierarchy & Environmental Data Synthesis

### Question 1.1: Criteria Structure
- **Question:** What top-level criteria structure should the upgraded AHP hierarchy evaluate?
- **Options Presented:**
  1. 4-Criteria Decoupled Hierarchy (Terrain Safety, Current Weather, Road & Trail Access, Historical Climate) *(Recommended)*
  2. 5-Criteria Hierarchy (Surface Cover, Topographic Slope, Current Weather, Road Status, Climate)
  3. 3-Criteria Aggregate Hierarchy (Physical Hazard, Access Feasibility, Climate Risk)
  4. You decide
- **Selected Answer:** **4-Criteria Decoupled Hierarchy (Terrain Safety, Current Weather, Road & Trail Access, Historical Climate)**
- **Rationale:** Strictly decouples external telemetry and infrastructure status from satellite land-cover heuristics, eliminating the legacy minor project defect where weather and road status were guessed purely from satellite pixels.

### Question 1.2: Normalization to Criterion Sub-Scores
- **Question:** How should raw environmental inputs (satellite land cover, live weather, road statuses, climate data) be normalized into 0–100 criterion sub-scores?
- **Options Presented:**
  1. Pydantic Domain Models with Continuous Piecewise/Sigmoidal Scoring *(Recommended)*
  2. Discrete Multi-Tier Binning (5 Tiers: Optimal, Good, Moderate, Poor, Prohibitive)
  3. Z-score Climatological Normalization
  4. You decide
- **Selected Answer:** **Pydantic Domain Models with Continuous Piecewise/Sigmoidal Scoring**
- **Rationale:** Strict typed schemas (`TerrainObservation`, `WeatherConditions`, `RoadStatusReport`, `ClimateRecord`) paired with continuous transfer functions bounded in $[0, 100]$ prevent discretization edge effects and ensure smooth gradient evaluations.

### Question 1.3: Handling Missing Live Telemetry Feeds
- **Question:** How should the engine handle missing live feeds (e.g., weather or road status offline during mountain expeditions)?
- **Options Presented:**
  1. Hierarchical Fallback Cascade with Provenance Flags *(Recommended)*
  2. Strict Rejection (`DATA_INSUFFICIENT`)
  3. Neutral Midpoint Imputation (Score = 50)
  4. You decide
- **Selected Answer:** **Hierarchical Fallback Cascade with Provenance Flags**
- **Rationale:** Automatically degrades to 10-year regional climatological baselines and seasonal road pass status, applying an uncertainty penalty and provenance flag so offline predictions never claim false live certainty.

### Question 1.4: Output Metadata & Explainability
- **Question:** What structure and explainability metadata should the suitability engine output alongside the numerical score?
- **Options Presented:**
  1. Transparent Diagnostic Breakdown with Narrative Advisory *(Recommended)*
  2. Minimal Numerical Response
  3. Rule-Only Trace
  4. You decide
- **Selected Answer:** **Transparent Diagnostic Breakdown with Narrative Advisory**
- **Rationale:** Returns final composite score ($0$–$100$), categorical verdict (`SAFE`, `CAUTION`, `HAZARDOUS`), criteria weights vector, criterion sub-scores, positive factor bonuses, negative risk penalty traces, data provenance flags, and an explainable travel advisory paragraph for UI widgets.

---

## Gray Area 2: Traveler Profiles & Dynamic Comparison Matrices

### Question 2.1: Traveler Profiles & Archetype Matrices
- **Question:** Which traveler profiles and AHP comparison matrix configurations should the engine support?
- **Options Presented:**
  1. Multi-Profile Pre-Calibrated Archetypes (Casual Tourist, Mountaineer/Trekker, Emergency/Transit) *(Recommended)*
  2. Single Universal Baseline Matrix
  3. Freeform Interactive Slider Matrix with Live Consistency Gate
  4. You decide
- **Selected Answer:** **Multi-Profile Pre-Calibrated Archetypes (Casual Tourist, Mountaineer/Trekker, Emergency/Transit)**
- **Rationale:** Allows tourists, high-altitude alpine climbers, and emergency transit logistics to receive customized, context-aware suitability evaluations tailored to their specific risk tolerances and capabilities.

### Question 2.2: Principal Eigenvector & Consistency Ratio (CR) Calculation
- **Question:** How should the principal eigenvector and Saaty Consistency Ratio (CR) be computed and validated?
- **Options Presented:**
  1. Exact Principal Eigenvector with Saaty's Empirical RI Table ($CR < 0.10$) *(Recommended)*
  2. Column-Sum Mean Normalization (Geometric Approximation)
  3. Row Geometric Mean (Logarithmic Least Squares)
  4. You decide
- **Selected Answer:** **Exact Principal Eigenvector with Saaty's Empirical RI Table ($CR < 0.10$)**
- **Rationale:** Computes exact dominant eigenvalue $\lambda_{\max}$ via `numpy.linalg.eig`, $CI = (\lambda_{\max} - n)/(n - 1)$, and $CR = CI / RI_n$ (for $n=4$, $RI_4 = 0.90$). Enforces mathematical rigor by rejecting any matrix with $CR \ge 0.10$.

### Question 2.3: Handling Inconsistent Custom Matrices
- **Question:** How should the engine handle custom or dynamically submitted comparison matrices that violate the $CR < 0.10$ threshold?
- **Options Presented:**
  1. Strict Rejection Gate with Diagnostic Feedback & Transitive Repair Option *(Recommended)*
  2. Hard Rejection Only
  3. Silent Degrade to Uniform Weights
  4. You decide
- **Selected Answer:** **Strict Rejection Gate with Diagnostic Feedback & Transitive Repair Option**
- **Rationale:** Raises `InconsistentAHPMatrixError` identifying specific conflicting pairwise judgments while offering an `auto_repair()` method using Saaty's perturbation method to restore consistency.

### Question 2.4: Sensitivity Analysis
- **Question:** Should the AHP engine include mathematical sensitivity analysis to assess decision stability under weight perturbations?
- **Options Presented:**
  1. Analytical Sensitivity Gradient & Tipping-Point Diagnostics *(Recommended)*
  2. Monte Carlo Stochastic Perturbation (100 Iterations)
  3. Static Point Estimates Only
  4. You decide
- **Selected Answer:** **Analytical Sensitivity Gradient & Tipping-Point Diagnostics**
- **Rationale:** Analytically computes weight sensitivity gradients ($\partial S / \partial w_i = s_i - \sum_j w_j s_j$) and stability margins indicating the minimum weight shift required to alter the categorical verdict between `SAFE`, `CAUTION`, and `HAZARDOUS`.

---

## Gray Area 3: Uncertainty & Cloud Discounting Formulation

### Question 3.1: Attenuation Formula
- **Question:** What mathematical formulation should discount the raw suitability score based on model classification entropy ($U$) and cloud cover fraction ($C$)?
- **Options Presented:**
  1. Bounded Multiplicative Attenuation with Explicit Point Trace ($S_{\text{final}} = S_{\text{raw}} \cdot (1 - \lambda_{\text{unc}} U) \cdot (1 - \lambda_{\text{cloud}} C)$) *(Recommended)*
  2. Additive Penalty Subtraction ($S_{\text{final}} = \max(0, S_{\text{raw}} - (\lambda_u U + \lambda_c C))$)
  3. Variance-Inflated Confidence Interval ($S_{\text{mean}} \pm S_{\text{margin}}$)
  4. You decide
- **Selected Answer:** **Bounded Multiplicative Attenuation with Explicit Point Trace**
- **Rationale:** Multiplicative scaling with $\lambda_{\text{unc}} = 0.40$ and $\lambda_{\text{cloud}} = 0.50$ naturally scales deductions proportional to the underlying score while guaranteeing scores never go negative. Exact point traces are recorded in the diagnostic breakdown.

### Question 3.2: Uncertainty & Cloud Thresholding Policy
- **Question:** What thresholding policy should apply when uncertainty or cloud cover is excessively high?
- **Options Presented:**
  1. Two-Tier Threshold Policy (Proportional discount up to 50% cloud / 0.70 entropy, hard gate above) *(Recommended)*
  2. Soft Degradation Only (Continuous attenuation without hard cutoff)
  3. Binary Rejection (Reject if cloud > 30% or entropy > 0.50)
  4. You decide
- **Selected Answer:** **Two-Tier Threshold Policy**
- **Rationale:** Allows smooth proportional discounting for minor to moderate cloud cover and entropy, but triggers a strict safety gate ($S_{\text{final}} = 0$, `DATA_INSUFFICIENT`) when cloud cover $> 50\%$ or mean entropy $> 0.70$.

### Question 3.3: Spatial Aggregation Across Area of Interest (AOI)
- **Question:** How should pixel-level entropy and cloud cover from Phase 9 be aggregated across an area of interest (AOI) or route corridor?
- **Options Presented:**
  1. Spatial Mean with 95th-Percentile Peak Risk Guard *(Recommended)*
  2. Simple Spatial Mean
  3. Worst-Case Maximum Penalty (max entropy / max cloud in AOI)
  4. You decide
- **Selected Answer:** **Spatial Mean with 95th-Percentile Peak Risk Guard**
- **Rationale:** Computes both spatial mean and 95th-percentile entropy across the queried polygon or route corridor; if 95th-percentile exceeds $0.75$, triggers a localized hazard advisory even if the broad average appears safe.

### Question 3.4: Acute Hazard Overrides
- **Question:** How should uncertainty penalties interact with acute, non-negotiable ground hazards (e.g. avalanche warning or closed road pass)?
- **Options Presented:**
  1. Non-Overridable Acute Hazard Clamp (Verdict clamped to HAZARDOUS if acute danger detected) *(Recommended)*
  2. Standard Weighted Penalty (Acute hazard heavily penalizes criterion but does not clamp overall verdict)
  3. Dual Scoring (Suitability score alongside independent Hazard Alert flag)
  4. You decide
- **Selected Answer:** **Non-Overridable Acute Hazard Clamp**
- **Rationale:** Mountain safety requires that critical life hazards (e.g., closed mountain passes, blizzards, avalanche warnings, severe slope ice) clamp the final verdict to `HAZARDOUS` ($S_{\text{final}} \le 20$), preventing high scores in other criteria from masking lethal conditions.

---

## Gray Area 4: Historical Climate Baselines & Anomaly Diagnostics

### Question 4.1: Historical Climate Baseline Dataset Structure
- **Question:** How should the 10-year monthly historical climate baseline data be structured and stored for the study regions (e.g., Manali, Rohtang Pass, Solang)?
- **Options Presented:**
  1. Regional Monthly Baseline Profiles (JSON/YAML) — Static structured database with 10-year monthly averages (mean/min/max temperature, precipitation mm, snow likelihood %, wind speed km/h, extreme storm probability) mapped to regional spatial bounding boxes. *(Recommended)*
  2. Gridded Climatological NetCDF/Zarr Rasters — Spatial multidimensional grids interpolated across the entire Himalayan test region at 1km resolution.
  3. External ERA5/Copernicus Reanalysis API Integration — Query ECMWF or NASA POWER historical API on demand at runtime.
- **Selected Answer:** **Regional Monthly Baseline Profiles (JSON/YAML)**
- **Rationale:** Structured JSON provides instant offline access, zero external API runtime dependencies, complete deterministic testability, and fast bounding-box region lookups for key Himalayan corridors.

### Question 4.2: Statistical Anomaly Detection Metric
- **Question:** How should current/forecast weather observations be compared against the 10-year monthly historical baseline to detect anomalies?
- **Options Presented:**
  1. Z-Score Standard Deviation & Percentage Deviation Bounds — Compute standard score $Z = (X_{\text{current}} - \mu_{10\text{yr}}) / \sigma_{10\text{yr}}$ for temperature and wind; flag anomalies when $|Z| \ge 2.0$ (severe) or $|Z| \ge 1.5$ (moderate), plus absolute precipitation/snow surge ratio ($> 150\%$ of monthly norm). *(Recommended)*
  2. Absolute Difference Thresholds — Simple fixed numeric offsets (e.g., $\Delta T > 5^\circ\text{C}$ or rainfall $> 25\text{mm}$ above monthly average).
  3. Percentile Climatology Ranks — Rank current observation against the empirical distribution (e.g. 95th percentile event).
- **Selected Answer:** **Z-Score Standard Deviation & Percentage Deviation Bounds**
- **Rationale:** Standard $Z$-scores provide statistically sound, normalized measures of departure from 10-year monthly norms that adjust naturally across high-variance vs low-variance seasons.

### Question 4.3: Climate Criterion Sub-Score Impact
- **Question:** How should the Historical Climate sub-score ($s_{\text{climate}} \in [0, 100]$) be computed and impacted by climate anomalies?
- **Options Presented:**
  1. Seasonal Norm Base Score Penalized by Anomaly Severity — Establish a seasonal baseline suitability score for the current calendar month (e.g. high tourist season = 85, harsh winter = 40), then apply graduated deductions for severe temperature or precipitation anomalies (e.g. unseasonal blizzards or monsoon surges). *(Recommended)*
  2. Pure Climatological Favorability (Static Monthly Index) — Use pre-calculated monthly suitability index without anomaly deductions (leaving anomalies exclusively to the live weather criterion).
  3. Inverted Risk Score — Scale score strictly inversely to the distance of current conditions from ideal mountain travel weather ($T \approx 15^\circ\text{C}$, 0mm rain).
- **Selected Answer:** **Seasonal Norm Base Score Penalized by Anomaly Severity**
- **Rationale:** Naturally captures the expected seasonal favorability of alpine travel while penalizing unseasonal deviations that indicate volatile or destabilized weather patterns.

### Question 4.4: Diagnostic Alerts & Explainability Feedback
- **Question:** What diagnostic alerts and advisory feedback should be generated when a significant climate anomaly is detected?
- **Options Presented:**
  1. Structured Anomaly Breakdown with Climatological Context — Emit specific anomaly descriptors (e.g., `UNSEASONAL_HEAVY_SNOW`, `EXTREME_HEATWAVE`, `UNPRECEDENTED_PRECIPITATION`) with historical comparison stats ($\mu$, $\sigma$, historical return period estimate) and human-readable safety advisory. *(Recommended)*
  2. Binary Flag Only (`IS_ANOMALOUS: true/false`) — Report a simple boolean warning flag without historical baseline numbers.
  3. Climatological Z-Score Table Only — Return raw numerical deviations without human-readable safety advisories.
- **Selected Answer:** **Structured Anomaly Breakdown with Climatological Context**
- **Rationale:** High-altitude mountain travelers and disaster management teams need clear actionable context explaining why an anomaly is dangerous (e.g. unseasonal freeze at pass level) along with the quantitative evidence.
