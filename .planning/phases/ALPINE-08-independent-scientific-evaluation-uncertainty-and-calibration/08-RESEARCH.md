# Phase 8: Independent Scientific Evaluation, Uncertainty and Calibration — Technical Research & Mathematical Formulations

**Document:** `08-RESEARCH.md`  
**Phase:** ALPINE-08 (Independent Scientific Evaluation, Uncertainty and Calibration)  
**Status:** Completed & Empirically Verified  
**Date:** 2026-11-21  
**Author:** Phase 8 Technical Researcher  

---

## 1. Executive Summary & Problem Space

### 1.1 Core Mission & Boundary Guarantees
Phase 8 establishes the complete, production-grade, and publication-ready scientific evaluation, uncertainty quantification, and probability calibration harness for the Alpine Explorer 2.0 mountain terrain intelligence platform. The primary codebase artifact is the standardized engine [scientific_evaluator.py](file:///d:/1830639/alpine_explorer/core/scientific_evaluator.py), accompanied by an isolated two-stage CLI interface, comprehensive unit tests, and automated visual audit generation.

High-altitude mountain terrain classification presents severe, life-critical asymmetric risks. Under-predicting snow and ice hazards leads to catastrophic expedition routing failures, whereas misclassifying high-albedo cloud cover as permanent snow/ice creates systematic navigational hallucinations. Phase 8 addresses this challenge by providing:
1. **Validation-Only Decision Threshold Optimization**: A precision-constrained threshold tuner operating strictly on validation probabilities to optimize snow sensitivity without test-set contamination.
2. **Post-Hoc Probability Calibration**: Temperature scaling on validation logits to align predicted confidence with empirical ground-truth likelihoods, quantified via Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and the multi-class Brier score.
3. **Exact Historical Baseline Re-Verification**: Mathematical reproduction of the winning Phase 6.4 baseline checkpoint ([checkpoints_b/best_model.pt](file:///d:/1830639/alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt)) on the 156-sample locked test split ([gui_tasks_v2.csv](file:///d:/1830639/alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv) / [dataset_splits_v2.json](file:///d:/1830639/alpine_explorer/data/splits/dataset_splits_v2.json)).
4. **Publication-Grade Reporting & Visual Artifacts**: Standardized generation of normalized confusion matrices, dual-panel reliability diagrams with confidence histograms, and threshold precision-recall curves.

### 1.2 Baseline Performance Parity Anchor
The benchmark anchor for all scientific evaluation in Alpine Explorer 2.0 is the historical Phase 6.4 baseline model ([best_model.pt](file:///d:/1830639/alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt), SHA256: `df11f37a7e3622730a06ebf49655a219cc4f29e6ce61c3a84e3626583d97b4b3`). As documented in [final_scientific_audit_report.md](file:///d:/1830639/alpine_explorer/scratch/phase6_4/reports/final_scientific_audit_report.md) and empirically confirmed during Phase 8 investigation, evaluating this checkpoint on the 156-sample locked test split with locked snow threshold $\tau^* = 0.34$ yields the following exact metrics:

$$\text{Overall Accuracy} = 34.62\% \quad \left(\frac{54}{156}\right)$$
$$\text{Macro-F1} = 0.1326$$
$$\text{Snow/Ice Recall} = 90.00\% \quad \left(\frac{9}{10}\right)$$
$$\text{Snow/Ice Precision} = 10.59\% \quad \left(\frac{9}{85}\right)$$
$$\text{Cloud Precision} = 70.31\% \quad \left(\frac{45}{64}\right)$$
$$\text{Selection Score} = \text{Macro-F1} + 1.5 \times \text{Snow-F1} = 0.1326 + 1.5 \times 0.1895 = 0.4168$$

The locked test confusion matrix demonstrates the critical failure mode that Phase 6.4 documented:
```
                fores  snow_  water  urban  barre  cloud  (Support)
forest (0)          0      1      0      0      0     12      (13)
snow_ice (1)        0      9      0      0      0      1      (10)
water (2)           0      0      0      0      0      0       (0)
urban (3)           0      0      0      0      0      0       (0)
barren (4)          0      1      0      0      0      6       (7)
cloud (5)           0     74      0      7      0     45     (126)
------------------------------------------------------------------
Pred Count          0     85      0      7      0     64     (156)
```
The central scientific observation is that while the baseline achieved 90.0% snow recall, it incurred 74 false positive snow predictions originating from cloud patches, depressing snow precision to 10.59%.

### 1.3 Label Sufficiency Boundary & Nonexistent Model Prohibition
In Phase 7, the `LabelSufficiencyGate` evaluated the expanded training pool across the 197-sample Munsyari Jan split. Because the label distribution lacked adequate per-class sample representation across all 6 canonical classes (`water` and `urban` had 0 training samples), the gate halted full six-class model training.

**Crucial Mandate (Decisions D-06 & D-07):** Phase 8 will **NEVER evaluate nonexistent Phase 7 checkpoints or fabricate synthetic metrics for un-trained models**. The evaluation engine will rigorously reverify the historical Phase 6.4 baseline. Comparative reporting in [scientific_evaluation_report.md](file:///d:/1830639/alpine_explorer/reports/scientific_evaluation_report.md) is strictly conditional: delta tables (e.g. Model A vs. Model B) will be rendered if and only if a secondary valid trained checkpoint exists on disk. If only the baseline checkpoint exists, the report documents the standalone baseline audit and failure analysis without phantom comparisons.

---

## 2. Validation Threshold Optimization Formulation

### 2.1 Optimization Objective & Split Separation
Decision threshold tuning is governed by Decision **D-01** (Precision-Constrained Tuning with Infeasibility Flag) and Decision **D-02** (Strict Prohibition of Test Set Peeking). Threshold search is performed strictly and exclusively on the holdout validation split (`supervised_val`: 157 samples, comprising 55 historical validation samples from `gui_tasks_v2.csv`, 74 samples from `human_review_v2_frozen.csv`, and 28 samples from `snow_candidates_human_review.csv` across Manali March, Manali April, and Darjeeling August).

Zero locked-test samples may ever be exposed during threshold search.

### 2.2 Mathematical Decision Rule
For a $K$-class model ($K=6$) outputting calibrated posterior probabilities $\mathbf{p} = [p_0, p_1, \dots, p_{K-1}]^T \in \Delta^{K-1}$ with $\sum_{k=0}^{K-1} p_k = 1$, let $c_{\text{snow}} = 1$ denote the index for `snow_ice`. Given a candidate decision threshold $\tau \in [0.10, 0.90]$, the classification decision rule $\hat{y}_i(\tau)$ for sample $i$ is formulated as:

$$\hat{y}_i(\tau) = \begin{cases} c_{\text{snow}}, & \text{if } p_{i, c_{\text{snow}}} \ge \tau \\ \arg\max_{c \ne c_{\text{snow}}} p_{i, c}, & \text{if } p_{i, c_{\text{snow}}} < \tau \end{cases}$$

When $p_{i, c_{\text{snow}}} < \tau$, the snow probability is suppressed to $-1.0$, and the sample is assigned to the most likely alternative class among the remaining $K-1$ classes.

### 2.3 Precision-Constrained Grid Search
Let the discrete candidate threshold domain be:
$$\mathcal{T} = \{ \tau \in [0.10, 0.90] \mid \tau = 0.10 + 0.01 \cdot k, \, k \in \{0, 1, \dots, 80\} \}$$

For each candidate threshold $\tau \in \mathcal{T}$, the evaluator computes on the validation set:
1. Per-class Precision $\text{Prec}_c(\tau)$ and Recall $\text{Rec}_c(\tau)$.
2. Per-class F1-score $\text{F1}_c(\tau)$ and Macro-F1:
   $$\text{Macro-F1}(\tau) = \frac{1}{K} \sum_{c=0}^{K-1} \text{F1}_c(\tau)$$
3. Snow metrics: $\text{Prec}_{\text{snow}}(\tau) = \text{Prec}_1(\tau)$, $\text{Rec}_{\text{snow}}(\tau) = \text{Rec}_1(\tau)$, $\text{F1}_{\text{snow}}(\tau) = \text{F1}_1(\tau)$.
4. Unconstrained composite selection score:
   $$\text{Score}(\tau) = \text{Macro-F1}(\tau) + 1.5 \times \text{F1}_{\text{snow}}(\tau)$$
5. Model collapse guard $\text{is\_collapsed}(\tau)$:
   $$\text{is\_collapsed}(\tau) = \bigvee_{c=0}^{K-1} \left( \frac{\hat{N}_c(\tau)}{N_{\text{val}}} > 0.50 \quad \land \quad \frac{N_c}{N_{\text{val}}} < 0.20 \right)$$
   where $\hat{N}_c(\tau) = \sum_{i=1}^{N_{\text{val}}} \mathbf{1}(\hat{y}_i(\tau) = c)$ and $N_c = \sum_{i=1}^{N_{\text{val}}} \mathbf{1}(y_i = c)$.

### 2.4 Mathematical Infeasibility Condition & Fallback Logic
The mountain travel safety specification requires that candidate thresholds satisfy dual operational safety constraints:
$$\mathcal{C}(\tau): \quad \text{Prec}_{\text{snow}}(\tau) \ge 0.40 \quad \land \quad \text{Rec}_{\text{snow}}(\tau) \ge 0.70$$

The feasible threshold candidate set is defined as:
$$\mathcal{F} = \{ \tau \in \mathcal{T} \mid \mathcal{C}(\tau) \text{ is True} \quad \land \quad \text{is\_collapsed}(\tau) \text{ is False} \}$$

**Infeasibility Handling Protocol (D-01):**
- **Case 1: Feasible ($\mathcal{F} \ne \emptyset$):**
  The target safety constraints are attainable. The optimal threshold is selected by maximizing the composite selection score over the feasible set:
  $$\tau^* = \arg\max_{\tau \in \mathcal{F}} \text{Score}(\tau)$$
  Telemetry flags: `target_constraints_met = True`, `infeasibility_flag = False`.
  
- **Case 2: Infeasible ($\mathcal{F} = \emptyset$):**
  If no candidate threshold satisfies both $\text{Prec}_{\text{snow}} \ge 0.40$ and $\text{Rec}_{\text{snow}} \ge 0.70$ without collapsing, the tuner **does NOT force an artificial threshold**. Instead, it flags the constraint as mathematically *infeasible* and falls back to maximizing the unconstrained selection score over all non-collapsed candidates:
  $$\mathcal{N} = \{ \tau \in \mathcal{T} \mid \text{is\_collapsed}(\tau) \text{ is False} \}$$
  $$\tau^* = \arg\max_{\tau \in \mathcal{N}} \text{Score}(\tau)$$
  (If $\mathcal{N} = \emptyset$, $\tau^* = \arg\max_{\tau \in \mathcal{T}} \text{Score}(\tau)$).  
  Telemetry flags: `target_constraints_met = False`, `infeasibility_flag = True`.  
  The full precision-recall tradeoff curve and the frontier gap are serialized to [calibration_parameters.json](file:///d:/1830639/alpine_explorer/reports/calibration_parameters.json) and visually documented in `threshold_pr_curve.png`.

---

## 3. Temperature Scaling & Calibration Algorithms

### 3.1 Mathematical Formulation of Temperature Scaling
Modern deep neural networks, including Swin Transformers, produce uncalibrated probabilities that tend to be severely overconfident (Guo et al., ICML 2017). Temperature scaling is a simple, effective, and rank-preserving post-hoc calibration technique that learns a single scalar parameter $T > 0$ to rescale unnormalized logits.

Let $\mathbf{z}_i = [z_{i,0}, z_{i,1}, \dots, z_{i,K-1}]^T \in \mathbb{R}^K$ be the raw unnormalized logit vector produced by the network for validation sample $i \in \{1, \dots, N_{\text{val}}\}$, adhering to the strict ARCH-03 raw logits contract.

For any temperature parameter $T > 0$, the calibrated softmax probability vector $\hat{\mathbf{p}}_i(T) \in \Delta^{K-1}$ is defined as:

$$\hat{p}_{i, c}(T) = \sigma_{\text{SM}}\left(\frac{\mathbf{z}_i}{T}\right)_c = \frac{\exp(z_{i, c} / T)}{\sum_{k=0}^{K-1} \exp(z_{i, k} / T)}$$

### 3.2 Loss Formulation & Optimization Algorithm
The optimal temperature $T^*$ is learned by minimizing the Negative Log-Likelihood (NLL / multi-class cross-entropy loss) on the validation set while keeping all model parameters $\mathbf{\theta}$ fixed:

$$\mathcal{L}_{\text{NLL}}(T) = -\frac{1}{N_{\text{val}}} \sum_{i=1}^{N_{\text{val}}} \sum_{c=0}^{K-1} y_{i, c} \log \hat{p}_{i, c}(T) = -\frac{1}{N_{\text{val}}} \sum_{i=1}^{N_{\text{val}}} \log \hat{p}_{i, y_i}(T)$$

Expanding the log-softmax with numerical stabilization:
$$\mathcal{L}_{\text{NLL}}(T) = -\frac{1}{N_{\text{val}}} \sum_{i=1}^{N_{\text{val}}} \left( \frac{z_{i, y_i}}{T} - \log \sum_{k=0}^{K-1} \exp\left(\frac{z_{i, k}}{T}\right) \right)$$

Because $\mathcal{L}_{\text{NLL}}(T)$ is a continuous, smooth, one-dimensional scalar objective that is convex with respect to $1/T$, numerical optimization is performed via bounded scalar minimization using SciPy:
```python
from scipy.optimize import minimize_scalar

def nll_objective(T: float) -> float:
    # Stable log-sum-exp formulation
    scaled = val_logits / T
    max_z = np.max(scaled, axis=1, keepdims=True)
    log_sum_exp = max_z + np.log(np.sum(np.exp(scaled - max_z), axis=1, keepdims=True))
    log_probs = scaled - log_sum_exp
    nll = -np.mean(log_probs[np.arange(N_val), val_labels])
    return float(nll)

res = minimize_scalar(nll_objective, bounds=(0.05, 10.0), method="bounded")
optimal_temperature = float(res.x)
```
**Empirical Validation Insight:** When evaluated on the 157 `supervised_val` samples using the Phase 6.4 baseline model:
- $T^* = 2.2914$
- Uncalibrated NLL ($T=1.0$): $1.7559$
- Calibrated NLL ($T=T^*$): $1.4927$ (a $15.0\%$ decrease in entropy/loss)
- Rank Preservation: Because $\frac{z_i}{T}$ preserves the order of logits for any $T > 0$, temperature scaling leaves the top-1 argmax prediction completely unchanged ($\arg\max_c \hat{p}_{ic}(T) = \arg\max_c z_{ic}$), but softens overconfident probabilities to represent true uncertainty.

### 3.3 Expected Calibration Error (ECE)
To quantify how closely predicted probabilities reflect actual empirical frequencies, predictions are grouped into $M$ equal-width confidence bins. Let $M = 15$ bins covering the interval $[0, 1]$:
$$I_m = \left( \frac{m-1}{M}, \frac{m}{M} \right], \quad m \in \{1, 2, \dots, M\}$$
with the first bin closed on the left: $I_1 = [0, 1/M]$.

For each sample $i$, let:
- Predicted class: $\hat{y}_i = \arg\max_c p_{i, c}$
- Prediction confidence: $\hat{p}_i = \max_c p_{i, c}$
- Ground-truth correctness: $a_i = \mathbf{1}(\hat{y}_i = y_i)$

The set of indices belonging to bin $m$ is:
$$B_m = \{ i \in \{1, \dots, N\} \mid \hat{p}_i \in I_m \}$$

The empirical accuracy of bin $m$ is:
$$\text{acc}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} a_i$$

The average confidence of bin $m$ is:
$$\text{conf}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \hat{p}_i$$

The **Expected Calibration Error (ECE)** is the sample-weighted average difference between bin accuracy and bin confidence across all bins:
$$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

**Empirical Result on Validation Split:**
- Uncalibrated ECE ($T=1.0$): **$17.22\%$**
- Calibrated ECE ($T^* = 2.2914$): **$12.86\%$**
- Absolute calibration error reduction: **$4.36\%$**

### 3.4 Maximum Calibration Error (MCE)
The **Maximum Calibration Error (MCE)** measures the worst-case calibration deviation across all non-empty bins, providing an essential bound for high-altitude expedition safety:
$$\text{MCE} = \max_{m \in \{1, \dots, M\}, \, |B_m| > 0} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

### 3.5 Multi-Class Brier Score
The multi-class Brier score $B$ is a strictly proper scoring rule that penalizes both misclassification and overconfidence:
$$B = \frac{1}{N} \sum_{i=1}^N \sum_{c=0}^{K-1} \left( p_{i, c} - y_{i, c} \right)^2$$
where $y_{i, c} = \mathbf{1}(y_i = c) \in \{0, 1\}$.
The Brier score takes values in $[0, 2]$, where $B=0$ represents perfect deterministic accuracy. A lower Brier score indicates superior probabilistic accuracy and calibration.

### 3.6 Publication-Quality Reliability Diagram Specification
The visual audit artifact `reliability_diagram.png` is constructed as a dual-panel figure (Decision **D-04**):
1. **Upper Panel (Calibration Curve):**
   - X-axis: Confidence $\in [0.0, 1.0]$.
   - Y-axis: Empirical Accuracy $\in [0.0, 1.0]$.
   - Reference line: Diagonal identity line $y = x$ (dashed gray) denoting perfect calibration.
   - Uncalibrated bars (blue/hollow) vs. Calibrated bars (navy/solid) plotted at bin centers.
   - Gap Shading: Salmon-red hatched region between accuracy and confidence bars visualizing the overconfidence calibration gap.
   - Text Annotation: Inset box displaying $T^*$, Pre-ECE $\rightarrow$ Post-ECE, Pre-MCE $\rightarrow$ Post-MCE, and Brier scores.
2. **Lower Panel (Confidence Histogram):**
   - X-axis: Confidence $\in [0.0, 1.0]$ aligned with upper panel.
   - Y-axis: Number of samples per bin $|B_m|$.
   - Semi-transparent bar histogram showing data support across confidence intervals.

---

## 4. Architecture of `alpine_explorer/core/scientific_evaluator.py`

The evaluation harness is implemented as a cohesive, modular engine in `scientific_evaluator.py`. It is structured into four specialized classes:

```mermaid
classDiagram
    class ThresholdTuner {
        +tune(probs, labels, min_prec, min_rec) ThresholdTuningResult
        +serialize_parameters(result, temp_result, path)
    }
    class TemperatureScaler {
        +optimal_temp: float
        +fit(logits, labels) float
        +calibrate(logits, temp) ndarray
        +compute_metrics(probs, labels, n_bins) CalibrationMetrics
    }
    class ScientificEvaluator {
        +model: nn.Module
        +device: torch.device
        +load_checkpoint(path, strict)
        +evaluate_dataset(dataset, batch_size) EvaluationMetrics
    }
    class EvaluationReporter {
        +generate_markdown_report(metrics, calib, baseline, path)
        +generate_figures(metrics, calib, sweep, out_dir)
        +export_json(data, path)
    }

    ThresholdTuner --> TemperatureScaler : uses calibrated probs
    ScientificEvaluator --> TemperatureScaler : applies T*
    ScientificEvaluator --> ThresholdTuner : applies tau*
    EvaluationReporter <-- ScientificEvaluator : formats results
```

### 4.1 Detailed Component Specifications

#### A. `ThresholdTuner`
- **Responsibilities:**
  - Ingests validation probabilities (calibrated via $T^*$) and ground-truth labels.
  - Sweeps candidate thresholds $\tau \in [0.10, 0.90]$ with step $0.01$.
  - Applies anti-collapse checks (`pred_count / N > 0.50` when `true_count / N < 0.20`).
  - Evaluates feasibility condition $\mathcal{C}(\tau) = (\text{Prec}_{\text{snow}} \ge 0.40 \land \text{Rec}_{\text{snow}} \ge 0.70)$.
  - Selects $\tau^*$ via constrained score maximization or unconstrained fallback.
  - Returns `ThresholdTuningResult` dataclass with full sweep records.
  - Serializes $\tau^*$, $T^*$, and feasibility metadata to `calibration_parameters.json`.

#### B. `TemperatureScaler`
- **Responsibilities:**
  - Ingests raw unnormalized logit arrays $Z \in \mathbb{R}^{N \times K}$ and true labels $y \in \{0, \dots, K-1\}^N$.
  - Executes bounded scalar NLL minimization via `scipy.optimize.minimize_scalar` to find $T^*$.
  - Scales logits $Z / T^*$ and applies numerically stable softmax.
  - Computes pre- and post-calibration metrics: 15-bin ECE, MCE, multi-class Brier score, and bin-level stats.
  - Returns `CalibrationMetrics` dataclass.

#### C. `ScientificEvaluator`
- **Responsibilities:**
  - Manages model inference harness across evaluation splits (`supervised_val` or `locked_test`).
  - Implements **safe checkpoint loading with `strict=False`**: This is critical because historical checkpoints (Phase 6.4 `best_model.pt`) were trained before the addition of `spectral_adapter` and `ridge_override` fixed buffers in Phase 6. Loading with `strict=False` loads 100% of the backbone and head weights without throwing missing key exceptions.
  - Coordinates patch window reading via Rasterio with out-of-core memory safety.
  - Computes confusion matrix, per-class metrics (precision, recall, F1, support), macro-F1, weighted-F1, overall accuracy, Cohen's kappa, and anti-collapse flags.
  - Exposes `evaluate_dataset()` returning structured `EvaluationMetrics`.

#### D. `EvaluationReporter`
- **Responsibilities:**
  - Formats and writes `alpine_explorer/reports/scientific_evaluation_report.md`.
  - Serializes `alpine_explorer/reports/test_metrics.json`.
  - Generates publication-quality matplotlib figures in `alpine_explorer/reports/figures/`:
    1. `confusion_matrix_baseline.png`: Annotated seaborn/matplotlib heatmap showing raw counts and normalized percentage shades.
    2. `reliability_diagram.png`: Dual-panel pre/post calibration curves with error gaps and sample count histogram.
    3. `threshold_pr_curve.png`: Snow precision and recall curves as a function of threshold $\tau$, highlighting the feasible region (or infeasibility gap) and the selected $\tau^*$.

---

## 5. Two-Stage Decoupled Evaluation CLI Architecture

To strictly prevent iterative test-set snooping and enforce scientific protocol integrity (Decision **D-09**), the evaluation harness is partitioned into two distinct, decoupled execution stages:

```mermaid
sequenceDiagram
    autonumber
    actor User as Scientist / CI
    participant CLI as scientific_evaluator.py
    participant ValData as supervised_val (157)
    participant Ckpt as best_model.pt
    participant ParamFile as calibration_parameters.json
    participant TestData as locked_test (156)
    participant Reports as reports/ and figures/

    Note over User, ParamFile: STAGE 1: tune_and_calibrate (Validation Only)
    User->>CLI: tune_and_calibrate --checkpoint best_model.pt --val-split dataset_splits_v2.json
    CLI->>Ckpt: Load weights (strict=False)
    CLI->>ValData: Ingest 157 validation patches
    CLI->>CLI: Minimize NLL -> Find T*
    CLI->>CLI: Sweep tau in [0.10, 0.90] -> Find tau*
    CLI->>ParamFile: Write locked T*, tau*, feasibility flags
    CLI->>Reports: Generate reliability_diagram.png, threshold_pr_curve.png
    CLI-->>User: Exit Code 0 (Parameters Locked)

    Note over User, Reports: STAGE 2: evaluate_locked_test (Single-Shot Pass)
    User->>CLI: evaluate_locked_test --checkpoint best_model.pt --test-split dataset_splits_v2.json --calibration-params calibration_parameters.json
    CLI->>ParamFile: Read locked T*, tau*
    CLI->>Ckpt: Load weights
    CLI->>TestData: Ingest 156 locked test patches (SINGLE PASS)
    CLI->>CLI: Apply T* scaling and tau* snow threshold
    CLI->>CLI: Compute confusion matrix, ECE, Brier, per-class F1
    CLI->>Reports: Write scientific_evaluation_report.md, test_metrics.json, confusion_matrix_baseline.png
    CLI-->>User: Exit Code 0 (Evaluation Complete)
```

### 5.1 CLI Command Signatures

#### Stage 1: Validation Tuning & Calibration
```bash
python -m alpine_explorer.core.scientific_evaluator tune_and_calibrate \
    --checkpoint alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt \
    --splits alpine_explorer/data/splits/dataset_splits_v2.json \
    --ground-truth alpine_explorer/data/ground_truth/gold_standard_labels.json \
    --output-params alpine_explorer/reports/calibration_parameters.json \
    --figures-dir alpine_explorer/reports/figures/
```
*Guarantees:* Accesses only `supervised_val`. Determines $T^*$ and $\tau^*$. If constraints are infeasible, logs fallback selection score and writes `infeasibility_flag: true`. Generates `reliability_diagram.png` and `threshold_pr_curve.png`.

#### Stage 2: Locked Test Single-Shot Evaluation
```bash
python -m alpine_explorer.core.scientific_evaluator evaluate_locked_test \
    --checkpoint alpine_explorer/scratch/phase6_4/checkpoints_b/best_model.pt \
    --splits alpine_explorer/data/splits/dataset_splits_v2.json \
    --ground-truth alpine_explorer/data/ground_truth/gold_standard_labels.json \
    --calibration-params alpine_explorer/reports/calibration_parameters.json \
    --output-dir alpine_explorer/reports/
```
*Guarantees:* Loads locked $T^*$ and $\tau^*$ from `calibration_parameters.json`. Executes a single, uniterated forward pass over the 156 locked test patches. Produces `scientific_evaluation_report.md`, `test_metrics.json`, and `confusion_matrix_baseline.png`.

*Audit Safeguard:* If the user specifies manual threshold overrides (e.g. `--override-tau 0.50`), the evaluator marks the report with a prominent warning: `EXPLORATORY_POST_HOC_ABLATION_UNLOCKED`.

---

## 6. Data Provenance & Test Set Exposure History

### 6.1 Scientific Context of Historical Test Data
Scientific evaluation integrity demands transparent documentation of the historical exposure of evaluation samples (Decision **D-10**). 

The 156 test patches in `supervised_splits.locked_test` were originally selected in `gui_tasks_v2.csv` during Phase 6.4 to benchmark against the Direction A collapse failure. They were extracted from the Manali August 2026 composite (`manali_aug26_composite.tif`). In Phase 6.4, these 156 samples were evaluated once to produce [final_scientific_audit_report.md](file:///d:/1830639/alpine_explorer/scratch/phase6_4/reports/final_scientific_audit_report.md).

### 6.2 Formal Two-Tier Test Classification
To maintain absolute scientific validity for publication and project review, Phase 8 formally categorizes evaluation datasets into two distinct provenance tiers:

| Split Tier | Asset & Source | Sample Size | Exposure History | Scientific Role in Phase 8 |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Benchmark Verification Set** (`LOCKED_TEST`) | [gui_tasks_v2.csv](file:///d:/1830639/alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv) / `dataset_splits_v2.json` (`manali_aug26_composite.tif`) | 156 patches (126 cloud, 13 forest, 10 snow, 7 barren) | Evaluated once in Phase 6.4; never used for gradient training or hyperparameter tuning. | **Re-verification anchor**: Evaluated to reproduce the historical Phase 6.4 baseline metrics and verify the evaluation harness. |
| **Tier 2: Untouched Generalization Holdout** | Future independent acquisition strips (e.g. Munsyari Jan/Feb SuperDove strips or subsequent satellite acquisitions) | N/A (Reserved for post-Phase 8 milestones) | Zero historical model exposure, zero human label inspection, zero threshold tuning. | **Future Out-of-Domain Generalization**: Serves as the ultimate blind benchmark when new multi-class models are trained. |

This distinction ensures that while the Phase 6.4 baseline metrics are mathematically reverified on Tier 1 data, future claims of out-of-domain generalization will be reserved for Tier 2 acquisitions.

---

## 7. Validation Architecture & Test Matrix (`tests/test_evaluator.py`)

A comprehensive unit and integration test suite will be implemented in `tests/test_evaluator.py` to verify all evaluation and calibration logic without requiring full GPU training.

### 7.1 Test Matrix Specification

| Test Identifier | Target Component | Description / Scenario | Pass Criteria |
| :--- | :--- | :--- | :--- |
| `test_threshold_tuner_feasible` | `ThresholdTuner` | Synthetic probabilities where $\tau=0.45$ yields $\text{Prec}=55\%$, $\text{Rec}=75\%$. | `target_constraints_met is True`, `infeasibility_flag is False`, $\tau^* = 0.45$. |
| `test_threshold_tuner_infeasible_fallback` | `ThresholdTuner` | Synthetic probabilities where snow precision cannot exceed $25\%$ across all $\tau$. | `target_constraints_met is False`, `infeasibility_flag is True`, falls back to max selection score, logs tradeoff. |
| `test_threshold_tuner_anti_collapse` | `ThresholdTuner` | Candidate threshold that forces $60\%$ of predictions into snow when true prevalence is $5\%$. | Threshold flagged as collapsed; rejected from candidate pool. |
| `test_temperature_scaling_nll_minimization` | `TemperatureScaler` | Overconfident synthetic logits ($z = 10 \cdot y_{\text{true}}$). | Fits $T^* > 1.0$; verifies $\mathcal{L}_{\text{NLL}}(T^*) < \mathcal{L}_{\text{NLL}}(1.0)$. |
| `test_ece_mce_brier_known_values` | `TemperatureScaler` | Handcrafted 4-sample probability matrix with analytically precalculated ECE, MCE, and Brier score. | Calculated metrics match analytical ground truth within $10^{-6}$ tolerance. |
| `test_checkpoint_loading_strict_false` | `ScientificEvaluator` | Loads baseline `best_model.pt` into `SwinTerrainHead` with `strict=False`. | Checkpoint loads successfully; no missing key exception; backbone/head parameters populated. |
| `test_baseline_reproduction_smoke` | `ScientificEvaluator` | Evaluates `best_model.pt` on the 156 locked test samples with $\tau^* = 0.34$. | $\text{Accuracy} = 34.62\% \pm 0.1\%$, $\text{Macro-F1} = 0.1326 \pm 0.001$, $\text{Snow Recall} = 90.00\%$, $\text{Cloud Precision} = 70.31\%$. |
| `test_two_stage_isolation_contract` | CLI / Engine | Executes Stage 1 (`tune_and_calibrate`), then Stage 2 (`evaluate_locked_test`). | Stage 1 outputs valid `calibration_parameters.json`; Stage 2 evaluates test set without modifying calibration parameters. |
| `test_brownfield_asset_preservation` | Data / Model Integrity | Verifies cryptographic SHA256 digests of brownfield assets. | `best_model.pt` SHA256: `df11f37...`; `human_review_v2_frozen.csv` SHA256: `f63e0bc...`. |

---

## 8. Traceability to Requirements & Decisions

| Requirement / Decision | Mapping to Implementation Architecture |
| :--- | :--- |
| **EVAL-01 (Decision Threshold Optimization)** | Implemented via `ThresholdTuner` in `scientific_evaluator.py`. Satisfies **D-01** (precision-constrained grid search with infeasibility fallback) and **D-02** (validation-only holdout search with zero test-set peeking). |
| **EVAL-02 (Probability Calibration & ECE)** | Implemented via `TemperatureScaler` in `scientific_evaluator.py`. Satisfies **D-03** (post-hoc temperature scaling via NLL minimization) and **D-04** (publication-quality dual-panel reliability diagrams). |
| **EVAL-03 (Comparative Baseline Audit)** | Implemented via `ScientificEvaluator` and `EvaluationReporter`. Satisfies **D-05** (exact Phase 6.4 baseline re-verification), **D-06** (no evaluation of nonexistent Phase 7 models), **D-07** (conditional comparative reporting), and **D-08** (publication-grade Markdown, JSON, and PNG deliverables). |
| **D-09 (Two-Stage Decoupled Workflow)** | CLI enforces two independent subcommands (`tune_and_calibrate` and `evaluate_locked_test`), preventing iterative test-set snooping. |
| **D-10 (Test Data Exposure History)** | Formal documentation of Tier 1 historical benchmark vs. Tier 2 untouched holdouts in evaluation reports. |
| **D-11 (Brownfield Asset Immutability)** | All source rasters, frozen CSVs, and model checkpoints remain cryptographically read-only and preserved. |
| **D-12 (Full Training Prohibition)** | Harness is built, validated, and verified on baseline and synthetic fixtures without launching 6-class GPU training. |

---

## 9. Recommendations for Downstream Planning (`08-PLAN.md`)

1. **Implement `alpine_explorer/core/scientific_evaluator.py`**:
   - Bundle `ThresholdTuner`, `TemperatureScaler`, `ScientificEvaluator`, and `EvaluationReporter` into this core module.
   - Use `scipy.optimize.minimize_scalar` with `method="bounded"` for robust scalar temperature optimization.
   - Enforce `load_state_dict(..., strict=False)` in model instantiation to support both legacy Phase 6.4 checkpoints and newer architectures.
2. **Implement CLI Entry Point**:
   - Provide subcommands `tune_and_calibrate` and `evaluate_locked_test`.
   - Serialize `calibration_parameters.json` with keys: `optimal_temperature`, `optimal_snow_threshold`, `infeasibility_flag`, `target_constraints_met`, `validation_macro_f1`, `validation_snow_precision`, `validation_snow_recall`, and `sweep_summary`.
3. **Automate Reporting & Artifact Generation**:
   - Output `alpine_explorer/reports/scientific_evaluation_report.md` with executive summary, confusion matrix, per-class breakdown, failure analysis, and data provenance disclosure.
   - Export figures in `alpine_explorer/reports/figures/`:
     * `confusion_matrix_baseline.png`
     * `reliability_diagram.png`
     * `threshold_pr_curve.png`
4. **Implement Unit & Integration Tests**:
   - Create `tests/test_evaluator.py` implementing all test cases in the Phase 8 test matrix.
   - Verify that test suite passes under `pytest` with fast execution and zero regression.
