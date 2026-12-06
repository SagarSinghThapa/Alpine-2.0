from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from alpine_explorer.models.suitability_schemas import (
    InconsistentAHPMatrixError,
    TravelerProfile,
)


class AHPEngine:
    """
    Analytic Hierarchy Process Engine with exact principal eigenvector calculation,
    Saaty Consistency Ratio (CR) validation gate, traveler profiles, auto-repair,
    and analytical sensitivity gradients.
    """

    CRITERIA_NAMES: List[str] = ["terrain", "weather", "road", "climate"]
    RANDOM_INDEX_4: float = 0.90  # Saaty Random Index for n=4

    PRECALIBRATED_MATRICES: Dict[TravelerProfile, np.ndarray] = {
        TravelerProfile.CASUAL_TOURIST: np.array(
            [
                [1.0, 1.0 / 3.0, 1.0 / 4.0, 3.0],
                [3.0, 1.0, 1.0 / 2.0, 5.0],
                [4.0, 2.0, 1.0, 7.0],
                [1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0, 1.0],
            ],
            dtype=float,
        ),
        TravelerProfile.HIGH_ALTITUDE_TREKKER: np.array(
            [
                [1.0, 1.0, 4.0, 3.0],
                [1.0, 1.0, 3.0, 2.0],
                [1.0 / 4.0, 1.0 / 3.0, 1.0, 1.0 / 2.0],
                [1.0 / 3.0, 1.0 / 2.0, 2.0, 1.0],
            ],
            dtype=float,
        ),
        TravelerProfile.EMERGENCY_TRANSPORT: np.array(
            [
                [1.0, 1.0 / 2.0, 1.0 / 4.0, 3.0],
                [2.0, 1.0, 1.0 / 2.0, 5.0],
                [4.0, 2.0, 1.0, 8.0],
                [1.0 / 3.0, 1.0 / 5.0, 1.0 / 8.0, 1.0],
            ],
            dtype=float,
        ),
    }

    def __init__(
        self,
        profile: Union[TravelerProfile, str, Any] = TravelerProfile.CASUAL_TOURIST,
        custom_matrix: Optional[np.ndarray] = None,
        enforce_consistency: bool = True,
        logger: Any = None,
    ):
        # Support legacy caller convention: AHPEngine(logger)
        if hasattr(profile, "log"):
            logger = profile
            profile = TravelerProfile.CASUAL_TOURIST

        if isinstance(profile, str):
            profile = TravelerProfile(profile)

        self.profile = profile
        self.logger = logger

        if profile == TravelerProfile.CUSTOM:
            if custom_matrix is None:
                raise ValueError("custom_matrix must be provided when profile is CUSTOM")
            matrix_arr = np.asarray(custom_matrix, dtype=float)
            if matrix_arr.shape != (4, 4):
                raise ValueError(f"custom_matrix must have shape (4, 4), got {matrix_arr.shape}")
            self.matrix = matrix_arr.copy()
        else:
            if profile not in self.PRECALIBRATED_MATRICES:
                raise ValueError(f"Unknown traveler profile: {profile}")
            self.matrix = self.PRECALIBRATED_MATRICES[profile].copy()

        self.lambda_max, self.weights = self._solve_eigenvector(self.matrix)
        self.ci = (self.lambda_max - 4.0) / 3.0
        self.cr = self.ci / self.RANDOM_INDEX_4

        if self.logger and hasattr(self.logger, "log"):
            self.logger.log(
                "AHP",
                "Eigenvector Computed",
                f"Terrain:{self.weights[0]:.2f}, Weather:{self.weights[1]:.2f}, Road:{self.weights[2]:.2f}, Climate:{self.weights[3]:.2f}",
                "🧮",
            )
            self.logger.log(
                "AHP",
                "Consistency Check",
                f"CR = {self.cr:.3f} (< 0.10 valid)",
                "⚖️",
            )

        # Enforce pre-flight consistency validation gate (Decision D-06)
        if enforce_consistency and self.cr >= 0.10:
            raise InconsistentAHPMatrixError(
                f"Matrix Consistency Ratio CR={self.cr:.4f} exceeds Saaty consistency limit 0.10"
            )

    @staticmethod
    def _solve_eigenvector(A: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Computes exact dominant eigenvalue lambda_max and normalized principal eigenvector w
        via numpy.linalg.eig, strictly discarding complex residual artifacts.
        """
        vals, vecs = np.linalg.eig(A)
        real_vals = np.real(vals)
        max_idx = int(np.argmax(real_vals))
        lambda_max = float(real_vals[max_idx])

        raw_vec = np.real(vecs[:, max_idx])
        if np.any(raw_vec < 0):
            raw_vec = -raw_vec
        raw_vec = np.abs(raw_vec)

        weights = raw_vec / np.sum(raw_vec)
        return lambda_max, weights

    def validate_consistency(self) -> bool:
        """Returns True if Consistency Ratio satisfies Saaty consistency limit (CR < 0.10)."""
        return bool(self.cr < 0.10)

    @classmethod
    def auto_repair_matrix(
        cls, matrix: np.ndarray, max_iterations: int = 25, tolerance: float = 0.10
    ) -> np.ndarray:
        """
        Saaty directional perturbation auto-repair: iteratively identifies
        argmax_{i!=j} |a_ij - w_i / w_j| and updates reciprocal elements until CR < tolerance.
        """
        A = np.asarray(matrix, dtype=float).copy()
        if A.shape != (4, 4):
            raise ValueError(f"Matrix must have shape (4, 4), got {A.shape}")

        for _ in range(max_iterations):
            l_max, w = cls._solve_eigenvector(A)
            ci = (l_max - 4.0) / 3.0
            cr = ci / cls.RANDOM_INDEX_4

            if cr < tolerance:
                return A

            R = np.outer(w, 1.0 / w)
            diff = np.abs(A - R)
            np.fill_diagonal(diff, 0.0)

            i_star, j_star = np.unravel_index(np.argmax(diff), diff.shape)
            A[i_star, j_star] = w[i_star] / w[j_star]
            A[j_star, i_star] = w[j_star] / w[i_star]

        # Post-loop final check
        l_max, w = cls._solve_eigenvector(A)
        ci = (l_max - 4.0) / 3.0
        cr = ci / cls.RANDOM_INDEX_4
        if cr < tolerance:
            return A

        raise InconsistentAHPMatrixError(
            f"Auto-repair failed to achieve CR < {tolerance} within {max_iterations} iterations (final CR={cr:.4f})"
        )

    def auto_repair(self, max_iterations: int = 25, tolerance: float = 0.10) -> np.ndarray:
        """Repairs instance matrix in-place and recomputes weights and consistency metrics."""
        self.matrix = self.auto_repair_matrix(
            self.matrix, max_iterations=max_iterations, tolerance=tolerance
        )
        self.lambda_max, self.weights = self._solve_eigenvector(self.matrix)
        self.ci = (self.lambda_max - 4.0) / 3.0
        self.cr = self.ci / self.RANDOM_INDEX_4
        return self.matrix

    def calculate_sensitivity_gradients(
        self, sub_scores: Union[np.ndarray, List[float]]
    ) -> Dict[str, float]:
        """
        Computes analytical simplex-constrained partial derivatives:
        dS / dw_i = (s_i - S_raw) / (1.0 - w_i)
        """
        s = np.asarray(sub_scores, dtype=float)
        if s.shape != (4,):
            raise ValueError(f"sub_scores must have length 4, got {s.shape}")

        s_raw = float(np.dot(self.weights, s))
        grads = (s - s_raw) / (1.0 - self.weights)
        return {name: round(float(grad), 4) for name, grad in zip(self.CRITERIA_NAMES, grads)}

    def calculate_tipping_margins(
        self, raw_score: float, sub_scores: Union[np.ndarray, List[float]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Computes required weight shifts Delta w_i^tip to alter categorical verdict to
        SAFE (70.0) or HAZARDOUS (40.0). Feasibility is checked on [0.01, 0.99].
        """
        s = np.asarray(sub_scores, dtype=float)
        if s.shape != (4,):
            raise ValueError(f"sub_scores must have length 4, got {s.shape}")

        margins: Dict[str, Dict[str, float]] = {
            "to_safe": {},
            "to_caution": {},
            "to_hazardous": {},
        }

        def _calc_delta(target: float, i: int) -> float:
            denom = s[i] - raw_score
            if abs(denom) < 1e-6:
                return float("inf")
            delta = (target - raw_score) * (1.0 - self.weights[i]) / denom
            new_w = self.weights[i] + delta
            if 0.01 <= new_w <= 0.99:
                return round(float(delta), 4)
            return float("inf")

        for i, name in enumerate(self.CRITERIA_NAMES):
            margins["to_safe"][name] = _calc_delta(70.0, i)
            margins["to_hazardous"][name] = _calc_delta(40.0, i)

            if raw_score >= 70.0:
                margins["to_caution"][name] = _calc_delta(70.0, i)
            elif raw_score <= 40.0:
                margins["to_caution"][name] = _calc_delta(40.0, i)
            else:
                margins["to_caution"][name] = 0.0

        return margins

    # ── Backward-Compatible Legacy Scoring Adapters for app.py ──
    def compute_score(self, p: Dict[str, Any], cloud_mask: Optional[np.ndarray] = None, max_cloud_fraction: float = 0.70) -> Dict[str, Any]:
        """Backward-compatible adapter for legacy callers in app.py and tests."""
        cloud_pct = p.get("cloud", 0.0)
        if cloud_mask is not None:
            cloud_pct = float(np.sum(cloud_mask)) / float(cloud_mask.size)

        if cloud_pct > max_cloud_fraction:
            if self.logger and hasattr(self.logger, "log"):
                self.logger.log(
                    "AHP",
                    "Gating Triggered",
                    f"Cloud fraction {cloud_pct*100:.1f}% > {max_cloud_fraction*100:.0f}% → DATA_INSUFFICIENT",
                    "☁️",
                )
            return {
                "final_score": 0.0,
                "verdict": "DATA_INSUFFICIENT",
                "cloud_fraction": cloud_pct,
                "sub_scores": {"Safety": 0, "Weather": 0, "Accessibility": 0, "Scenic": 0},
                "sub_reasons": {
                    "Safety": [f"Cloud cover {cloud_pct*100:.1f}% exceeds limit ({max_cloud_fraction*100:.0f}%)"],
                    "Weather": ["Heavy cloud obscuration"],
                    "Accessibility": ["Visibility severely restricted"],
                    "Scenic": ["Views completely blocked"],
                },
                "weights": self.weights,
                "consistency_ratio": self.cr,
            }

        s_score, s_reasons = self._legacy_score_safety(p)
        w_score, w_reasons = self._legacy_score_weather(p)
        a_score, a_reasons = self._legacy_score_accessibility(p)
        sc_score, sc_reasons = self._legacy_score_scenic(p)

        sub_scores = [s_score, w_score, a_score, sc_score]
        final_score = float(np.dot(self.weights, sub_scores))
        verdict = "SAFE" if final_score >= 70 else ("CAUTION" if final_score >= 40 else "HAZARDOUS")

        if self.logger and hasattr(self.logger, "log"):
            self.logger.log("AHP", "Scoring Complete", f"Final Score: {final_score:.1f} → {verdict}", "🎯")

        return {
            "final_score": final_score,
            "verdict": verdict,
            "cloud_fraction": cloud_pct,
            "sub_scores": {"Safety": s_score, "Weather": w_score, "Accessibility": a_score, "Scenic": sc_score},
            "sub_reasons": {"Safety": s_reasons, "Weather": w_reasons, "Accessibility": a_reasons, "Scenic": sc_reasons},
            "weights": self.weights,
            "consistency_ratio": self.cr,
        }

    def _legacy_score_safety(self, p: Dict[str, Any]) -> Tuple[float, List[str]]:
        score = 80.0
        reasons = []
        if p.get("snow_ice", 0) > 0.40:
            score -= 70.0
            reasons.append(f"Snow {p['snow_ice']*100:.0f}% > 40% → -70 (Severe ice risk)")
        elif p.get("snow_ice", 0) > 0.20:
            score -= 40.0
            reasons.append(f"Snow {p['snow_ice']*100:.0f}% > 20% → -40 (Moderate ice risk)")

        if p.get("water", 0) > 0.25:
            score -= 35.0
            reasons.append(f"Water {p['water']*100:.0f}% > 25% → -35 (High flood risk)")

        if p.get("barren", 0) > 0.40:
            score -= 25.0
            reasons.append(f"Barren {p['barren']*100:.0f}% > 40% → -25 (Rockfall risk)")

        if p.get("forest", 0) > 0.30:
            score += 10.0
            reasons.append(f"Forest {p['forest']*100:.0f}% > 30% → +10 (Stable terrain)")

        if p.get("cloud", 0) > 0.30:
            score -= 15.0
            reasons.append(f"Cloud {p['cloud']*100:.0f}% > 30% → -15 (Low visibility)")

        return max(0.0, min(100.0, score)), reasons

    def _legacy_score_weather(self, p: Dict[str, Any]) -> Tuple[float, List[str]]:
        score = 70.0
        reasons = []
        if 0.40 <= p.get("forest", 0) <= 0.70:
            score = 90.0
            reasons.append(f"Forest {p['forest']*100:.0f}% in 40-70% → Optimal microclimate (Score=90)")

        if p.get("snow_ice", 0) > 0.40:
            score = min(score, 25.0)
            reasons.append(f"Snow {p['snow_ice']*100:.0f}% > 40% → Cap at 25 (Harsh cold)")

        if p.get("water", 0) > 0.25:
            score -= 20.0
            reasons.append(f"Water {p['water']*100:.0f}% > 25% → -20 (Heavy rain)")

        if p.get("cloud", 0) > 0.25:
            score -= 25.0
            reasons.append(f"Cloud {p['cloud']*100:.0f}% > 25% → -25 (Overcast / rain likely)")
        elif p.get("cloud", 0) > 0.15:
            score -= 10.0
            reasons.append(f"Cloud {p['cloud']*100:.0f}% > 15% → -10 (Partly cloudy)")

        return max(0.0, min(100.0, score)), reasons

    def _legacy_score_accessibility(self, p: Dict[str, Any]) -> Tuple[float, List[str]]:
        score = 75.0
        reasons = []
        if p.get("snow_ice", 0) > 0.30:
            score -= 50.0
            reasons.append(f"Snow {p['snow_ice']*100:.0f}% > 30% → -50 (Road blockages)")

        if p.get("urban", 0) > 0.15:
            score += 15.0
            reasons.append(f"Urban {p['urban']*100:.0f}% > 15% → +15 (Good infrastructure)")

        if p.get("water", 0) > 0.20:
            score -= 20.0
            reasons.append(f"Water {p['water']*100:.0f}% > 20% → -20 (Washed trails)")

        if p.get("forest", 0) > 0.55:
            score -= 10.0
            reasons.append(f"Forest {p['forest']*100:.0f}% > 55% → -10 (Dense access limits)")

        if p.get("cloud", 0) > 0.35:
            score -= 10.0
            reasons.append(f"Cloud {p['cloud']*100:.0f}% > 35% → -10 (Fog / low visibility on roads)")

        return max(0.0, min(100.0, score)), reasons

    def _legacy_score_scenic(self, p: Dict[str, Any]) -> Tuple[float, List[str]]:
        score = 50.0
        reasons = []
        if 0.30 <= p.get("forest", 0) <= 0.60:
            score += 35.0
            reasons.append(f"Forest {p['forest']*100:.0f}% (30-60%) → +35 (Lush greenery)")

        if 0.05 <= p.get("snow_ice", 0) <= 0.30:
            score += 20.0
            reasons.append(f"Snow {p['snow_ice']*100:.0f}% (5-30%) → +20 (Snowy peaks)")

        if 0.05 <= p.get("water", 0) <= 0.20:
            score += 15.0
            reasons.append(f"Water {p['water']*100:.0f}% (5-20%) → +15 (Rivers)")

        if p.get("barren", 0) > 0.35:
            score -= 20.0
            reasons.append(f"Barren {p['barren']*100:.0f}% > 35% → -20 (Desolate)")

        if p.get("cloud", 0) > 0.30:
            score -= 30.0
            reasons.append(f"Cloud {p['cloud']*100:.0f}% > 30% → -30 (Views obscured)")
        elif p.get("cloud", 0) > 0.15:
            score -= 10.0
            reasons.append(f"Cloud {p['cloud']*100:.0f}% > 15% → -10 (Partial view obstruction)")

        return max(0.0, min(100.0, score)), reasons
