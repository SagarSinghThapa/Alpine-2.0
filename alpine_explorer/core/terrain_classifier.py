"""
Terrain Classifier — Swin Transformer with Snow-Cloud Disambiguation.

Backward-compatible facade module re-exporting modular components from
`alpine_explorer.core.models`:
- MultispectralSwinTerrainClassifier (ARCH-01, ARCH-02, ARCH-03)
- MultispectralInputAdapter (ARCH-01)
- SobelEdgeDetector, MorphologicalRidgeOverride (ARCH-02)
- DEMPatchEncoder, TemporalEmbedding, ElevationAwareGate (ARCH-02)
- SwinTerrainHead: Facade wrapper with return_logits=True default (ARCH-03)
- TerrainClassifier: Modular inference pipeline preserving legacy interfaces.
"""

from __future__ import annotations

import logging
import math
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Try importing configuration constants
try:
    from alpine_explorer.config import (
        TERRAIN_CLASSES,
        NUM_CLASSES,
        HILL_STATIONS,
        FINAL_SNOW_THRESHOLD,
        BRIGHTNESS_THRESHOLD,
        NDVI_THRESHOLD,
        ELEVATION_PRIOR_WEIGHT,
        WINTER_MONTHS,
        SUMMER_MONTHS,
        SEASONAL_SNOW_PRIOR,
    )
except ImportError:
    from config import (
        TERRAIN_CLASSES,
        NUM_CLASSES,
        HILL_STATIONS,
        FINAL_SNOW_THRESHOLD,
        BRIGHTNESS_THRESHOLD,
        NDVI_THRESHOLD,
        ELEVATION_PRIOR_WEIGHT,
        WINTER_MONTHS,
        SUMMER_MONTHS,
        SEASONAL_SNOW_PRIOR,
    )

try:
    from transformers import AutoImageProcessor, logging as hf_logging
    hf_logging.set_verbosity_error()
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

# Re-export modular components for existing callers
from alpine_explorer.core.models.spectral_adapters import (
    MultispectralInputAdapter,
    reorder_superdove_to_canonical,
    SUPERDOVE_TO_CANONICAL_INDICES,
)
from alpine_explorer.core.models.ridge_detector import (
    SobelEdgeDetector,
    MorphologicalRidgeOverride,
)
from alpine_explorer.core.models.swin_multispectral import (
    MultispectralSwinTerrainClassifier,
    DEMPatchEncoder,
    TemporalEmbedding,
    ElevationAwareGate,
    DeterministicMockSwinModel,
    CLASS_NAMES,
    SNOW_IDX,
    CLOUD_IDX,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# SwinTerrainHead — Backward-Compatible Subclass Facade (ARCH-03)
# ═══════════════════════════════════════════════════════════════════════
class SwinTerrainHead(MultispectralSwinTerrainClassifier):
    """
    Backward-compatible facade subclassing MultispectralSwinTerrainClassifier.
    
    Provides full compatibility for legacy callers expecting SwinTerrainHead.
    Defaults to return_logits=True (ARCH-03 raw logits contract). Emits a
    DeprecationWarning if return_logits=False is passed.
    """
    def __init__(
        self,
        backbone_name: str = "microsoft/swin-tiny-patch4-window7-224",
        num_classes: int = NUM_CLASSES,
        num_months: int = 12,
        in_channels: int = 3,
        frozen_stages: int = 2,
        head_dim: int = 256,
        dropout_p: float = 0.3,
        gradient_checkpointing: bool = False,
        elevation_prior_weight: float = ELEVATION_PRIOR_WEIGHT,
    ) -> None:
        super().__init__(
            backbone_name=backbone_name,
            num_classes=num_classes,
            in_channels=in_channels,
            frozen_stages=frozen_stages,
            head_dim=head_dim,
            dropout_p=dropout_p,
            gradient_checkpointing=gradient_checkpointing,
            elevation_prior_weight=elevation_prior_weight,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        dem: Optional[torch.Tensor] = None,
        month: Optional[Union[int, torch.Tensor]] = None,
        snow_susceptibility: float = 1.0,
        return_logits: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        pixel_values:        (B, C, 224, 224) — satellite imagery (RGB or multispectral)
        dem:                 (B, 1, 224, 224) — DEM tile normalized to [0, 1], or None
        month:               int 1-12 or LongTensor (B,), or None
        snow_susceptibility: float 0-1 — station-specific snow likelihood
        return_logits:       bool — defaults to True (ARCH-03 raw logits contract)
        Returns:             (B, num_classes) logits or probabilities, elev_diag dict
        """
        if not return_logits:
            warnings.warn(
                "Passing return_logits=False is deprecated and violates ARCH-03 strict raw "
                "logits contract. Downstream losses will suffer numerical degradation. "
                "Use return_logits=True.",
                DeprecationWarning,
                stacklevel=2,
            )

        logits, diagnostics = super().forward(
            pixel_values=pixel_values,
            dem=dem,
            month=month,
            snow_susceptibility=snow_susceptibility,
        )

        elev_diag = diagnostics.get("elevation_prior", {})

        if return_logits:
            return logits, elev_diag
        return F.softmax(logits, dim=1), elev_diag


# ═══════════════════════════════════════════════════════════════════════
# Pixel-level Sobel helper for post-processing ridge detection
# ═══════════════════════════════════════════════════════════════════════
def compute_sobel_edges_numpy(img_arr: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Compute Sobel gradient magnitude on a numpy RGB image.

    Args:
        img_arr: (H, W, 3) uint8 numpy array
    Returns:
        sobel_mag: (H, W) float32 normalised gradient magnitude [0, 1]
        mean_mag: float — mean gradient magnitude
    """
    gray = np.mean(img_arr.astype(np.float32), axis=2) / 255.0
    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    from scipy.ndimage import convolve
    gx = convolve(gray, sx)
    gy = convolve(gray, sy)
    mag = np.sqrt(gx**2 + gy**2)
    mag_max = mag.max() + 1e-8
    sobel_mag = (mag / mag_max).astype(np.float32)
    return sobel_mag, float(sobel_mag.mean())


# ═══════════════════════════════════════════════════════════════════════
class ClassificationResult(dict):
    """
    A dictionary subclass that holds the final validated probabilities,
    but also attaches the raw neural network predictions for traceability.
    Guarantees 100% backward compatibility for legacy callers.
    """
    def __init__(self, final_probs, raw_probs=None, spectral_evidence=None):
        super().__init__(final_probs)
        self.raw_probs = raw_probs
        self.spectral_evidence = spectral_evidence


# ═══════════════════════════════════════════════════════════════════════
# TerrainClassifier — Inference wrapper with NDSI-enhanced pixel analysis
# ═══════════════════════════════════════════════════════════════════════
class TerrainClassifier:
    _cached_model = None
    _cached_processor = None

    def __init__(self, logger):
        self.logger = logger
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        
        if HAS_TRANSFORMERS:
            try:
                if TerrainClassifier._cached_model is None:
                    import os
                    checkpoint_path = "checkpoints/best_model.pt"
                    self.logger.log("VISION", "Model Load", f"Loading trained Swin-T backbone from {checkpoint_path}...", "🧠")
                    if not os.path.exists(checkpoint_path):
                        raise FileNotFoundError(f"Checkpoint missing: {checkpoint_path}")

                    model = MultispectralSwinTerrainClassifier().to(self.device)
                    checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=False)
                    model.eval()

                    TerrainClassifier._cached_model = model
                    TerrainClassifier._cached_processor = AutoImageProcessor.from_pretrained(
                        "microsoft/swin-tiny-patch4-window7-224",
                        use_fast=False
                    )
                self.model = TerrainClassifier._cached_model
                self.processor = TerrainClassifier._cached_processor
                self.logger.log("VISION", "Model Status", "Trained Swin-T v2 loaded and ready.", "✅")
            except Exception as e:
                self.logger.log("VISION", "Model Disabled", f"Failed to load trained checkpoint: {e}. Neural predictions are disabled.", "⚠️")
                self.model = None
                self.processor = None
        else:
            self.logger.log("VISION", "Model Error", "Transformers library not installed.", "❌")

    def classify(self, image, city_name, month, snow_score_map=None, brightness_map=None,
                 ndvi_map=None, cloud_mask=None, dem_map=None):
        """Classify terrain from a PIL image and optional spectral/DEM maps."""
        self.logger.log("VISION", "Inference Started",
                        f"Processing imagery for {city_name} (month={month})...", "⏱️")
        
        elevation = HILL_STATIONS.get(city_name, {}).get("elevation", 0)
        snow_susceptibility = HILL_STATIONS.get(city_name, {}).get("snow_susceptibility", 0.5)
        self.logger.log("VISION", "Context",
                        f"Station elevation: {elevation}m, "
                        f"snow_susceptibility: {snow_susceptibility}", "⛰️")

        # ── STEP 1: Run Swin-T with Snow Score + Temporal + Elevation context ──
        if self.model is None or self.processor is None:
            self.logger.log("VISION", "Neural Model Disabled", "Falling back to deterministic pipeline.", "⚠️")
            raw_probs = {c: round(1.0 / NUM_CLASSES, 3) for c in TERRAIN_CLASSES}
        else:
            try:
                torch.manual_seed(42)

                # Prepare 3-channel RGB via HF processor
                inputs = self.processor(images=image, return_tensors="pt")
                rgb_pixels = inputs.pixel_values.to(self.device)  # (1, 3, 224, 224)

                # ── Build DEM tensor ──
                MAX_ELEV = 6000.0
                if dem_map is not None:
                    dem_arr = np.clip(dem_map.astype(np.float32), 0.0, 1.0)
                else:
                    scalar = min(elevation / MAX_ELEV, 1.0)
                    dem_arr = np.full((224, 224), scalar, dtype=np.float32)
                dem_tensor = torch.tensor(dem_arr).unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, 224, 224)
                
                dem_gate_display = (
                    float(torch.sigmoid(self.model.dem_gate).item())
                    if hasattr(self.model, "dem_gate") else 0.0
                )
                self.logger.log("VISION", "DEM Input",
                                f"DEM mean={dem_arr.mean():.3f} "
                                f"({'tile' if dem_map is not None else 'scalar fallback'}), "
                                f"gate={dem_gate_display:.4f}",
                                "🏔️")

                with torch.no_grad():
                    logits, diagnostics = self.model(
                        rgb_pixels,
                        dem=dem_tensor,
                        month=month,
                        snow_susceptibility=snow_susceptibility,
                    )
                    probs_tensor = F.softmax(logits, dim=1)

                probs = probs_tensor[0].cpu().numpy()
                raw_probs = {cls: float(probs[i]) for i, cls in enumerate(TERRAIN_CLASSES)}
                elev_diag = diagnostics.get("elevation_prior", {})

                self.logger.log("VISION", "Swin-T Output",
                                f"Raw (Elev): {{{', '.join(f'{k}: {v:.3f}' for k, v in raw_probs.items())}}}",
                                "🤖")
                
                if elev_diag:
                    self.logger.log("VISION", "Elevation Prior",
                                    f"season={elev_diag.get('season', 'unknown')}, "
                                    f"snow_prior={elev_diag.get('snow_prior', 0):.2f}",
                                    "🏔️")

            except Exception as e:
                self.logger.log("VISION", "Inference Error",
                                f"Swin-T inference failed: {e}", "❌")
                raw_probs = {c: round(1.0 / NUM_CLASSES, 3) for c in TERRAIN_CLASSES}

        # ── STEP 2: Spectral Analysis (8-band compliant) ──
        width, height = image.size
        total_pixels = width * height
        img_arr = np.array(image, dtype=np.int32)

        snow_cnt, cloud_cnt, forest_cnt, water_cnt = 0, 0, 0, 0
        cloud_masked_cnt = 0

        if snow_score_map is not None:
            from PIL import Image as PILImage
            snow_score_resized = np.array(
                PILImage.fromarray(snow_score_map).resize((width, height), PILImage.Resampling.BILINEAR)
            )
        else:
            snow_score_resized = None

        if brightness_map is not None:
            from PIL import Image as PILImage
            brightness_resized = np.array(
                PILImage.fromarray(brightness_map).resize((width, height), PILImage.Resampling.BILINEAR)
            )
        else:
            brightness_resized = None

        if ndvi_map is not None:
            from PIL import Image as PILImage
            ndvi_resized = np.array(
                PILImage.fromarray(ndvi_map).resize((width, height), PILImage.Resampling.BILINEAR)
            )
            self.logger.log("VISION", "NDVI Context",
                            f"NDVI mean={ndvi_map.mean():.3f}, threshold={NDVI_THRESHOLD} -> "
                            f"{'vegetation detected' if ndvi_map.mean() > NDVI_THRESHOLD else 'low vegetation'}",
                            "🌿")
        else:
            ndvi_resized = None

        if cloud_mask is not None:
            from PIL import Image as PILImage
            cloud_mask_resized = np.array(
                PILImage.fromarray(cloud_mask).resize((width, height), PILImage.Resampling.NEAREST)
            )
            cloud_pct = cloud_mask_resized.sum() / cloud_mask_resized.size * 100
            self.logger.log("VISION", "Cloud Mask Applied",
                            f"Pre-processing: {cloud_pct:.1f}% pixels flagged as cloud/noise.", "☁️")
        else:
            cloud_mask_resized = None

        for y in range(height):
            for x in range(width):
                if cloud_mask_resized is not None and cloud_mask_resized[y, x] == 1:
                    cloud_cnt += 1
                    cloud_masked_cnt += 1
                    continue

                r, g, b = img_arr[y, x]
                pixel_snow_score = snow_score_resized[y, x] if snow_score_resized is not None else None
                pixel_brightness = brightness_resized[y, x] if brightness_resized is not None else (r+g+b)/(3.0*255.0)
                pixel_ndvi = ndvi_resized[y, x] if ndvi_resized is not None else None

                if pixel_ndvi is not None and pixel_ndvi > NDVI_THRESHOLD:
                    forest_cnt += 1
                    continue
                elif pixel_ndvi is None and g > 40 and g > (r + 10) and g > (b + 10):
                    forest_cnt += 1
                    continue

                if pixel_brightness < BRIGHTNESS_THRESHOLD:
                    if b > 50 and b > (r + 15) and b > (g + 10):
                        water_cnt += 1
                    continue

                if pixel_snow_score is not None:
                    if pixel_snow_score > FINAL_SNOW_THRESHOLD:
                        snow_cnt += 1
                    elif cloud_mask_resized is None:
                        if pixel_brightness > 0.70:
                            cloud_cnt += 1
                else:
                    if r > 180 and g > 180 and b > 180 and abs(r - g) < 20 and abs(g - b) < 20:
                        cloud_cnt += 1

        actual_snow_ratio  = snow_cnt  / total_pixels
        actual_cloud_ratio = (cloud_masked_cnt / total_pixels) if cloud_mask_resized is not None else (cloud_cnt / total_pixels)
        actual_forest_ratio = forest_cnt / total_pixels
        actual_water_ratio  = water_cnt  / total_pixels
        
        self.logger.log("VISION", "Spectral Pixel Analysis",
                        f"snow={actual_snow_ratio*100:.1f}% cloud={actual_cloud_ratio*100:.1f}% "
                        f"forest={actual_forest_ratio*100:.1f}% water={actual_water_ratio*100:.1f}% "
                        f"(cloud_masked={cloud_masked_cnt}px)", "🔍")

        # ── STEP 3: Geographic & Empirical Grounding rules ──
        corrected_probs = raw_probs.copy()
        corrections = []
        fixed_amounts = {}

        can_snow = HILL_STATIONS.get(city_name, {}).get("can_snow", True)
        month_snow_prior = SEASONAL_SNOW_PRIOR.get(month, 0.15)

        if cloud_mask_resized is not None or actual_cloud_ratio is not None:
            emp_cloud = actual_cloud_ratio
            val = min(1.0, max(0.0, emp_cloud))
            corrected_probs["cloud"] = val
            fixed_amounts["cloud"] = val
            corrections.append(f"Cloud Grounding: Empirical mask -> {val*100:.1f}%")

        if not can_snow or month_snow_prior == 0.0:
            if corrected_probs["snow_ice"] > 0.0:
                corrected_probs["snow_ice"] = 0.0
                fixed_amounts["snow_ice"] = 0.0
                reason = f"Month {month} (Prior=0.0)" if can_snow else f"{city_name}"
                corrections.append(f"Geographic Mask: Snow impossible in {reason} -> 0%")
        elif snow_susceptibility < 0.2:
            max_snow = snow_susceptibility * 0.5
            if corrected_probs["snow_ice"] > max_snow:
                corrected_probs["snow_ice"] = max_snow
                fixed_amounts["snow_ice"] = max_snow
                corrections.append(f"Susceptibility Cap ({snow_susceptibility:.2f}): Snow -> {max_snow*100:.1f}%")
        elif can_snow and month_snow_prior >= 0.5 and actual_snow_ratio > 0.10:
            if corrected_probs["snow_ice"] < actual_snow_ratio:
                val = min(1.0, actual_snow_ratio)
                corrected_probs["snow_ice"] = val
                fixed_amounts["snow_ice"] = val
                corrections.append(f"Snow Grounding: Spectral presence -> {val*100:.1f}%")
        
        if actual_forest_ratio > 0.20 and corrected_probs["forest"] < actual_forest_ratio:
            val = min(1.0, actual_forest_ratio)
            corrected_probs["forest"] = val
            fixed_amounts["forest"] = val
            corrections.append(f"Forest raised -> {val*100:.1f}%")
        elif actual_forest_ratio < 0.05 and corrected_probs["forest"] > actual_forest_ratio + 0.05:
            val = actual_forest_ratio + 0.05
            corrected_probs["forest"] = val
            fixed_amounts["forest"] = val
            corrections.append(f"Forest capped -> {val*100:.1f}%")

        if actual_water_ratio < 0.03 and corrected_probs["water"] > actual_water_ratio + 0.03:
            val = actual_water_ratio + 0.03
            corrected_probs["water"] = val
            fixed_amounts["water"] = val
            corrections.append(f"Water capped -> {val*100:.1f}%")
        elif actual_water_ratio > 0.10 and corrected_probs["water"] < actual_water_ratio:
            val = min(1.0, actual_water_ratio)
            corrected_probs["water"] = val
            fixed_amounts["water"] = val
            corrections.append(f"Water raised -> {val*100:.1f}%")

        for c in corrections:
            self.logger.log("VISION", "Rule Triggered", c, "🛠️")

        final_probs = {}
        fixed_sum = sum(fixed_amounts.values())
        
        if fixed_sum >= 0.99:
            for k in TERRAIN_CLASSES:
                final_probs[k] = round(fixed_amounts.get(k, 0.0) / fixed_sum, 3)
        else:
            remaining = 1.0 - fixed_sum
            unfixed_keys = [k for k in TERRAIN_CLASSES if k not in fixed_amounts]
            unfixed_sum = sum(raw_probs[k] for k in unfixed_keys)
            
            for k in TERRAIN_CLASSES:
                if k in fixed_amounts:
                    final_probs[k] = round(fixed_amounts[k], 3)
                else:
                    if unfixed_sum > 0:
                        final_probs[k] = round((raw_probs[k] / unfixed_sum) * remaining, 3)
                    else:
                        final_probs[k] = round(remaining / len(unfixed_keys), 3)

        rounding_diff = 1.0 - sum(final_probs.values())
        if abs(rounding_diff) > 0.0001:
            dominant = max(final_probs, key=final_probs.get)
            final_probs[dominant] = round(final_probs[dominant] + rounding_diff, 3)

        self.logger.log("VISION", "Final Probabilities", f"{final_probs}", "✅")
        dominant = max(final_probs, key=final_probs.get)
        self.logger.log("VISION", "Classification Complete",
                        f"Dominant class: {dominant} ({final_probs[dominant]*100:.1f}%)", "🏆")
        
        spectral_evidence = {
            "snow_ice": actual_snow_ratio,
            "cloud": actual_cloud_ratio,
            "forest": actual_forest_ratio,
            "water": actual_water_ratio,
        }
        
        result = ClassificationResult(
            final_probs, 
            raw_probs=raw_probs if self.model is not None else None,
            spectral_evidence=spectral_evidence
        )
        return result
