"""
Alpine Explorer 2.0 - Core UDM2 Quality Processing Engine.

Implements:
1. PlanetScope SuperDove 8-band UDM2 quality parsing and vectorized mask operations.
2. Configurable Pydantic quality policies (UDM2QualityPolicy).
3. Structured quality metrics (PatchQualityMetrics) with atmospheric fractions.
4. Multi-pool categorization: ACCEPTED_CLEAR, ACCEPTED_SNOW_CANDIDATE,
   CLOUD_TRAINING_POOL, MIXED_UNCERTAIN_POOL, REJECTED_NODATA_OR_SHADOW,
   and UNVERIFIED_COMPOSITE_POOL.
5. Mixed snow/cloud disambiguation and explicit missing-UDM2 handling.
"""

from __future__ import annotations

from enum import Enum
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
import rasterio
from rasterio.windows import Window

from alpine_explorer.core.dataset_registry import resolve_data_path
from alpine_explorer.core.geospatial_loader import WorkerHandleCache


# ─────────────────────────────────────────────────────────────────────────────
# 1. Quality Pool Enumeration & Policy Model
# ─────────────────────────────────────────────────────────────────────────────

class QualityPool(str, Enum):
    """Functional data pools for patch triage and model routing."""
    ACCEPTED_CLEAR = "ACCEPTED_CLEAR"
    ACCEPTED_SNOW_CANDIDATE = "ACCEPTED_SNOW_CANDIDATE"
    CLOUD_TRAINING_POOL = "CLOUD_TRAINING_POOL"
    MIXED_UNCERTAIN_POOL = "MIXED_UNCERTAIN_POOL"
    REJECTED_NODATA_OR_SHADOW = "REJECTED_NODATA_OR_SHADOW"
    UNVERIFIED_COMPOSITE_POOL = "UNVERIFIED_COMPOSITE_POOL"


class UDM2QualityPolicy(BaseModel):
    """
    Configurable atmospheric quality thresholds for patch classification.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    min_valid_fraction: float = Field(0.95, ge=0.0, le=1.0, description="Minimum valid pixel ratio for clear/snow acceptance.")
    max_cloud_fraction: float = Field(0.05, ge=0.0, le=1.0, description="Maximum cloud fraction allowed in clear/snow accepted patches.")
    max_shadow_fraction: float = Field(0.05, ge=0.0, le=1.0, description="Maximum cloud shadow fraction allowed before rejection.")
    max_haze_fraction: float = Field(0.10, ge=0.0, le=1.0, description="Maximum combined light/heavy haze fraction allowed before routing to uncertain.")
    min_snow_fraction_for_candidate: float = Field(0.50, ge=0.0, le=1.0, description="Minimum snow fraction for ACCEPTED_SNOW_CANDIDATE.")
    min_cloud_fraction_for_cloud_pool: float = Field(0.20, ge=0.0, le=1.0, description="Minimum cloud fraction to preserve in CLOUD_TRAINING_POOL.")
    max_nodata_fraction: float = Field(0.05, ge=0.0, le=1.0, description="Maximum NoData fraction allowed before rejection.")
    mixed_snow_threshold: float = Field(0.10, ge=0.0, le=1.0, description="Snow fraction threshold for mixed snow/cloud detection.")
    mixed_cloud_threshold: float = Field(0.10, ge=0.0, le=1.0, description="Cloud fraction threshold for mixed snow/cloud detection.")


class PatchQualityMetrics(BaseModel):
    """
    Structured atmospheric quality metrics computed over a 224x224 patch.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    valid_fraction: float
    cloud_fraction: Optional[float] = None
    snow_fraction: Optional[float] = None
    shadow_fraction: Optional[float] = None
    haze_fraction: Optional[float] = None
    nodata_fraction: float
    mean_confidence: Optional[float] = None
    quality_status: str  # "ACCEPTED", "REJECTED", "UNCERTAIN", "UNKNOWN_NO_UDM2"
    pool: QualityPool
    is_mixed_snow_cloud: bool = False
    snow_cloud_ratio: Optional[float] = None
    has_udm2: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to a standard serializable dictionary."""
        return {
            "valid_fraction": round(self.valid_fraction, 5),
            "cloud_fraction": round(self.cloud_fraction, 5) if self.cloud_fraction is not None else None,
            "snow_fraction": round(self.snow_fraction, 5) if self.snow_fraction is not None else None,
            "shadow_fraction": round(self.shadow_fraction, 5) if self.shadow_fraction is not None else None,
            "haze_fraction": round(self.haze_fraction, 5) if self.haze_fraction is not None else None,
            "nodata_fraction": round(self.nodata_fraction, 5),
            "mean_confidence": round(self.mean_confidence, 2) if self.mean_confidence is not None else None,
            "quality_status": self.quality_status,
            "pool": self.pool.value,
            "is_mixed_snow_cloud": self.is_mixed_snow_cloud,
            "snow_cloud_ratio": round(self.snow_cloud_ratio, 4) if self.snow_cloud_ratio is not None and not math.isinf(self.snow_cloud_ratio) else ("inf" if self.snow_cloud_ratio is not None and math.isinf(self.snow_cloud_ratio) else None),
            "has_udm2": self.has_udm2,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 2. Core UDM2 Processor
# ─────────────────────────────────────────────────────────────────────────────

class UDM2Processor:
    """
    High-performance atmospheric quality processor evaluating PlanetScope UDM2 rasters.
    """

    def __init__(
        self,
        policy: Optional[UDM2QualityPolicy] = None,
        handle_cache: Optional[WorkerHandleCache] = None,
    ):
        self.policy = policy or UDM2QualityPolicy()
        self.cache = handle_cache

    def compute_patch_quality_from_arrays(
        self,
        image_data: np.ndarray,
        udm_data: Optional[np.ndarray],
        image_mask: Optional[np.ndarray] = None,
    ) -> PatchQualityMetrics:
        """
        Computes atmospheric metrics and assigns functional pool from in-memory arrays.

        Parameters
        ----------
        image_data : np.ndarray
            Spectral patch array with shape (C, H, W) or (H, W).
        udm_data : Optional[np.ndarray]
            8-band UDM2 patch array with shape (8, H, W) or None if missing.
        image_mask : Optional[np.ndarray]
            Raster dataset validity mask (H, W). If None, inferred from non-zero pixels.
        """
        if image_data.ndim == 2:
            h, w = image_data.shape
            black_rgb = image_data == 0
        else:
            _, h, w = image_data.shape
            black_rgb = np.all(image_data == 0, axis=0)

        total_pixels = h * w
        if total_pixels == 0:
            raise ValueError("Patch array dimensions cannot be zero.")

        if image_mask is not None:
            image_valid = (image_mask > 0) & (~black_rgb)
        else:
            image_valid = ~black_rgb

        # Case 1: Missing UDM2 raster (Explicit UNKNOWN_NO_UDM2 handling)
        if udm_data is None:
            valid_frac = float(image_valid.mean())
            nodata_frac = float((~image_valid).mean())
            is_accepted = valid_frac >= self.policy.min_valid_fraction
            pool = QualityPool.UNVERIFIED_COMPOSITE_POOL if is_accepted else QualityPool.REJECTED_NODATA_OR_SHADOW
            status = "ACCEPTED" if is_accepted else "REJECTED"

            return PatchQualityMetrics(
                valid_fraction=valid_frac,
                cloud_fraction=None,
                snow_fraction=None,
                shadow_fraction=None,
                haze_fraction=None,
                nodata_fraction=nodata_frac,
                mean_confidence=None,
                quality_status="UNKNOWN_NO_UDM2",
                pool=pool,
                is_mixed_snow_cloud=False,
                snow_cloud_ratio=None,
                has_udm2=False,
            )

        # Case 2: Verified 8-band UDM2 raster
        if udm_data.shape[0] < 8:
            raise ValueError(f"Expected at least 8 UDM2 bands, got {udm_data.shape[0]}")

        clear = udm_data[0] != 0
        snow = udm_data[1] != 0
        shadow = udm_data[2] != 0
        light_haze = udm_data[3] != 0
        heavy_haze = udm_data[4] != 0
        cloud = udm_data[5] != 0
        confidence = udm_data[6]  # 0..100
        unusable = udm_data[7] != 0

        # Pixel validity equation
        pixel_valid = (
            image_valid
            & (clear | snow)
            & ~(shadow | light_haze | heavy_haze | cloud | unusable)
        )

        valid_fraction = float(pixel_valid.mean())
        cloud_fraction = float((cloud & image_valid).mean())
        snow_fraction = float((snow & image_valid).mean())
        shadow_fraction = float((shadow & image_valid).mean())
        haze_fraction = float(((light_haze | heavy_haze) & image_valid).mean())
        nodata_fraction = float((~image_valid).mean())

        valid_count = int(image_valid.sum())
        mean_confidence = float(confidence[image_valid].mean()) if valid_count > 0 else 0.0

        # Mixed snow/cloud detection
        is_mixed = (
            snow_fraction > self.policy.mixed_snow_threshold
            and cloud_fraction > self.policy.mixed_cloud_threshold
        )
        if cloud_fraction > 0:
            snow_cloud_ratio = float(snow_fraction / cloud_fraction)
        elif snow_fraction > 0:
            snow_cloud_ratio = float("inf")
        else:
            snow_cloud_ratio = 0.0

        # Multi-pool decision tree
        if (
            nodata_fraction > self.policy.max_nodata_fraction
            or shadow_fraction > self.policy.max_shadow_fraction
        ):
            pool = QualityPool.REJECTED_NODATA_OR_SHADOW
            status = "REJECTED"
        elif cloud_fraction >= self.policy.min_cloud_fraction_for_cloud_pool:
            pool = QualityPool.CLOUD_TRAINING_POOL
            status = "ACCEPTED"
        elif is_mixed:
            pool = QualityPool.MIXED_UNCERTAIN_POOL
            status = "UNCERTAIN"
        elif (
            valid_fraction >= self.policy.min_valid_fraction
            and cloud_fraction <= self.policy.max_cloud_fraction
            and haze_fraction <= self.policy.max_haze_fraction
        ):
            if snow_fraction >= self.policy.min_snow_fraction_for_candidate:
                pool = QualityPool.ACCEPTED_SNOW_CANDIDATE
            else:
                pool = QualityPool.ACCEPTED_CLEAR
            status = "ACCEPTED"
        else:
            pool = QualityPool.MIXED_UNCERTAIN_POOL
            status = "REJECTED"

        return PatchQualityMetrics(
            valid_fraction=valid_fraction,
            cloud_fraction=cloud_fraction,
            snow_fraction=snow_fraction,
            shadow_fraction=shadow_fraction,
            haze_fraction=haze_fraction,
            nodata_fraction=nodata_fraction,
            mean_confidence=mean_confidence,
            quality_status=status,
            pool=pool,
            is_mixed_snow_cloud=is_mixed,
            snow_cloud_ratio=snow_cloud_ratio,
            has_udm2=True,
        )

    def get_patch_quality(
        self,
        image_path: Union[str, Path],
        udm2_path_or_none: Optional[Union[str, Path]],
        x: int,
        y: int,
        patch_size: int = 224,
    ) -> PatchQualityMetrics:
        """
        Reads a patch window from disk and computes atmospheric quality metrics.
        """
        abs_img = resolve_data_path(image_path)
        if not abs_img.exists():
            raise FileNotFoundError(f"Image not found at {abs_img}")

        window = Window(col_off=int(x), row_off=int(y), width=int(patch_size), height=int(patch_size))

        def open_reader(p: Path) -> rasterio.DatasetReader:
            if self.cache is not None:
                return self.cache.get(p)
            return rasterio.open(p)

        close_after = self.cache is None
        img_src = open_reader(abs_img)

        try:
            # Clamping check
            if x < 0 or y < 0 or x + patch_size > img_src.width or y + patch_size > img_src.height:
                raise ValueError(f"Patch [{x}, {y}, {patch_size}, {patch_size}] lies outside image boundaries ({img_src.width}x{img_src.height})")

            # Read spectral sample & mask
            read_bands = [img_src.count] if img_src.count == 1 else ([6, 4, 2] if img_src.count >= 6 else [1])
            img_data = img_src.read(read_bands, window=window)
            img_mask = img_src.dataset_mask(window=window)

            udm_data: Optional[np.ndarray] = None
            if udm2_path_or_none:
                abs_udm = resolve_data_path(udm2_path_or_none)
                if abs_udm.exists():
                    udm_src = open_reader(abs_udm)
                    try:
                        if (
                            udm_src.width != img_src.width
                            or udm_src.height != img_src.height
                            or udm_src.crs != img_src.crs
                            or udm_src.transform != img_src.transform
                        ):
                            raise ValueError(f"Image and UDM2 geometry misaligned for {abs_img.name}")
                        if udm_src.count < 8:
                            raise ValueError(f"Expected 8-band UDM2 file, got {udm_src.count} bands")

                        udm_data = udm_src.read(window=window)
                    finally:
                        if close_after:
                            udm_src.close()

            return self.compute_patch_quality_from_arrays(img_data, udm_data, image_mask=img_mask)

        finally:
            if close_after:
                img_src.close()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Legacy Backward-Compatibility Interface
# ─────────────────────────────────────────────────────────────────────────────

def get_patch_quality(
    image_path: Union[str, Path],
    udm2_path: Optional[Union[str, Path]],
    x: int,
    y: int,
    patch_size: int = 224,
) -> Dict[str, Any]:
    """
    Backward-compatible entry point returning a dictionary matching legacy callers
    while calculating modern 8-band metrics.
    """
    processor = UDM2Processor()
    metrics = processor.get_patch_quality(image_path, udm2_path, x, y, patch_size=patch_size)
    d = metrics.to_dict()
    # Populate legacy keys
    d["invalid_fraction"] = round(1.0 - metrics.valid_fraction, 5)
    return d
