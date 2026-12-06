"""
Alpine Explorer 2.0 - Core Geospatial Inference Engine.

Implements requirements GEO-01, GEO-02, and decisions D-01 through D-12:
- 2D Hann cosine bell window spatial blending with 50% overlap (stride 112 px)
  across 224x224 windows to eliminate boundary seamlines.
- Symmetric reflective margin padding (112 px) providing perimeter pixels with
  centered receptive fields, and exact native dimension unpadding.
- Out-of-core streaming with batched GPU inference (batch size 16) with peak VRAM
  bounded under 1000 MB on the RTX 3050 Laptop GPU.
- Blending in calibrated probability space with temperature T*=2.3315.
- Priority Snow Threshold Rule (tau*=0.34) maintaining scientific evaluation contract.
- Normalized Shannon entropy mapping H(p)/log2(6) bounded in [0.0, 1.0].
- Cloud-Optimized GeoTIFF (COG) export with exact native UTM CRS and Affine transform
  preservation (< 1e-6 px tolerance).
- Embedded GDAL 256-color palette on Band 1 matching TERRAIN_COLORS.
- Vector GeoJSON polygon contour extraction (> 100 m^2 filter and Shapely simplification).
- Machine-readable classification_manifest.json generation.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from pydantic import BaseModel, Field
import pyproj
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window
import rasterio.features
import shapely.geometry
import shapely.ops
import torch
import torch.nn.functional as F

from alpine_explorer.config import TERRAIN_COLORS, TERRAIN_CLASSES
from alpine_explorer.core.terrain_classifier import SwinTerrainHead

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Calibration & Inference Constants
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_TEMPERATURE: float = 2.3315
DEFAULT_SNOW_THRESHOLD: float = 0.34
WINDOW_SIZE: int = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
STRIDE: int = 112
PADDING: int = 112
NUM_CLASSES: int = 6
SNOW_CLASS_INDEX: int = 1
NODATA_VALUE: int = 255

# Native GDAL Color Table mapping dictionary matching TERRAIN_COLORS
GDAL_TERRAIN_COLOR_TABLE: Dict[int, Tuple[int, int, int, int]] = {
    0: (45, 106, 79, 255),    # Forest (#2d6a4f)
    1: (168, 218, 220, 255),  # Snow/Ice (#a8dadc)
    2: (69, 123, 157, 255),   # Water (#457b9d)
    3: (233, 196, 106, 255),  # Urban (#e9c46a)
    4: (108, 88, 76, 255),    # Barren (#6c584c)
    5: (176, 190, 197, 255),  # Cloud (#b0bec5)
    255: (0, 0, 0, 0),        # NoData transparent
}


class InferenceSummary(BaseModel):
    """Execution summary and metadata manifest for whole-scene geospatial inference."""
    scene_path: str
    classified_raster_path: str
    uncertainty_raster_path: str
    geojson_path: Optional[str] = None
    manifest_path: Optional[str] = None
    width: int
    height: int
    elapsed_seconds: float
    peak_vram_mb: float
    total_windows: int = 0
    skipped_windows: int = 0
    class_distribution: Dict[str, Any] = Field(default_factory=dict)


def load_default_calibration_parameters(
    report_path: Optional[Union[str, Path]] = None,
) -> Tuple[float, float]:
    """
    Attempts to load calibrated temperature scalar and snow threshold from
    calibration_parameters.json, falling back to locked constants (2.3315, 0.34).
    """
    temp = DEFAULT_TEMPERATURE
    tau = DEFAULT_SNOW_THRESHOLD

    if report_path is None:
        possible_paths = [
            Path("alpine_explorer/reports/calibration_parameters.json"),
            Path(__file__).resolve().parent.parent / "reports" / "calibration_parameters.json",
        ]
        for p in possible_paths:
            if p.exists():
                report_path = p
                break

    if report_path and Path(report_path).exists():
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            temp = float(data.get("optimal_temperature", DEFAULT_TEMPERATURE))
            # If historical_baseline_tau is present (0.34) or validation_tuned_tau
            # D-06 specifies tau*=0.34 as default or from calibration_parameters.json
            tau = float(data.get("historical_baseline_tau", DEFAULT_SNOW_THRESHOLD))
            logger.info("Loaded calibration parameters: T*=%.4f, tau*=%.4f from %s", temp, tau, report_path)
        except Exception as e:
            logger.warning("Could not read calibration parameters from %s (%s). Using defaults.", report_path, e)

    return temp, tau


# ─────────────────────────────────────────────────────────────────────────────
# 2. Cloud-Optimized GeoTIFF (COG) & Vector GeoJSON Exporters
# ─────────────────────────────────────────────────────────────────────────────

def export_cloud_optimized_geotiff(
    classified_data: np.ndarray,
    uncertainty_data: np.ndarray,
    src_meta: Dict[str, Any],
    output_dir: Union[str, Path],
    prefix: str = "scene",
) -> Tuple[str, str]:
    """
    Exports dual Cloud-Optimized GeoTIFFs (COGs):
    1. classified_terrain.tif: uint8 (classes 0..5, nodata=255) with embedded GDAL ColorTable.
    2. terrain_uncertainty.tif: float32 (normalized Shannon entropy in [0.0, 1.0], nodata=NaN).

    Preserves exact source CRS and Affine transform.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    classified_path = out_dir / "classified_terrain.tif"
    uncertainty_path = out_dir / "terrain_uncertainty.tif"

    height, width = classified_data.shape

    # Profile for discrete uint8 classification raster (Decision D-09, D-10)
    cog_profile_uint8 = {
        "driver": "GTiff",
        "dtype": "uint8",
        "nodata": NODATA_VALUE,
        "width": width,
        "height": height,
        "count": 1,
        "crs": src_meta["crs"],
        "transform": src_meta["transform"],
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
        "predictor": 2,  # Integer horizontal differencing
        "interleave": "band",
    }

    with rasterio.open(classified_path, "w", **cog_profile_uint8) as dst:
        dst.write(classified_data.astype(np.uint8), 1)
        dst.write_colormap(1, GDAL_TERRAIN_COLOR_TABLE)

    # Profile for continuous float32 uncertainty raster (Decision D-08, D-09)
    cog_profile_float32 = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": float("nan"),
        "width": width,
        "height": height,
        "count": 1,
        "crs": src_meta["crs"],
        "transform": src_meta["transform"],
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
        "predictor": 3,  # Floating-point differencing predictor
        "interleave": "band",
    }

    with rasterio.open(uncertainty_path, "w", **cog_profile_float32) as dst:
        dst.write(uncertainty_data.astype(np.float32), 1)

    return str(classified_path), str(uncertainty_path)


def export_vector_geojson_contours(
    classified_data: np.ndarray,
    transform: Affine,
    crs: Any,
    output_geojson_path: Union[str, Path],
    min_area_m2: float = 100.0,
    simplify_tolerance_deg: float = 0.0001,
) -> str:
    """
    Extracts vector GeoJSON polygons for Snow/Ice (class 1) from classified raster.
    Filters small specks (< min_area_m2), reprojects from source UTM to WGS84,
    and simplifies geometric contours with Shapely.
    """
    out_path = Path(output_geojson_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Binary mask for Snow/Ice (class 1)
    snow_mask = (classified_data == SNOW_CLASS_INDEX).astype(np.int16)

    features: List[Dict[str, Any]] = []

    if np.any(snow_mask == 1):
        # Extract shapes in native coordinate space
        shape_gen = rasterio.features.shapes(
            source=snow_mask,
            mask=(snow_mask == 1),
            transform=transform,
        )

        # Coordinate transformer to WGS84 (EPSG:4326)
        src_crs_str = crs.to_string() if hasattr(crs, "to_string") else str(crs)
        transformer = pyproj.Transformer.from_crs(src_crs_str, "EPSG:4326", always_xy=True)

        for geom_dict, val in shape_gen:
            if val != 1:
                continue
            geom = shapely.geometry.shape(geom_dict)

            # Minimum area filter in projected square meters (Decision D-15)
            if geom.area < min_area_m2:
                continue

            # Reproject to WGS84 (Lon/Lat)
            if hasattr(shapely, "transform"):
                geom_wgs84 = shapely.transform(
                    geom,
                    lambda coords: np.column_stack(transformer.transform(coords[:, 0], coords[:, 1])),
                )
            else:
                geom_wgs84 = shapely.ops.transform(transformer.transform, geom)

            # Geometric simplification (Douglas-Peucker)
            simplified_geom = geom_wgs84.simplify(
                tolerance=simplify_tolerance_deg,
                preserve_topology=True,
            )

            if simplified_geom.is_empty:
                continue

            features.append({
                "type": "Feature",
                "geometry": shapely.geometry.mapping(simplified_geom),
                "properties": {
                    "class_id": SNOW_CLASS_INDEX,
                    "class_name": "snow_ice",
                    "area_sqm": round(float(geom.area), 2),
                    "area_ha": round(float(geom.area) / 10000.0, 4),
                },
            })

    geojson_doc = {
        "type": "FeatureCollection",
        "features": features,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(geojson_doc, f, indent=2)

    return str(out_path)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Geospatial Inference Engine
# ─────────────────────────────────────────────────────────────────────────────

class GeospatialInferenceEngine:
    """
    Whole-scene geospatial inference engine with out-of-core sliding-window streaming,
    2D Hann window spatial overlap blending, calibrated probability aggregation,
    Priority Snow Thresholding, and georeferenced raster export.
    """

    def __init__(
        self,
        model_checkpoint: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 16,
        temperature: float = DEFAULT_TEMPERATURE,
        snow_threshold: float = DEFAULT_SNOW_THRESHOLD,
        memmap_threshold_bytes: int = 2 * 1024 * 1024 * 1024,
    ) -> None:
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.batch_size = batch_size
        self.temperature = temperature
        self.snow_threshold = snow_threshold
        self.memmap_threshold_bytes = memmap_threshold_bytes

        self.window_size = WINDOW_SIZE
        self.stride = STRIDE
        self.padding = PADDING
        self.window_kernel = self.generate_hann_window(self.window_size)

        self.model_checkpoint = model_checkpoint
        self.model = self._load_model(model_checkpoint)

    def _load_model(self, checkpoint_path: Optional[str]) -> SwinTerrainHead:
        """Instantiates SwinTerrainHead and loads checkpoint if available."""
        model = SwinTerrainHead(in_channels=3)

        if checkpoint_path is not None and Path(checkpoint_path).exists():
            try:
                ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                state_dict = ckpt.get("model_state_dict", ckpt)
                model.load_state_dict(state_dict, strict=False)
                logger.info("Loaded model checkpoint from %s", checkpoint_path)
            except Exception as e:
                logger.warning("Failed loading checkpoint %s: %s. Using initialized model.", checkpoint_path, e)
        elif checkpoint_path is not None:
            logger.warning("Checkpoint path %s not found. Using initialized model.", checkpoint_path)

        model.to(self.device)
        model.eval()
        return model

    # ─────────────────────────────────────────────────────────────────────────
    # Mathematical Primitives
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def generate_hann_window(window_size: int = 224) -> np.ndarray:
        r"""
        Computes 2D separable Hann cosine window kernel:
        W(x, y) = w(x) \otimes w(y), where w(n) = 0.5 - 0.5 * cos(2 * pi * n / (N - 1)).

        Guarantees:
        - Symmetric: W(x, y) == W(y, x).
        - Peak value at center (112, 112) > 0.999.
        - Exactly zero at borders: W(0, y) = W(x, 0) = W(N-1, y) = W(x, N-1) = 0.
        """
        n = np.arange(window_size, dtype=np.float32)
        w = 0.5 - 0.5 * np.cos((2.0 * np.pi * n) / (window_size - 1.0))
        W = np.outer(w, w).astype(np.float32)
        return W

    @staticmethod
    def apply_symmetric_padding(
        image: np.ndarray,
        pad: int = 112,
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        Applies symmetric reflective margin padding (mode='reflect') to array.
        Pads along spatial axes (H, W).
        Returns (padded_image, (orig_H, orig_W)).
        """
        orig_shape = (image.shape[-2], image.shape[-1])
        if image.ndim == 3:
            padded = np.pad(image, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
        elif image.ndim == 2:
            padded = np.pad(image, ((pad, pad), (pad, pad)), mode="reflect")
        else:
            raise ValueError(f"Expected 2D or 3D array for spatial padding, got shape {image.shape}")
        return padded, orig_shape

    @staticmethod
    def compute_normalized_entropy(probabilities: np.ndarray) -> np.ndarray:
        """
        Computes dense spatial uncertainty as Normalized Shannon Entropy:
        U(y, x) = -sum_{c=0}^5 P_c * log2(P_c + 1e-12) / log2(6).
        Bounded in [0.0, 1.0].
        Input probabilities shape: (K, H, W) where K=6.
        """
        eps = 1e-12
        max_entropy = np.log2(float(probabilities.shape[0]))  # log2(6) ~ 2.58496
        log_p = np.log2(np.clip(probabilities, eps, 1.0))
        entropy = -np.sum(probabilities * log_p, axis=0)
        norm_entropy = entropy / max_entropy
        return np.clip(norm_entropy, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def apply_priority_snow_threshold(
        probabilities: np.ndarray,
        snow_threshold: float = DEFAULT_SNOW_THRESHOLD,
        snow_idx: int = SNOW_CLASS_INDEX,
    ) -> np.ndarray:
        """
        Priority Snow Threshold Decision Rule (Decision D-06):
        Assigns class 1 (snow_ice) if P(snow) >= snow_threshold,
        else assigns argmax_{c != 1} P(c).

        Input probabilities shape: (K, H, W).
        Returns uint8 array of shape (H, W).
        """
        snow_prob = probabilities[snow_idx]
        is_snow = snow_prob >= snow_threshold

        masked_probs = probabilities.copy()
        masked_probs[snow_idx] = -1.0
        other_argmax = np.argmax(masked_probs, axis=0).astype(np.uint8)

        classified = np.where(is_snow, np.uint8(snow_idx), other_argmax)
        return classified

    # ─────────────────────────────────────────────────────────────────────────
    # Whole-Scene Inference Pipeline
    # ─────────────────────────────────────────────────────────────────────────

    def run_scene_inference(
        self,
        scene_path: Union[str, Path],
        output_dir: Union[str, Path],
        temperature: Optional[float] = None,
        snow_threshold: Optional[float] = None,
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
        cancel_event: Optional[Any] = None,
    ) -> InferenceSummary:
        """
        Executes true out-of-core whole-scene sliding-window inference:
        1. Opens raster metadata without loading full scenes into RAM.
        2. Reads <= 224x224 windows via Rasterio with local reflective border padding.
        3. Pre-filters pure NoData windows (>95% zeros).
        4. Streams batched GPU/CPU inference (AMP FP16 on CUDA) with calibrated T*.
        5. Accumulates probabilities in bounded RAM or disk-backed memmaps.
        6. Finalizes classified uint8 COG, float32 uncertainty COG, and class counts blockwise.
        7. Explicitly flushes/closes Windows memmaps before temp directory cleanup.
        """
        start_time = time.time()
        temp = temperature if temperature is not None else self.temperature
        tau = snow_threshold if snow_threshold is not None else self.snow_threshold

        scene_p = Path(scene_path)
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)

        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        temp_dir: Optional[tempfile.TemporaryDirectory] = None
        prob_acc: Any = None
        weight_acc: Any = None

        try:
            with rasterio.open(scene_p) as src:
                src_meta = src.meta.copy()
                width = src.width
                height = src.height
                crs = src.crs
                transform = src.transform
                bounds = src.bounds
                total_bands = src.count

                if total_bands >= 8:
                    band_indices = [6, 4, 2]
                elif total_bands == 4:
                    band_indices = [3, 2, 1]
                elif total_bands >= 3:
                    band_indices = [1, 2, 3]
                else:
                    band_indices = [1, 1, 1]

                # Estimate reflectance scale from a tiny strided preview (never full raster)
                preview = src.read(
                    band_indices,
                    out_shape=(3, min(256, height), min(256, width)),
                ).astype(np.float32)
                max_val = float(np.max(preview)) if preview.size > 0 else 1.0
                if max_val > 255.0:
                    norm_divisor = 10000.0
                elif max_val > 1.0:
                    norm_divisor = 255.0
                else:
                    norm_divisor = 1.0
                del preview

                orig_h, orig_w = height, width
                pad = self.padding
                pad_h = orig_h + 2 * pad
                pad_w = orig_w + 2 * pad

                # Use disk-backed memmap when accumulator exceeds 128 MB or configured threshold
                acc_bytes = NUM_CLASSES * pad_h * pad_w * 4
                effective_threshold = min(self.memmap_threshold_bytes, 128 * 1024 * 1024)
                use_memmap = acc_bytes > effective_threshold

                if use_memmap:
                    temp_dir = tempfile.TemporaryDirectory()
                    prob_file = os.path.join(temp_dir.name, "prob_acc.dat")
                    weight_file = os.path.join(temp_dir.name, "weight_acc.dat")
                    prob_acc = np.memmap(prob_file, dtype="float32", mode="w+", shape=(NUM_CLASSES, pad_h, pad_w))
                    weight_acc = np.memmap(weight_file, dtype="float32", mode="w+", shape=(pad_h, pad_w))
                    prob_acc[:] = 0.0
                    weight_acc[:] = 0.0
                else:
                    prob_acc = np.zeros((NUM_CLASSES, pad_h, pad_w), dtype=np.float32)
                    weight_acc = np.zeros((pad_h, pad_w), dtype=np.float32)

                y_max = pad_h - self.window_size
                x_max = pad_w - self.window_size

                y_coords = list(range(0, y_max + 1, self.stride))
                if not y_coords or y_coords[-1] < y_max:
                    y_coords.append(y_max)

                x_coords = list(range(0, x_max + 1, self.stride))
                if not x_coords or x_coords[-1] < x_max:
                    x_coords.append(x_max)

                total_windows = len(y_coords) * len(x_coords)
                skipped_windows = 0
                processed_windows = 0

                batch_patches: List[np.ndarray] = []
                batch_coords: List[Tuple[int, int]] = []

                def process_batch(patches: List[np.ndarray], coords: List[Tuple[int, int]]) -> None:
                    if not patches:
                        return
                    batch_arr = (np.stack(patches, axis=0) - IMAGENET_MEAN[None, ...]) / IMAGENET_STD[None, ...]
                    batch_tensor = torch.from_numpy(batch_arr).to(self.device)
                    autocast_ctx = (
                        torch.amp.autocast("cuda")
                        if (torch.cuda.is_available() and self.device.type == "cuda")
                        else contextlib.nullcontext()
                    )
                    with torch.no_grad(), autocast_ctx:
                        logits, _ = self.model(batch_tensor, return_logits=True)
                        scaled_logits = logits / temp
                        probs = torch.softmax(scaled_logits, dim=-1).cpu().numpy()

                    for i, (by, bx) in enumerate(coords):
                        p_vec = probs[i]
                        for c in range(NUM_CLASSES):
                            prob_acc[c, by : by + self.window_size, bx : bx + self.window_size] += (
                                self.window_kernel * p_vec[c]
                            )
                        weight_acc[by : by + self.window_size, bx : bx + self.window_size] += self.window_kernel

                def _read_padded_patch(py: int, px: int) -> np.ndarray:
                    ry0 = py - pad
                    ry1 = ry0 + self.window_size
                    rx0 = px - pad
                    rx1 = rx0 + self.window_size

                    c_ry0 = max(0, ry0)
                    c_ry1 = min(orig_h, ry1)
                    c_rx0 = max(0, rx0)
                    c_rx1 = min(orig_w, rx1)

                    if c_ry1 <= c_ry0 or c_rx1 <= c_rx0:
                        return np.zeros((3, self.window_size, self.window_size), dtype=np.float32)

                    win = Window(c_rx0, c_ry0, c_rx1 - c_rx0, c_ry1 - c_ry0)
                    sub = src.read(band_indices, window=win).astype(np.float32)
                    sub = np.clip(sub / norm_divisor, 0.0, 1.0)

                    pt = c_ry0 - ry0
                    pb = ry1 - c_ry1
                    pl = c_rx0 - rx0
                    pr = rx1 - c_rx1
                    if pt > 0 or pb > 0 or pl > 0 or pr > 0:
                        mode = "reflect" if (sub.shape[1] > max(pt, pb) and sub.shape[2] > max(pl, pr)) else "edge"
                        sub = np.pad(sub, ((0, 0), (pt, pb), (pl, pr)), mode=mode)
                    return sub

                for y in y_coords:
                    for x in x_coords:
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("Inference cancelled by user.")

                        patch = _read_padded_patch(y, x)
                        processed_windows += 1
                        valid_fraction = float(np.mean(np.any(patch > 0, axis=0)))
                        if valid_fraction < 0.05:
                            skipped_windows += 1
                            continue

                        batch_patches.append(patch)
                        batch_coords.append((y, x))

                        if len(batch_patches) >= self.batch_size:
                            process_batch(batch_patches, batch_coords)
                            batch_patches.clear()
                            batch_coords.clear()
                            if progress_callback is not None:
                                progress_callback("inference", processed_windows, total_windows)

                if batch_patches:
                    process_batch(batch_patches, batch_coords)
                    batch_patches.clear()
                    batch_coords.clear()
                if progress_callback is not None:
                    progress_callback("inference", total_windows, total_windows)

                # Blockwise COG finalization (zero full-scene normalized_probs in RAM)
                classified_path = out_p / "classified_terrain.tif"
                uncertainty_path = out_p / "terrain_uncertainty.tif"

                cog_uint8 = {
                    "driver": "GTiff",
                    "dtype": "uint8",
                    "nodata": NODATA_VALUE,
                    "width": orig_w,
                    "height": orig_h,
                    "count": 1,
                    "crs": crs,
                    "transform": transform,
                    "tiled": True,
                    "blockxsize": 256,
                    "blockysize": 256,
                    "compress": "deflate",
                    "predictor": 2,
                    "interleave": "band",
                }
                cog_f32 = {
                    "driver": "GTiff",
                    "dtype": "float32",
                    "nodata": float("nan"),
                    "width": orig_w,
                    "height": orig_h,
                    "count": 1,
                    "crs": crs,
                    "transform": transform,
                    "tiled": True,
                    "blockxsize": 256,
                    "blockysize": 256,
                    "compress": "deflate",
                    "predictor": 3,
                    "interleave": "band",
                }

                counts_dict: Dict[int, int] = {}
                strip_h = 512
                with rasterio.open(classified_path, "w", **cog_uint8) as dst_cls, rasterio.open(
                    uncertainty_path, "w", **cog_f32
                ) as dst_unc:
                    dst_cls.write_colormap(1, GDAL_TERRAIN_COLOR_TABLE)
                    for r0 in range(0, orig_h, strip_h):
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("Inference cancelled during export.")
                        r1 = min(orig_h, r0 + strip_h)
                        bh = r1 - r0
                        p_blk = np.array(prob_acc[:, pad + r0 : pad + r1, pad : pad + orig_w], dtype=np.float32)
                        w_blk = np.array(weight_acc[pad + r0 : pad + r1, pad : pad + orig_w], dtype=np.float32)
                        norm_blk = p_blk / (w_blk[np.newaxis, :, :] + 1e-7)

                        cls_blk = self.apply_priority_snow_threshold(
                            norm_blk, snow_threshold=tau, snow_idx=SNOW_CLASS_INDEX
                        )
                        unc_blk = self.compute_normalized_entropy(norm_blk)

                        raw_strip = src.read(band_indices, window=Window(0, r0, orig_w, bh))
                        valid_blk = np.any(raw_strip > 0, axis=0)
                        invalid_blk = (~valid_blk) | (w_blk <= 1e-6)
                        cls_blk[invalid_blk] = NODATA_VALUE
                        unc_blk[invalid_blk] = np.nan

                        out_win = Window(0, r0, orig_w, bh)
                        dst_cls.write(cls_blk.astype(np.uint8), 1, window=out_win)
                        dst_unc.write(unc_blk.astype(np.float32), 1, window=out_win)

                        u_vals, u_cnts = np.unique(cls_blk, return_counts=True)
                        for k, v in zip(u_vals.tolist(), u_cnts.tolist()):
                            counts_dict[k] = counts_dict.get(k, 0) + int(v)

                classified_tif = str(classified_path)
                uncertainty_tif = str(uncertainty_path)

            # Bounded GeoJSON export (decimated 4x for huge scenes to bound RAM)
            geojson_path = out_p / "snow_contours.geojson"
            with rasterio.open(classified_tif) as csrc:
                scale_factor = 4 if (orig_h * orig_w) > 16_000_000 else 1
                out_h = max(1, orig_h // scale_factor)
                out_w = max(1, orig_w // scale_factor)
                cls_for_vec = csrc.read(1, out_shape=(out_h, out_w))
                vec_transform = transform * Affine.scale(orig_w / out_w, orig_h / out_h)

            export_vector_geojson_contours(
                classified_data=cls_for_vec,
                transform=vec_transform,
                crs=crs,
                output_geojson_path=geojson_path,
                min_area_m2=100.0,
                simplify_tolerance_deg=0.0001,
            )
            import shutil
            shutil.copyfile(geojson_path, out_p / "snow_polygons.geojson")

            total_px = orig_h * orig_w
            class_dist: Dict[str, Any] = {}
            for idx, cls_name in enumerate(TERRAIN_CLASSES):
                px_count = counts_dict.get(idx, 0)
                class_dist[cls_name] = {
                    "pixels": px_count,
                    "percentage": round((px_count / float(max(1, total_px))) * 100.0, 2),
                }
            nodata_px = counts_dict.get(NODATA_VALUE, 0)
            class_dist["nodata"] = {
                "pixels": nodata_px,
                "percentage": round((nodata_px / float(max(1, total_px))) * 100.0, 2),
            }

            elapsed = time.time() - start_time
            peak_vram = 0.0
            if torch.cuda.is_available() and self.device.type == "cuda":
                peak_vram = torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)

            manifest_path = out_p / "classification_manifest.json"
            manifest_data = {
                "scene_id": scene_p.stem,
                "scene_path": str(scene_p.resolve()),
                "classified_raster_path": str(Path(classified_tif).resolve()),
                "uncertainty_raster_path": str(Path(uncertainty_tif).resolve()),
                "geojson_path": str(Path(geojson_path).resolve()),
                "dimensions": {"width": width, "height": height},
                "crs": str(crs),
                "bounds": {
                    "left": bounds.left,
                    "bottom": bounds.bottom,
                    "right": bounds.right,
                    "top": bounds.top,
                },
                "model_checkpoint": str(self.model_checkpoint) if self.model_checkpoint else "SwinTerrainHead_initialized",
                "temperature_scalar": temp,
                "snow_threshold": tau,
                "class_distribution": class_dist,
                "total_windows": total_windows,
                "skipped_windows": skipped_windows,
                "elapsed_seconds": round(elapsed, 2),
                "peak_vram_mb": round(peak_vram, 2),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest_data, f, indent=2)

            return InferenceSummary(
                scene_path=str(scene_p),
                classified_raster_path=classified_tif,
                uncertainty_raster_path=uncertainty_tif,
                geojson_path=str(geojson_path),
                manifest_path=str(manifest_path),
                width=width,
                height=height,
                elapsed_seconds=elapsed,
                peak_vram_mb=peak_vram,
                total_windows=total_windows,
                skipped_windows=skipped_windows,
                class_distribution=class_dist,
            )

        finally:
            for arr_ref in (prob_acc, weight_acc):
                if isinstance(arr_ref, np.memmap):
                    try:
                        arr_ref.flush()
                    except Exception:
                        pass
                    if getattr(arr_ref, "_mmap", None) is not None:
                        try:
                            arr_ref._mmap.close()
                        except Exception:
                            pass
            del prob_acc, weight_acc
            gc.collect()
            if temp_dir is not None:
                try:
                    temp_dir.cleanup()
                except PermissionError:
                    pass
