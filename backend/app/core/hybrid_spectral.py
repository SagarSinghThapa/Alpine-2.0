from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window, from_bounds

from alpine_explorer.config import (
    BRIGHTNESS_THRESHOLD,
    CLOUD_BRIGHTNESS_THRESH,
    CLOUD_FLATNESS_THRESH,
    CLOUD_NDVI_UPPER,
    CLOUD_SNOW_SCORE_UPPER,
    FINAL_SNOW_THRESHOLD,
    NDVI_THRESHOLD,
    SNOW_INDEX_RE_WEIGHT,
    SNOW_INDEX_WEIGHT,
    TERRAIN_CLASSES,
)
from alpine_explorer.core.geospatial_inference import (
    GDAL_TERRAIN_COLOR_TABLE,
    InferenceSummary,
    NODATA_VALUE,
    export_vector_geojson_contours,
)

# Dedicated UDM2 Observational Quality Taxonomy (distinct from terrain classes)
UDM2_OBS_CLASSES: tuple[str, ...] = (
    "clear",
    "snow",
    "cloud",
    "shadow",
    "light_haze",
    "heavy_haze",
    "unknown_unusable",
)

UDM2_OBS_COLORS: Dict[str, str] = {
    "clear": "#22c55e",
    "snow": "#38bdf8",
    "cloud": "#e2e8f0",
    "shadow": "#475569",
    "light_haze": "#facc15",
    "heavy_haze": "#f97316",
    "unknown_unusable": "#9333ea",
}

UDM2_TILE_COLOR_TABLE: Dict[int, tuple[int, int, int, int]] = {
    0: (34, 197, 94, 255),     # clear (#22c55e)
    1: (56, 189, 248, 255),    # snow (#38bdf8)
    2: (226, 232, 240, 255),   # cloud (#e2e8f0)
    3: (71, 85, 105, 255),     # shadow (#475569)
    4: (250, 204, 21, 255),    # light_haze (#facc15)
    5: (249, 115, 22, 255),    # heavy_haze (#f97316)
    6: (147, 51, 234, 255),    # unknown_unusable (#9333ea)
    255: (0, 0, 0, 0),         # NoData transparent
}

GDAL_UDM2_COLOR_TABLE: Dict[int, tuple[int, int, int, int]] = dict(UDM2_TILE_COLOR_TABLE)


def run_spectral_physics_inference(
    scene_path: Path,
    output_dir: Path,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    cancel_event: Optional[Any] = None,
) -> tuple[InferenceSummary, Dict[str, float]]:
    """
    Deterministic multispectral physics classifier (non-neural).
    Uses verified config.py indices (NDVI, Green-NIR/RedEdge Snow Index, Brightness, Cloud Flatness).
    Does NOT fabricate neural Shannon entropy (uncertainty raster is filled with NaN).
    """
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    classified_path = output_dir / "classified_terrain.tif"
    uncertainty_path = output_dir / "terrain_uncertainty.tif"
    geojson_path = output_dir / "snow_contours.geojson"

    with rasterio.open(scene_path) as src:
        w, h, count = src.width, src.height, src.count
        crs, transform = src.crs, src.transform

        if count >= 8:
            # SuperDove: Red=6, Green I=3 (531nm per config.py BAND_GREEN), Blue=2, RedEdge=7, NIR=8
            band_ids = [6, 3, 2, 7, 8]
        elif count == 4:
            band_ids = [3, 2, 1, 4]
        else:
            band_ids = [1, min(2, count), min(3, count)]

        preview = src.read(band_ids[:3], out_shape=(3, min(256, h), min(256, w))).astype(np.float32)
        mx = float(np.max(preview)) if preview.size > 0 else 1.0
        div = 10000.0 if mx > 255.0 else (255.0 if mx > 1.0 else 1.0)

        cog_u8 = {
            "driver": "GTiff", "dtype": "uint8", "nodata": NODATA_VALUE,
            "width": w, "height": h, "count": 1, "crs": crs, "transform": transform,
            "tiled": True, "blockxsize": 256, "blockysize": 256, "compress": "deflate", "predictor": 2,
        }
        cog_f32 = {
            "driver": "GTiff", "dtype": "float32", "nodata": float("nan"),
            "width": w, "height": h, "count": 1, "crs": crs, "transform": transform,
            "tiled": True, "blockxsize": 256, "blockysize": 256, "compress": "deflate", "predictor": 3,
        }

        strip_h = 512
        total_strips = max(1, (h + strip_h - 1) // strip_h)
        counts: Dict[int, int] = {}
        ndvi_sum, snow_sum, bright_sum, valid_sum = 0.0, 0.0, 0.0, 0

        with rasterio.open(classified_path, "w", **cog_u8) as dst_cls, rasterio.open(
            uncertainty_path, "w", **cog_f32
        ) as dst_unc:
            dst_cls.write_colormap(1, GDAL_TERRAIN_COLOR_TABLE)
            for s_idx, r0 in enumerate(range(0, h, strip_h), start=1):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Spectral physics inference cancelled.")
                bh = min(strip_h, h - r0)
                win = Window(0, r0, w, bh)
                raw = src.read(band_ids, window=win).astype(np.float32)
                valid = np.any(raw[:3] > 0, axis=0)
                arr = np.clip(raw / div, 0.0, 1.0)

                r, g, b = arr[0], arr[1], arr[2]
                bright = (r + g + b) / 3.0
                flatness = np.std(arr[:3], axis=0)

                if count >= 8:
                    re, nir = arr[3], arr[4]
                    ndvi = (nir - r) / (nir + r + 1e-6)
                    s_g_nir = (g - nir) / (g + nir + 1e-6)
                    s_g_re = (g - re) / (g + re + 1e-6)
                    snow_score = SNOW_INDEX_WEIGHT * s_g_nir + SNOW_INDEX_RE_WEIGHT * s_g_re
                elif count == 4:
                    nir = arr[3]
                    ndvi = (nir - r) / (nir + r + 1e-6)
                    snow_score = (g - nir) / (g + nir + 1e-6)
                else:
                    ndvi = (g - r) / (g + r + 1e-6)
                    snow_score = np.zeros_like(bright)

                cls = np.full((bh, w), 4, dtype=np.uint8)
                forest_m = ndvi > NDVI_THRESHOLD
                cls[forest_m] = 0

                water_m = (~forest_m) & (bright < BRIGHTNESS_THRESHOLD) & (b > r + 0.02) & (ndvi < 0.05)
                cls[water_m] = 2

                cloud_m = (
                    (~forest_m)
                    & (bright >= CLOUD_BRIGHTNESS_THRESH)
                    & (flatness <= CLOUD_FLATNESS_THRESH)
                    & (ndvi <= CLOUD_NDVI_UPPER)
                    & (snow_score <= CLOUD_SNOW_SCORE_UPPER)
                )
                snow_m = (~forest_m) & (~cloud_m) & (bright >= BRIGHTNESS_THRESHOLD) & (snow_score > FINAL_SNOW_THRESHOLD)

                cls[cloud_m] = 5
                cls[snow_m] = 1
                urban_m = (~forest_m) & (~water_m) & (~cloud_m) & (~snow_m) & (flatness > 0.04) & (bright > 0.18)
                cls[urban_m] = 3
                cls[~valid] = NODATA_VALUE

                # No neural probability model -> entropy intentionally NaN (unavailable)
                unc = np.full((bh, w), np.nan, dtype=np.float32)

                dst_cls.write(cls, 1, window=win)
                dst_unc.write(unc, 1, window=win)

                u_v, u_c = np.unique(cls, return_counts=True)
                for k, v in zip(u_v.tolist(), u_c.tolist()):
                    counts[k] = counts.get(k, 0) + int(v)

                v_cnt = int(np.sum(valid))
                if v_cnt > 0:
                    ndvi_sum += float(np.sum(ndvi[valid]))
                    snow_sum += float(np.sum(snow_score[valid]))
                    bright_sum += float(np.sum(bright[valid]))
                    valid_sum += v_cnt

                if progress_callback is not None:
                    progress_callback("spectral_inference", s_idx, total_strips)

    with rasterio.open(classified_path) as csrc:
        scale_factor = 4 if (h * w) > 16_000_000 else 1
        oh, ow = max(1, h // scale_factor), max(1, w // scale_factor)
        cls_vec = csrc.read(1, out_shape=(oh, ow))
        vec_tf = transform * Affine.scale(w / ow, h / oh)

    export_vector_geojson_contours(
        classified_data=cls_vec, transform=vec_tf, crs=crs, output_geojson_path=geojson_path
    )
    shutil.copyfile(geojson_path, output_dir / "snow_polygons.geojson")

    class_dist = {
        cname: {
            "pixels": counts.get(idx, 0),
            "percentage": round((counts.get(idx, 0) / float(max(1, w * h))) * 100.0, 2),
        }
        for idx, cname in enumerate(TERRAIN_CLASSES)
    }
    diagnostics = {
        "mean_ndvi": round(ndvi_sum / max(1, valid_sum), 4),
        "mean_snow_score": round(snow_sum / max(1, valid_sum), 4),
        "mean_brightness": round(bright_sum / max(1, valid_sum), 4),
    }

    summary = InferenceSummary(
        scene_path=str(scene_path),
        classified_raster_path=str(classified_path),
        uncertainty_raster_path=str(uncertainty_path),
        geojson_path=str(geojson_path),
        manifest_path=str(output_dir / "classification_manifest.json"),
        width=w,
        height=h,
        elapsed_seconds=time.time() - t0,
        peak_vram_mb=0.0,
        total_windows=total_strips,
        skipped_windows=0,
        class_distribution=class_dist,
    )
    return summary, diagnostics


def run_udm2_observational_assessment(
    scene_path: Path,
    udm2_path: Path,
    output_dir: Path,
) -> tuple[InferenceSummary, Dict[str, float]]:
    """
    UDM2 Observational Quality Assessment mode (not human-verified ground truth).
    Uses dedicated UDM2 quality taxonomy (0..6):
      0=clear, 1=snow, 2=cloud, 3=shadow, 4=light_haze, 5=heavy_haze, 6=unknown_unusable.
    Product decoding (PlanetScope UDM2 8-band):
      b1=clear, b2=snow, b3=shadow, b4=haze_light, b5=haze_heavy, b6=cloud, b8=udm1(!=0 unusable).
    Exclusive raster overlap priority (highest to lowest):
      unknown_unusable (udm1!=0 or unflagged) > cloud > heavy_haze > light_haze > shadow > snow > clear.
    """
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    classified_path = output_dir / "classified_terrain.tif"
    uncertainty_path = output_dir / "terrain_uncertainty.tif"
    geojson_path = output_dir / "snow_contours.geojson"

    with rasterio.open(scene_path) as src, rasterio.open(udm2_path) as msrc:
        w, h = src.width, src.height
        crs, transform = src.crs, src.transform
        m_win = from_bounds(*src.bounds, transform=msrc.transform)
        valid = np.any(src.read([1, 2, 3]) > 0, axis=0)
        valid_count = int(np.sum(valid))

        cls = np.full((h, w), NODATA_VALUE, dtype=np.uint8)
        desc_to_band = {
            str(desc).strip().lower(): idx
            for idx, desc in enumerate(msrc.descriptions or (), start=1)
            if desc
        }

        if msrc.count >= 6:
            b_clear = desc_to_band.get("clear", 1)
            b_snow = desc_to_band.get("snow", 2)
            b_shadow = desc_to_band.get("shadow", 3)
            b_lhaze = desc_to_band.get("haze_light", desc_to_band.get("light_haze", 4))
            b_hhaze = desc_to_band.get("haze_heavy", desc_to_band.get("heavy_haze", 5))
            b_cloud = desc_to_band.get("cloud", 6)

            read_indices = [b_clear, b_snow, b_shadow, b_lhaze, b_hhaze, b_cloud]
            has_udm1 = ("udm1" in desc_to_band) or msrc.count >= 8
            if has_udm1:
                read_indices.append(desc_to_band.get("udm1", 8))

            m_bands = msrc.read(
                read_indices, window=m_win, out_shape=(len(read_indices), h, w)
            )
            clear_m = m_bands[0] > 0
            snow_m = m_bands[1] > 0
            shadow_m = m_bands[2] > 0
            lhaze_m = m_bands[3] > 0
            hhaze_m = m_bands[4] > 0
            cloud_m = m_bands[5] > 0
            udm1_unusable = (m_bands[6] != 0) if has_udm1 else np.zeros((h, w), dtype=bool)

            flag_count = (
                clear_m.astype(np.uint8)
                + snow_m.astype(np.uint8)
                + shadow_m.astype(np.uint8)
                + lhaze_m.astype(np.uint8)
                + hhaze_m.astype(np.uint8)
                + cloud_m.astype(np.uint8)
            )
            unusable_m = valid & (udm1_unusable | (flag_count == 0))

            # Explicit exclusive priority:
            # unknown_unusable > cloud > heavy_haze > light_haze > shadow > snow > clear
            cls[valid & clear_m] = 0
            cls[valid & snow_m] = 1
            cls[valid & shadow_m] = 3
            cls[valid & lhaze_m] = 4
            cls[valid & hhaze_m] = 5
            cls[valid & cloud_m] = 2
            cls[unusable_m] = 6

            denom = float(max(1, valid_count))
            clear_snow_overlap = valid & clear_m & snow_m
            multi_flag_overlap = valid & (flag_count > 1) & (~udm1_unusable)
            diagnostics = {
                "udm2_raw_clear_pct": round((float(np.sum(valid & clear_m)) / denom) * 100.0, 2) if valid_count > 0 else 0.0,
                "udm2_exclusive_clear_pct": round((float(np.sum(cls == 0)) / denom) * 100.0, 2) if valid_count > 0 else 0.0,
                "udm2_snow_pct": round((float(np.sum(valid & snow_m)) / denom) * 100.0, 2) if valid_count > 0 else 0.0,
                "udm2_cloud_pct": round((float(np.sum(valid & cloud_m)) / denom) * 100.0, 2) if valid_count > 0 else 0.0,
                "udm2_shadow_pct": round((float(np.sum(valid & shadow_m)) / denom) * 100.0, 2) if valid_count > 0 else 0.0,
                "udm2_light_haze_pct": round((float(np.sum(valid & lhaze_m)) / denom) * 100.0, 2) if valid_count > 0 else 0.0,
                "udm2_heavy_haze_pct": round((float(np.sum(valid & hhaze_m)) / denom) * 100.0, 2) if valid_count > 0 else 0.0,
                "udm2_unusable_pct": round((float(np.sum(unusable_m)) / denom) * 100.0, 2) if valid_count > 0 else 0.0,
                "udm2_clear_snow_overlap_pct": round((float(np.sum(clear_snow_overlap)) / denom) * 100.0, 2) if valid_count > 0 else 0.0,
                "udm2_multi_flag_overlap_pct": round((float(np.sum(multi_flag_overlap)) / denom) * 100.0, 2) if valid_count > 0 else 0.0,
            }
        else:
            # Unsupported legacy UDM1 / non-6-band mask -> treat valid pixels as unknown_unusable
            cls[valid] = 6
            diagnostics = {
                "udm2_raw_clear_pct": 0.0,
                "udm2_exclusive_clear_pct": 0.0,
                "udm2_snow_pct": 0.0,
                "udm2_cloud_pct": 0.0,
                "udm2_shadow_pct": 0.0,
                "udm2_light_haze_pct": 0.0,
                "udm2_heavy_haze_pct": 0.0,
                "udm2_unusable_pct": 100.0 if valid_count > 0 else 0.0,
                "udm2_clear_snow_overlap_pct": 0.0,
                "udm2_multi_flag_overlap_pct": 0.0,
            }

        cog_u8 = {
            "driver": "GTiff", "dtype": "uint8", "nodata": NODATA_VALUE,
            "width": w, "height": h, "count": 1, "crs": crs, "transform": transform,
            "tiled": True, "blockxsize": 256, "blockysize": 256, "compress": "deflate", "predictor": 2,
        }
        cog_f32 = {
            "driver": "GTiff", "dtype": "float32", "nodata": float("nan"),
            "width": w, "height": h, "count": 1, "crs": crs, "transform": transform,
            "tiled": True, "blockxsize": 256, "blockysize": 256, "compress": "deflate", "predictor": 3,
        }
        with rasterio.open(classified_path, "w", **cog_u8) as dst_cls:
            dst_cls.write(cls, 1)
            dst_cls.write_colormap(1, GDAL_UDM2_COLOR_TABLE)
        with rasterio.open(uncertainty_path, "w", **cog_f32) as dst_unc:
            dst_unc.write(np.full((h, w), np.nan, dtype=np.float32), 1)

    export_vector_geojson_contours(
        classified_data=cls, transform=transform, crs=crs, output_geojson_path=geojson_path
    )
    shutil.copyfile(geojson_path, output_dir / "snow_polygons.geojson")

    class_dist = {
        cname: {
            "pixels": int(np.sum(cls == idx)),
            "percentage": round((int(np.sum(cls == idx)) / float(max(1, valid_count))) * 100.0, 2)
            if valid_count > 0
            else 0.0,
        }
        for idx, cname in enumerate(UDM2_OBS_CLASSES)
    }
    summary = InferenceSummary(
        scene_path=str(scene_path),
        classified_raster_path=str(classified_path),
        uncertainty_raster_path=str(uncertainty_path),
        geojson_path=str(geojson_path),
        manifest_path=str(output_dir / "classification_manifest.json"),
        width=w,
        height=h,
        elapsed_seconds=time.time() - t0,
        peak_vram_mb=0.0,
        total_windows=1,
        skipped_windows=0,
        class_distribution=class_dist,
    )
    return summary, diagnostics
