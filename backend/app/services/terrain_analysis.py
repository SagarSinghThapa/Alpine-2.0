from __future__ import annotations

import csv
import ctypes
import hashlib
import io
import json
import math
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

from alpine_explorer.config import TERRAIN_CLASSES, TERRAIN_COLORS
from alpine_explorer.core.geospatial_inference import GeospatialInferenceEngine
from alpine_explorer.core.tile_generator import TileGenerator
from backend.app.core.config import settings
from backend.app.core.hybrid_spectral import (
    UDM2_OBS_CLASSES,
    UDM2_OBS_COLORS,
    UDM2_TILE_COLOR_TABLE,
    run_spectral_physics_inference,
    run_udm2_observational_assessment,
)
from backend.app.core.planetscope_tiler import resolve_scene_paths
from backend.app.schemas.terrain import (
    InferenceScope,
    TerrainAnalyticsSummary,
    TerrainAnalyzeRequest,
    TerrainClassStat,
    TerrainJobStatus,
    TerrainModelInfo,
    TerrainPreflightResponse,
)

_ROOT = Path(__file__).resolve().parents[3]
_PHASE6_4_CKPT = (
    _ROOT / "alpine_explorer" / "scratch" / "phase6_4" / "checkpoints_b" / "best_model.pt"
)

_JOBS: Dict[str, TerrainJobStatus] = {}
_CANCEL_EVENTS: Dict[str, threading.Event] = {}
_LOCK = threading.Lock()
_PREPROCESSING_VERSION = "imagenet_v1"
_INFERENCE_CONFIG_VERSION = "v3"
_ABSTENTION_ENTROPY_THRESHOLD = 0.75
_ABSTENTION_LABEL = "unclassified_uncertain"
_ABSTENTION_COLOR = "#64748b"


def _free_ram_gb() -> float:
    class _MemStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        st = _MemStatus()
        st.dwLength = ctypes.sizeof(_MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return round(st.ullAvailPhys / (1024**3), 2)
    except Exception:
        return 4.0


def _checkpoint_fingerprint(ckpt_path: Path) -> str:
    if not ckpt_path.is_file():
        return "missing"
    h = hashlib.sha256()
    with open(ckpt_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def build_result_key(
    scene_id: str,
    model_id: str,
    model_fingerprint: str,
    scope: InferenceScope = "quick_preview",
    aoi_sig: str = "512x512",
    temperature: float = 2.3315,
    snow_threshold: float = 0.34,
) -> str:
    raw = (
        f"{scene_id}__{model_id}__{model_fingerprint[:8]}__{scope}_{aoi_sig}"
        f"__{_PREPROCESSING_VERSION}_t{temperature:.4f}_tau{snow_threshold:.2f}_{_INFERENCE_CONFIG_VERSION}"
    )
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


def list_compatible_models() -> List[TerrainModelInfo]:
    """Return 3 clearly distinguished analysis modes: Spectral Physics, Experimental Swin, UDM2 Assessment."""
    return [
        TerrainModelInfo(
            model_id="spectral_physics_v1",
            name="1. Multispectral Physics Classification (Non-Neural: NDVI + Green-NIR/RE Snow Index)",
            checkpoint_path="non-neural (alpine_explorer/config.py)",
            available=True,
            experimental=True,
            benchmark_note=(
                "Non-neural physical indices (NDVI, Green-NIR/RedEdge Snow Index, Brightness, Cloud Flatness). "
                "No neural probability model -> Shannon entropy is N/A. Fixed brightness threshold may miss shadowed snow."
            ),
        ),
        TerrainModelInfo(
            model_id="phase6_4_best",
            name="2. Experimental Swin Transformer (Phase 6.4 Historical Checkpoint)",
            checkpoint_path=str(_PHASE6_4_CKPT),
            available=_PHASE6_4_CKPT.is_file(),
            experimental=True,
            benchmark_note=(
                "EXPERIMENTAL — Phase 6.4 benchmark: 34.62% acc, 0.1326 Macro-F1, "
                "10.59% snow precision, 90.00% snow recall. High normalized entropy (~0.90-0.96). "
                "Full 6-class training gated by LabelSufficiencyGate."
            ),
        ),
        TerrainModelInfo(
            model_id="udm2_observation_v1",
            name="3. UDM2 Observational Quality Assessment (Strips Only — Not Ground Truth)",
            checkpoint_path="aligned composite_udm2.tif",
            available=True,
            experimental=False,
            benchmark_note=(
                "Direct PlanetScope UDM2 quality-mask assessment using dedicated observation taxonomy "
                "(clear, snow, cloud, shadow, light haze, heavy haze, unknown/unusable). "
                "Denominator: valid AOI pixels; exclusive priority resolves overlaps "
                "(unknown/unusable > cloud > heavy haze > light haze > shadow > snow > clear). "
                "Observational quality indicator only — NOT human-verified ground truth."
            ),
        ),
    ]


def _estimate_windows(w: int, h: int, pad: int = 112, stride: int = 112, win: int = 224) -> int:
    pad_w = w + 2 * pad
    pad_h = h + 2 * pad
    nx = max(1, math.ceil(max(0, pad_w - win) / stride) + 1)
    ny = max(1, math.ceil(max(0, pad_h - win) / stride) + 1)
    return nx * ny


def run_preflight(
    scene_id: str,
    scope: InferenceScope = "quick_preview",
    preview_size: int = 512,
    aoi_bbox: Optional[List[float]] = None,
) -> TerrainPreflightResponse:
    """Inspect raster dimensions, system RAM, GPU VRAM, disk space, and workload."""
    import torch

    _, tif_path, _ = resolve_scene_paths(scene_id)
    if tif_path is None:
        raise KeyError(f"GeoTIFF for scene '{scene_id}' not found on disk.")

    with rasterio.open(tif_path) as src:
        rw, rh, bands = src.width, src.height, src.count
        if scope == "quick_preview":
            ew = min(rw, preview_size)
            eh = min(rh, preview_size)
        elif scope == "selected_area" and aoi_bbox and len(aoi_bbox) == 4:
            left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *aoi_bbox)
            win = from_bounds(left, bottom, right, top, transform=src.transform)
            ew = max(224, min(rw, int(round(win.width))))
            eh = max(224, min(rh, int(round(win.height))))
        else:
            ew, eh = rw, rh

    est_win = _estimate_windows(ew, eh)
    pad_w, pad_h = ew + 224, eh + 224
    # 6 float32 prob planes + 1 float32 weight plane
    est_memmap_mb = round((7 * pad_w * pad_h * 4) / (1024**2), 1)
    free_ram = _free_ram_gb()
    free_disk = round(shutil.disk_usage(settings.TILES_DIR.parent if settings.TILES_DIR.parent.exists() else _ROOT).free / (1024**3), 2)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_vram = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0

    warnings: List[str] = []
    blocking: Optional[str] = None

    if est_memmap_mb / 1024.0 > max(0.5, free_disk - 1.0):
        blocking = (
            f"Insufficient disk space ({free_disk:.2f} GB free) for {est_memmap_mb:.0f} MB "
            "disk-backed probability accumulator. Use Quick Preview or Selected Area."
        )
    elif scope == "full_scene" and est_win > 25000:
        warnings.append(
            f"Full-scene inference requires ~{est_win:,} windows ({ew}x{eh}) and {est_memmap_mb:.0f} MB memmap; "
            "Quick Preview is recommended for interactive inspection."
        )

    return TerrainPreflightResponse(
        scene_id=scene_id,
        scope=scope,
        raster_width=rw,
        raster_height=rh,
        effective_width=ew,
        effective_height=eh,
        bands=bands,
        estimated_windows=est_win,
        estimated_memmap_mb=est_memmap_mb,
        free_ram_gb=free_ram,
        free_disk_gb=free_disk,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram,
        feasible=blocking is None,
        warnings=warnings,
        blocking_reason=blocking,
    )


def compute_analytics_from_outputs(
    region_id: str,
    scene_id: str,
    model_id: str,
    classified_path: Path,
    uncertainty_path: Path,
    geojson_path: Path,
    result_key: Optional[str] = None,
    model_fingerprint: str = "phase64",
    inference_config: Optional[dict] = None,
    scope: InferenceScope = "quick_preview",
    aoi_dims: str = "512x512",
    elapsed_seconds: float = 0.0,
    peak_vram_mb: float = 0.0,
    spectral_diagnostics: Optional[dict] = None,
) -> TerrainAnalyticsSummary:
    """Compute per-class pixel counts, percentages, and km^2 area excluding NoData."""
    entry, tif_path, udm2_path = resolve_scene_paths(scene_id)
    bands = int(entry.get("bands", 4)) if entry else 4
    sensor_type = (
        "PlanetScope SuperDove (8-band)"
        if bands == 8
        else "PlanetScope Dove Classic (4-band)"
    )
    spectral_mode = "RGB [6,4,2]" if bands >= 8 else "RGB [3,2,1]"
    acq_date = (
        str(entry.get("acquisition_date") or entry.get("filename_date") or "unknown")
        if entry
        else "unknown"
    )
    cfg = inference_config or {
        "preprocessing_version": _PREPROCESSING_VERSION,
        "temperature": 2.3315,
        "snow_threshold": 0.34,
        "version": _INFERENCE_CONFIG_VERSION,
    }
    rkey = result_key or build_result_key(
        scene_id,
        model_id,
        model_fingerprint,
        scope=scope,
        aoi_sig=aoi_dims,
        temperature=float(cfg.get("temperature", 2.3315)),
        snow_threshold=float(cfg.get("snow_threshold", 0.34)),
    )

    with rasterio.open(classified_path) as src:
        cls_arr = src.read(1)
        cls_bounds = src.bounds
        cls_crs = src.crs
        nodata = src.nodata if src.nodata is not None else 255
        px_w = abs(float(src.transform.a))
        px_h = abs(float(src.transform.e))
        pixel_area_km2 = (px_w * px_h) / 1_000_000.0

    aoi_bounds_wgs84: Optional[List[float]] = None
    full_scene_bounds_wgs84: Optional[List[float]] = None
    aoi_coverage_of_scene_pct: Optional[float] = None
    try:
        if cls_crs is not None:
            aoi_bounds_wgs84 = [
                round(float(v), 6)
                for v in transform_bounds(cls_crs, "EPSG:4326", *cls_bounds)
            ]
        if tif_path is not None and tif_path.is_file():
            with rasterio.open(tif_path) as full_src:
                full_px = int(full_src.width) * int(full_src.height)
                aoi_coverage_of_scene_pct = round(
                    min(100.0, (cls_arr.size / max(1, full_px)) * 100.0), 2
                )
                if full_src.crs is not None:
                    full_scene_bounds_wgs84 = [
                        round(float(v), 6)
                        for v in transform_bounds(full_src.crs, "EPSG:4326", *full_src.bounds)
                    ]
    except Exception:
        pass

    valid_mask = cls_arr != nodata
    total_pixels = int(cls_arr.size)
    valid_pixels = int(np.sum(valid_mask))
    valid_coverage_pct = round((valid_pixels / max(1, total_pixels)) * 100.0, 2)

    mean_entropy = 0.0
    udm2_available = udm2_path is not None and udm2_path.is_file()
    udm2_snow_pct: Optional[float] = None
    udm2_cloud_pct: Optional[float] = None
    udm2_shadow_pct: Optional[float] = None
    udm2_haze_pct: Optional[float] = None
    udm2_disagreement_pct: Optional[float] = None
    if udm2_available and udm2_path is not None:
        try:
            with rasterio.open(udm2_path) as msrc:
                if msrc.count >= 6:
                    m_win = from_bounds(*cls_bounds, transform=msrc.transform)
                    m_bands = msrc.read(
                        [2, 3, 4, 5, 6],
                        window=m_win,
                        out_shape=(5, cls_arr.shape[0], cls_arr.shape[1]),
                    )
                    m_snow = m_bands[0] > 0
                    m_shadow = m_bands[1] > 0
                    m_haze = (m_bands[2] > 0) | (m_bands[3] > 0)
                    m_cloud = m_bands[4] > 0
                    udm2_snow_pct = round(float(np.mean(m_snow[valid_mask])) * 100.0, 2) if valid_pixels > 0 else 0.0
                    udm2_shadow_pct = round(float(np.mean(m_shadow[valid_mask])) * 100.0, 2) if valid_pixels > 0 else 0.0
                    udm2_haze_pct = round(float(np.mean(m_haze[valid_mask])) * 100.0, 2) if valid_pixels > 0 else 0.0
                    udm2_cloud_pct = round(float(np.mean(m_cloud[valid_mask])) * 100.0, 2) if valid_pixels > 0 else 0.0
                    is_udm2_mode = model_id == "udm2_observation_v1"
                    pred_snow = cls_arr == 1
                    pred_cloud = cls_arr == (2 if is_udm2_mode else 5)
                    disagree = (pred_snow != m_snow) | (pred_cloud != m_cloud)
                    udm2_disagreement_pct = round(float(np.mean(disagree[valid_mask])) * 100.0, 2) if valid_pixels > 0 else 0.0
                else:
                    udm2_available = False
        except Exception:
            udm2_available = False
    mean_entropy: Optional[float] = None
    entropy_available = False
    u_arr: Optional[np.ndarray] = None
    if model_id == "phase6_4_best" and uncertainty_path.is_file():
        with rasterio.open(uncertainty_path) as usrc:
            u_arr = usrc.read(1)
            u_valid = u_arr[valid_mask] if valid_pixels > 0 else u_arr
            u_valid = u_valid[np.isfinite(u_valid)]
            if u_valid.size > 0:
                mean_entropy = round(float(np.mean(u_valid)), 4)
                entropy_available = True

    is_udm2_mode = model_id == "udm2_observation_v1"
    taxonomy = UDM2_OBS_CLASSES if is_udm2_mode else TERRAIN_CLASSES
    color_map = UDM2_OBS_COLORS if is_udm2_mode else TERRAIN_COLORS

    # Raw (unfiltered) class statistics
    raw_class_stats: List[TerrainClassStat] = []
    for idx, cname in enumerate(taxonomy):
        cnt = int(np.sum(cls_arr[valid_mask] == idx)) if valid_pixels > 0 else 0
        pct = round((cnt / max(1, valid_pixels)) * 100.0, 2)
        raw_class_stats.append(
            TerrainClassStat(
                class_id=idx,
                class_name=cname,
                pixel_count=cnt,
                percentage=pct,
                area_km2=round(cnt * pixel_area_km2, 4),
                color_hex=color_map[cname],
            )
        )

    # Uncertainty-filtered class statistics (only when neural probability entropy exists)
    uncertain_mask = (
        (u_arr >= _ABSTENTION_ENTROPY_THRESHOLD)
        if (entropy_available and u_arr is not None)
        else np.zeros_like(valid_mask)
    )
    confident_valid = valid_mask & (~uncertain_mask)
    uncertain_cnt = int(np.sum(valid_mask & uncertain_mask))
    uncertain_pct = round((uncertain_cnt / max(1, valid_pixels)) * 100.0, 2)

    class_stats: List[TerrainClassStat] = []
    snow_pct = 0.0
    cloud_pct = 0.0
    dominant_name = ""
    dominant_pct = 0.0
    for idx, cname in enumerate(taxonomy):
        cnt = int(np.sum(cls_arr[confident_valid] == idx)) if valid_pixels > 0 else 0
        pct = round((cnt / max(1, valid_pixels)) * 100.0, 2)
        area_km2 = round(cnt * pixel_area_km2, 4)
        if pct > dominant_pct:
            dominant_pct = pct
            dominant_name = cname
        if cname in ("snow_ice", "snow"):
            snow_pct = pct
        elif cname == "cloud":
            cloud_pct = pct
        class_stats.append(
            TerrainClassStat(
                class_id=idx,
                class_name=cname,
                pixel_count=cnt,
                percentage=pct,
                area_km2=area_km2,
                color_hex=color_map[cname],
            )
        )

    if not is_udm2_mode:
        class_stats.append(
            TerrainClassStat(
                class_id=6,
                class_name=_ABSTENTION_LABEL,
                pixel_count=uncertain_cnt,
                percentage=uncertain_pct,
                area_km2=round(uncertain_cnt * pixel_area_km2, 4),
                color_hex=_ABSTENTION_COLOR,
            )
        )

    warnings_list: List[str] = []
    if (not is_udm2_mode) and valid_pixels > 0 and dominant_pct >= 90.0:
        warnings_list.append(
            f"Single-class dominance: '{dominant_name}' accounts for {dominant_pct:.1f}% of valid pixels "
            "(Phase 6.4 experimental bias: 10.59% snow precision / 90.0% snow recall)."
        )
    if entropy_available and mean_entropy is not None and mean_entropy >= 0.75:
        warnings_list.append(
            f"High neural prediction uncertainty (mean entropy {mean_entropy:.3f} >= 0.75): "
            "output is highly uncertain and not validated terrain evidence."
        )
    diagnostic_warning: Optional[str] = " ".join(warnings_list) if warnings_list else None

    return TerrainAnalyticsSummary(
        result_key=rkey,
        region_id=region_id,
        scene_id=scene_id,
        acquisition_date=acq_date,
        sensor_type=sensor_type,
        spectral_mode=spectral_mode,
        scope=scope,
        aoi_dims=aoi_dims,
        aoi_bounds_wgs84=aoi_bounds_wgs84,
        full_scene_bounds_wgs84=full_scene_bounds_wgs84,
        aoi_coverage_of_scene_pct=aoi_coverage_of_scene_pct,
        model_id=model_id,
        model_fingerprint=model_fingerprint,
        inference_config=cfg,
        experimental_label="OBSERVATIONAL_UDM2" if is_udm2_mode else "EXPERIMENTAL",
        diagnostic_warning=diagnostic_warning,
        total_valid_pixels=valid_pixels,
        valid_coverage_pct=valid_coverage_pct,
        entropy_available=entropy_available,
        mean_entropy=mean_entropy,
        snow_ice_pct=snow_pct,
        cloud_pct=cloud_pct,
        uncertain_pct=uncertain_pct,
        udm2_available=udm2_available,
        udm2_snow_pct=udm2_snow_pct,
        udm2_cloud_pct=udm2_cloud_pct,
        udm2_shadow_pct=udm2_shadow_pct,
        udm2_haze_pct=udm2_haze_pct,
        udm2_disagreement_pct=udm2_disagreement_pct,
        spectral_diagnostics=spectral_diagnostics,
        elapsed_seconds=round(elapsed_seconds, 2),
        peak_vram_mb=round(peak_vram_mb, 1),
        abstention_config=(
            {
                "mode": "OBSERVATIONAL_UDM2",
                "taxonomy": "udm2_quality_v1",
                "denominator": "valid_pixels",
                "overlap_policy": "exclusive_priority: unknown_unusable(udm1!=0|unflagged) > cloud > heavy_haze > light_haze > shadow > snow > clear",
            }
            if is_udm2_mode
            else {
                "mode": "EXPERIMENTAL",
                "entropy_threshold": _ABSTENTION_ENTROPY_THRESHOLD,
            }
        ),
        class_stats=class_stats,
        raw_class_stats=raw_class_stats,
        classified_cog_path=str(classified_path),
        uncertainty_cog_path=str(uncertainty_path),
        geojson_path=str(geojson_path),
    )


def get_existing_result(
    region_id: str,
    scene_id: Optional[str] = None,
    model_id: Optional[str] = None,
    result_key: Optional[str] = None,
    scope: Optional[InferenceScope] = None,
) -> Optional[TerrainAnalyticsSummary]:
    """Discover published terrain results keyed by (region, scene, model, scope, fingerprint, config)."""
    region_dir = settings.TILES_DIR / region_id
    if not region_dir.is_dir():
        return None

    manifests: List[Path] = []
    if result_key:
        cand = region_dir / result_key / "classification_manifest.json"
        if cand.is_file():
            manifests.append(cand)
    else:
        manifests.extend(
            sorted(
                region_dir.glob("*/classification_manifest.json"),
                key=lambda p: (0 if "__full_scene_" in p.parent.name else 1, -p.stat().st_mtime),
            )
        )

    for mpath in manifests:
        if mpath.parent.name.startswith("_staging_"):
            continue
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        m_cfg = manifest.get("inference_config") or {}
        if m_cfg.get("preprocessing_version") != _PREPROCESSING_VERSION:
            # Skip obsolete pre-ImageNet-fix results while preserving files on disk for audit
            continue
        m_scene = manifest.get("scene_id", "unknown")
        m_model = manifest.get("model_id", "phase6_4_best")
        m_scope = manifest.get("scope", "quick_preview")
        if scene_id and m_scene != scene_id:
            continue
        if model_id and m_model != model_id:
            continue
        if scope and m_scope != scope:
            continue

        out_dir = mpath.parent
        classified_path = Path(manifest.get("classified_cog_path", out_dir / "classified_terrain.tif"))
        uncertainty_path = Path(manifest.get("uncertainty_cog_path", out_dir / "terrain_uncertainty.tif"))
        geojson_path = Path(manifest.get("geojson_path", out_dir / "snow_contours.geojson"))
        if not classified_path.is_file():
            continue

        return compute_analytics_from_outputs(
            region_id=region_id,
            scene_id=m_scene,
            model_id=m_model,
            classified_path=classified_path,
            uncertainty_path=uncertainty_path,
            geojson_path=geojson_path,
            result_key=manifest.get("result_key", out_dir.name),
            model_fingerprint=manifest.get("model_fingerprint", "phase64"),
            inference_config=manifest.get("inference_config"),
            scope=m_scope,
            aoi_dims=manifest.get("aoi_dims", "512x512"),
            elapsed_seconds=float(manifest.get("elapsed_seconds", 0.0)),
            peak_vram_mb=float(manifest.get("peak_vram_mb", 0.0)),
            spectral_diagnostics=manifest.get("spectral_diagnostics"),
        )
    return None


def _prepare_scope_input(
    tif_path: Path,
    staging_dir: Path,
    scope: InferenceScope,
    preview_size: int,
    aoi_bbox: Optional[List[float]],
) -> Tuple[Path, str]:
    """Prepare bounded AOI input GeoTIFF for quick_preview/selected_area, or return full scene path."""
    if scope == "full_scene":
        with rasterio.open(tif_path) as src:
            return tif_path, f"{src.width}x{src.height}"

    with rasterio.open(tif_path) as src:
        if scope == "quick_preview":
            w = min(src.width, preview_size)
            h = min(src.height, preview_size)
            col_off = max(0, (src.width - w) // 2)
            row_off = max(0, (src.height - h) // 2)
            win = Window(col_off, row_off, w, h)
        else:
            if not aoi_bbox or len(aoi_bbox) != 4:
                raise ValueError("aoi_bbox [west, south, east, north] is required for selected_area scope.")
            left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *aoi_bbox)
            raw_win = from_bounds(left, bottom, right, top, transform=src.transform)
            col_off = max(0, int(math.floor(raw_win.col_off)))
            row_off = max(0, int(math.floor(raw_win.row_off)))
            w = max(224, min(src.width - col_off, int(math.ceil(raw_win.width))))
            h = max(224, min(src.height - row_off, int(math.ceil(raw_win.height))))
            win = Window(col_off, row_off, w, h)

        aoi_path = staging_dir / "aoi_input.tif"
        prof = src.profile.copy()
        prof.update(width=int(win.width), height=int(win.height), transform=src.window_transform(win))
        with rasterio.open(aoi_path, "w", **prof) as dst:
            dst.write(src.read(window=win))
        return aoi_path, f"{int(win.width)}x{int(win.height)}"


def _run_job(job_id: str, req: TerrainAnalyzeRequest, cancel_event: threading.Event) -> None:
    t0 = time.monotonic()
    staging_dir: Optional[Path] = None
    try:
        with _LOCK:
            _JOBS[job_id].stage = "resource_validation"
            _JOBS[job_id].status = "RUNNING"
            _JOBS[job_id].progress_pct = 5
            _JOBS[job_id].message = "Running resource preflight checks..."

        pre = run_preflight(req.scene_id, req.scope, req.preview_size, req.aoi_bbox)
        if not pre.feasible:
            raise RuntimeError(pre.blocking_reason or "Preflight resource check failed.")

        _, tif_path, _ = resolve_scene_paths(req.scene_id)
        if tif_path is None:
            raise FileNotFoundError(f"GeoTIFF for scene '{req.scene_id}' not found on disk.")
        if not _PHASE6_4_CKPT.is_file():
            raise FileNotFoundError("No compatible trained checkpoint found on disk.")

        with _LOCK:
            _JOBS[job_id].stage = "checkpoint_loading"
            _JOBS[job_id].progress_pct = 12
            _JOBS[job_id].total_windows = pre.estimated_windows
            _JOBS[job_id].message = "Verifying checkpoint fingerprint & loading model..."

        fp = _checkpoint_fingerprint(_PHASE6_4_CKPT)
        cfg = {
            "preprocessing_version": _PREPROCESSING_VERSION,
            "temperature": 2.3315,
            "snow_threshold": 0.34,
            "version": _INFERENCE_CONFIG_VERSION,
        }

        staging_dir = settings.TILES_DIR / req.region_id / f"_staging_{job_id}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        with _LOCK:
            _JOBS[job_id].stage = "raster_window_extraction"
            _JOBS[job_id].progress_pct = 18
            _JOBS[job_id].message = f"Preparing {req.scope} raster scope..."

        input_tif, aoi_dims = _prepare_scope_input(
            tif_path, staging_dir, req.scope, req.preview_size, req.aoi_bbox
        )
        rkey = build_result_key(
            req.scene_id, req.model_id, fp, req.scope, aoi_dims, cfg["temperature"], cfg["snow_threshold"]
        )

        def on_progress(stage_name: str, done_w: int, tot_w: int) -> None:
            elapsed = time.monotonic() - t0
            pct = 20 + int((done_w / max(1, tot_w)) * 55)
            eta = (elapsed / max(1, done_w)) * max(0, tot_w - done_w) if done_w > 0 else None
            with _LOCK:
                _JOBS[job_id].stage = "swin_inference"
                _JOBS[job_id].completed_windows = done_w
                _JOBS[job_id].total_windows = tot_w
                _JOBS[job_id].progress_pct = min(75, pct)
                _JOBS[job_id].elapsed_seconds = round(elapsed, 2)
                _JOBS[job_id].eta_seconds = round(eta, 1) if eta is not None else None
                _JOBS[job_id].message = f"Streaming inference ({done_w}/{tot_w} windows)..."

        spectral_diag: Optional[dict] = None
        if req.model_id == "spectral_physics_v1":
            summary, spectral_diag = run_spectral_physics_inference(
                scene_path=input_tif,
                output_dir=staging_dir,
                progress_callback=on_progress,
                cancel_event=cancel_event,
            )
        elif req.model_id == "udm2_observation_v1":
            _, _, udm2_p = resolve_scene_paths(req.scene_id)
            if udm2_p is None or not udm2_p.is_file():
                raise RuntimeError(
                    f"No aligned UDM2 mask exists for '{req.scene_id}'. Select a SuperDove strip (+ UDM2) to run UDM2 Observational Assessment."
                )
            summary, spectral_diag = run_udm2_observational_assessment(
                scene_path=input_tif,
                udm2_path=udm2_p,
                output_dir=staging_dir,
            )
        else:
            engine = GeospatialInferenceEngine(model_checkpoint=str(_PHASE6_4_CKPT), batch_size=16)
            summary = engine.run_scene_inference(
                scene_path=input_tif,
                output_dir=staging_dir,
                progress_callback=on_progress,
                cancel_event=cancel_event,
            )

        if cancel_event.is_set():
            raise InterruptedError("Inference cancelled.")

        with _LOCK:
            _JOBS[job_id].stage = "tile_and_stats"
            _JOBS[job_id].progress_pct = 85
            _JOBS[job_id].elapsed_seconds = round(time.monotonic() - t0, 2)
            _JOBS[job_id].peak_vram_mb = round(summary.peak_vram_mb, 1)
            _JOBS[job_id].message = "Generating Web Mercator Slippy tiles & analytics..."

        tiler = TileGenerator(
            color_table=UDM2_TILE_COLOR_TABLE if req.model_id == "udm2_observation_v1" else None
        )
        tiler.generate_tiles(summary.classified_raster_path, staging_dir, min_zoom=11, max_zoom=14)

        # Atomic publish into final result_key directory
        final_dir = settings.TILES_DIR / req.region_id / rkey
        if final_dir.exists():
            shutil.rmtree(final_dir, ignore_errors=True)
        staging_dir.rename(final_dir)
        staging_dir = None

        classified_cog = final_dir / Path(summary.classified_raster_path).name
        uncertainty_cog = final_dir / Path(summary.uncertainty_raster_path).name
        geojson_path = final_dir / "snow_contours.geojson"

        manifest_path = final_dir / "classification_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "result_key": rkey,
                    "region_id": req.region_id,
                    "scene_id": req.scene_id,
                    "model_id": req.model_id,
                    "model_fingerprint": fp,
                    "scope": req.scope,
                    "aoi_dims": aoi_dims,
                    "inference_config": cfg,
                    "elapsed_seconds": round(summary.elapsed_seconds, 2),
                    "peak_vram_mb": round(summary.peak_vram_mb, 1),
                    "spectral_diagnostics": spectral_diag,
                    "classified_cog_path": str(classified_cog),
                    "uncertainty_cog_path": str(uncertainty_cog),
                    "geojson_path": str(geojson_path),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        analytics = compute_analytics_from_outputs(
            region_id=req.region_id,
            scene_id=req.scene_id,
            model_id=req.model_id,
            classified_path=classified_cog,
            uncertainty_path=uncertainty_cog,
            geojson_path=geojson_path,
            result_key=rkey,
            model_fingerprint=fp,
            inference_config=cfg,
            scope=req.scope,
            aoi_dims=aoi_dims,
            elapsed_seconds=summary.elapsed_seconds,
            peak_vram_mb=summary.peak_vram_mb,
            spectral_diagnostics=spectral_diag,
        )

        with _LOCK:
            _JOBS[job_id].status = "COMPLETED"
            _JOBS[job_id].stage = "result_ready"
            _JOBS[job_id].progress_pct = 100
            _JOBS[job_id].eta_seconds = 0.0
            _JOBS[job_id].elapsed_seconds = round(time.monotonic() - t0, 2)
            _JOBS[job_id].message = "Terrain analysis & tile generation complete."
            _JOBS[job_id].analytics = analytics

    except InterruptedError:
        with _LOCK:
            _JOBS[job_id].status = "CANCELLED"
            _JOBS[job_id].stage = "cancelled"
            _JOBS[job_id].elapsed_seconds = round(time.monotonic() - t0, 2)
            _JOBS[job_id].message = "Job cancelled and staging cleaned up."
    except Exception as exc:
        with _LOCK:
            _JOBS[job_id].status = "FAILED"
            _JOBS[job_id].stage = "failed"
            _JOBS[job_id].error = str(exc)
            _JOBS[job_id].elapsed_seconds = round(time.monotonic() - t0, 2)
            _JOBS[job_id].message = f"Failed: {exc}"
    finally:
        if staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def start_terrain_job(req: TerrainAnalyzeRequest) -> TerrainJobStatus:
    with _LOCK:
        for existing in _JOBS.values():
            if existing.status in ("QUEUED", "RUNNING"):
                raise RuntimeError(
                    f"Another GPU inference job ({existing.job_id}) is already active. Wait or cancel it first."
                )

        job_id = f"trn-{uuid.uuid4().hex[:8]}"
        cancel_event = threading.Event()
        job = TerrainJobStatus(
            job_id=job_id,
            status="QUEUED",
            stage="resource_validation",
            progress_pct=2,
            message="Queued terrain inference job.",
            region_id=req.region_id,
            scene_id=req.scene_id,
            model_id=req.model_id,
            scope=req.scope,
        )
        _JOBS[job_id] = job
        _CANCEL_EVENTS[job_id] = cancel_event

    t = threading.Thread(target=_run_job, args=(job_id, req, cancel_event), daemon=True)
    t.start()
    return job


def get_terrain_job(job_id: str) -> TerrainJobStatus:
    with _LOCK:
        if job_id not in _JOBS:
            raise KeyError(f"Terrain job '{job_id}' not found")
        return _JOBS[job_id]


def cancel_terrain_job(job_id: str) -> TerrainJobStatus:
    with _LOCK:
        if job_id not in _JOBS:
            raise KeyError(f"Terrain job '{job_id}' not found")
        _CANCEL_EVENTS[job_id].set()
        if _JOBS[job_id].status in ("QUEUED", "RUNNING"):
            _JOBS[job_id].status = "CANCELLED"
            _JOBS[job_id].stage = "cancelled"
            _JOBS[job_id].message = "Cancellation requested."
        return _JOBS[job_id]


def export_analytics_csv(
    region_id: str,
    scene_id: Optional[str] = None,
    model_id: Optional[str] = None,
    result_key: Optional[str] = None,
) -> str:
    summary = get_existing_result(
        region_id, scene_id=scene_id, model_id=model_id, result_key=result_key
    )
    if summary is None:
        raise KeyError(f"No terrain analysis results found for '{region_id}'")
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "result_key",
            "region_id",
            "scene_id",
            "scope",
            "aoi_dims",
            "model_id",
            "model_fingerprint",
            "experimental_label",
            "class_id",
            "class_name",
            "pixel_count",
            "percentage",
            "area_km2",
        ]
    )
    for st in summary.class_stats:
        writer.writerow(
            [
                summary.result_key,
                summary.region_id,
                summary.scene_id,
                summary.scope,
                summary.aoi_dims,
                summary.model_id,
                summary.model_fingerprint,
                summary.experimental_label,
                st.class_id,
                st.class_name,
                st.pixel_count,
                st.percentage,
                st.area_km2,
            ]
        )
    return buf.getvalue()
