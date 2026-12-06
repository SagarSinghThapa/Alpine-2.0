"""
Alpine Explorer 2.0 - Batch Quality Manifest Generator & Atmospheric Auditor.

Slices satellite rasters into 224x224 patch grids, evaluates PlanetScope UDM2
atmospheric quality using UDM2Processor, categorizes patches into functional data
pools (clean terrain, snow candidate, cloud training pool, mixed snow/cloud,
rejected), and emits versioned JSON/CSV manifests and statistical reports.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
import rasterio
from rasterio.windows import Window

from alpine_explorer.core.dataset_registry import DatasetRegistry, resolve_data_path
from alpine_explorer.core.geospatial_loader import WorkerHandleCache
from alpine_explorer.core.udm2_processor import (
    QualityPool,
    UDM2Processor,
    UDM2QualityPolicy,
)


def generate_patch_manifest(
    output_dir: Path,
    policy: Optional[UDM2QualityPolicy] = None,
    patch_size: int = 224,
    stride: int = 224,
    include_composites: bool = False,
) -> Dict[str, Any]:
    """
    Generates versioned patch manifest and statistical quality report across
    registered PlanetScope SuperDove strips (and optionally composites).
    """
    start_time = time.time()
    policy = policy or UDM2QualityPolicy()
    cache = WorkerHandleCache(max_handles=6)
    processor = UDM2Processor(policy=policy, handle_cache=cache)

    repo_root = Path(__file__).resolve().parent.parent.parent
    scenes_json = repo_root / "alpine_explorer" / "data" / "registry" / "scenes.json"
    strips_json = repo_root / "alpine_explorer" / "data" / "registry" / "strips.json"

    registry = DatasetRegistry.load_from_json(scenes_json, strips_json)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_manifest_path = output_dir / "patch_manifest_v2.json"
    csv_manifest_path = output_dir / "patch_manifest_v2.csv"
    report_path = output_dir / "quality_report_v2.json"

    records: List[Dict[str, Any]] = []
    per_scene_stats: Dict[str, Dict[str, Any]] = {}
    pool_counts: Dict[str, int] = {p.value: 0 for p in QualityPool}
    mixed_count = 0

    # Target assets: 9 SuperDove strips
    targets: List[Dict[str, Any]] = []
    for strip_id, strip in registry.strips.items():
        targets.append({
            "scene_id": strip.scene_id,
            "strip_id": strip_id,
            "city": strip.city,
            "acquisition_date": strip.acquisition_date,
            "sensor_model": getattr(strip, "sensor_model", "PlanetScope SuperDove"),
            "image_relative_path": strip.image_relative_path,
            "udm2_relative_path": strip.udm2_relative_path,
            "is_strip": True,
        })

    if include_composites:
        for scene_name, scene in registry.scenes.items():
            if scene.exclude_from_splits:
                continue
            targets.append({
                "scene_id": scene.scene_id,
                "strip_id": None,
                "city": scene.city,
                "acquisition_date": scene.acquisition_date,
                "sensor_model": scene.sensor_model,
                "image_relative_path": scene.relative_path,
                "udm2_relative_path": scene.udm2_path,
                "is_strip": False,
            })

    total_valid_fractions = []
    total_cloud_fractions = []
    total_snow_fractions = []
    total_shadow_fractions = []
    total_haze_fractions = []
    total_nodata_fractions = []

    print(f"Beginning patch extraction across {len(targets)} targets (patch_size={patch_size}, stride={stride})...")

    for target in targets:
        scene_id = target["scene_id"]
        img_rel = target["image_relative_path"]
        udm_rel = target["udm2_relative_path"]

        abs_img = resolve_data_path(img_rel)
        abs_udm = resolve_data_path(udm_rel) if udm_rel else None

        img_src = cache.get(abs_img)
        width, height = img_src.width, img_src.height
        crs_str = str(img_src.crs)

        scene_patches = 0
        scene_pool_counts: Dict[str, int] = {p.value: 0 for p in QualityPool}

        for y in range(0, height - patch_size + 1, stride):
            for x in range(0, width - patch_size + 1, stride):
                window = Window(col_off=x, row_off=y, width=patch_size, height=patch_size)
                patch_transform = rasterio.windows.transform(window, img_src.transform)
                b = rasterio.windows.bounds(window, img_src.transform)

                patch_id = f"{scene_id}_{x}_{y}"

                metrics = processor.get_patch_quality(
                    image_path=abs_img,
                    udm2_path_or_none=abs_udm,
                    x=x,
                    y=y,
                    patch_size=patch_size,
                )

                pool_counts[metrics.pool.value] += 1
                scene_pool_counts[metrics.pool.value] += 1
                if metrics.is_mixed_snow_cloud:
                    mixed_count += 1

                total_valid_fractions.append(metrics.valid_fraction)
                total_nodata_fractions.append(metrics.nodata_fraction)
                if metrics.cloud_fraction is not None:
                    total_cloud_fractions.append(metrics.cloud_fraction)
                if metrics.snow_fraction is not None:
                    total_snow_fractions.append(metrics.snow_fraction)
                if metrics.shadow_fraction is not None:
                    total_shadow_fractions.append(metrics.shadow_fraction)
                if metrics.haze_fraction is not None:
                    total_haze_fractions.append(metrics.haze_fraction)

                # Candidate type tagging
                if metrics.pool == QualityPool.ACCEPTED_SNOW_CANDIDATE:
                    candidate_type = "SNOW_CANDIDATE"
                elif metrics.pool == QualityPool.CLOUD_TRAINING_POOL:
                    candidate_type = "CLOUD_CANDIDATE"
                elif metrics.pool == QualityPool.ACCEPTED_CLEAR:
                    candidate_type = "CLEAR_TERRAIN"
                elif metrics.pool == QualityPool.MIXED_UNCERTAIN_POOL:
                    candidate_type = "MIXED_UNCERTAIN"
                elif metrics.pool == QualityPool.UNVERIFIED_COMPOSITE_POOL:
                    candidate_type = "UNVERIFIED_COMPOSITE"
                else:
                    candidate_type = "REJECTED_NODATA"

                record = {
                    "patch_id": patch_id,
                    "scene_id": scene_id,
                    "city": target["city"],
                    "acquisition_date": target["acquisition_date"],
                    "sensor_model": target["sensor_model"],
                    "image_path": img_rel,
                    "udm2_path": udm_rel,
                    "x": x,
                    "y": y,
                    "width": patch_size,
                    "height": patch_size,
                    "crs": crs_str,
                    "left": round(float(b[0]), 3),
                    "bottom": round(float(b[1]), 3),
                    "right": round(float(b[2]), 3),
                    "top": round(float(b[3]), 3),
                    "transform": [
                        round(float(patch_transform.a), 4),
                        round(float(patch_transform.b), 4),
                        round(float(patch_transform.c), 4),
                        round(float(patch_transform.d), 4),
                        round(float(patch_transform.e), 4),
                        round(float(patch_transform.f), 4),
                    ],
                    "valid_fraction": round(metrics.valid_fraction, 5),
                    "cloud_fraction": round(metrics.cloud_fraction, 5) if metrics.cloud_fraction is not None else None,
                    "snow_fraction": round(metrics.snow_fraction, 5) if metrics.snow_fraction is not None else None,
                    "shadow_fraction": round(metrics.shadow_fraction, 5) if metrics.shadow_fraction is not None else None,
                    "haze_fraction": round(metrics.haze_fraction, 5) if metrics.haze_fraction is not None else None,
                    "nodata_fraction": round(metrics.nodata_fraction, 5),
                    "mean_confidence": round(metrics.mean_confidence, 2) if metrics.mean_confidence is not None else None,
                    "quality_status": metrics.quality_status,
                    "pool": metrics.pool.value,
                    "candidate_type": candidate_type,
                    "is_mixed_snow_cloud": metrics.is_mixed_snow_cloud,
                    "snow_cloud_ratio": round(metrics.snow_cloud_ratio, 4) if metrics.snow_cloud_ratio is not None and not math.isinf(metrics.snow_cloud_ratio) else ("inf" if metrics.snow_cloud_ratio is not None and math.isinf(metrics.snow_cloud_ratio) else None),
                    "has_udm2": metrics.has_udm2,
                    "human_label": None,
                    "split": "UNASSIGNED",
                }
                records.append(record)
                scene_patches += 1

        per_scene_stats[scene_id] = {
            "total_patches": scene_patches,
            "pool_breakdown": scene_pool_counts,
        }
        print(f"  Processed {scene_id}: {scene_patches} patches.")

    cache.close()
    elapsed = round(time.time() - start_time, 2)

    # 1. Write JSON Manifest
    print(f"Writing {len(records)} records to {json_manifest_path}...")
    with open(json_manifest_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    # 2. Write CSV Manifest
    print(f"Writing {len(records)} records to {csv_manifest_path}...")
    fieldnames = list(records[0].keys())
    # Flatten transform field for CSV
    with open(csv_manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            row_copy = dict(r)
            row_copy["transform"] = ",".join(str(v) for v in row_copy["transform"])
            writer.writerow(row_copy)

    # 3. Write Quality Report
    report_data = {
        "generated_at": datetime.now().isoformat(),
        "elapsed_seconds": elapsed,
        "total_patches": len(records),
        "policy": {
            "min_valid_fraction": policy.min_valid_fraction,
            "max_cloud_fraction": policy.max_cloud_fraction,
            "max_shadow_fraction": policy.max_shadow_fraction,
            "max_haze_fraction": policy.max_haze_fraction,
            "min_snow_fraction_for_candidate": policy.min_snow_fraction_for_candidate,
            "min_cloud_fraction_for_cloud_pool": policy.min_cloud_fraction_for_cloud_pool,
            "max_nodata_fraction": policy.max_nodata_fraction,
            "mixed_snow_threshold": policy.mixed_snow_threshold,
            "mixed_cloud_threshold": policy.mixed_cloud_threshold,
        },
        "pool_breakdown": pool_counts,
        "pool_percentages": {
            k: round(v / len(records) * 100.0, 2) for k, v in pool_counts.items()
        },
        "atmospheric_averages": {
            "mean_valid_fraction": round(float(np.mean(total_valid_fractions)), 4),
            "mean_nodata_fraction": round(float(np.mean(total_nodata_fractions)), 4),
            "mean_cloud_fraction": round(float(np.mean(total_cloud_fractions)), 4) if total_cloud_fractions else None,
            "mean_snow_fraction": round(float(np.mean(total_snow_fractions)), 4) if total_snow_fractions else None,
            "mean_shadow_fraction": round(float(np.mean(total_shadow_fractions)), 4) if total_shadow_fractions else None,
            "mean_haze_fraction": round(float(np.mean(total_haze_fractions)), 4) if total_haze_fractions else None,
        },
        "mixed_snow_cloud_count": mixed_count,
        "scenes_audited": len(targets),
        "per_scene_breakdown": per_scene_stats,
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    print(f"\n===== QUALITY MANIFEST GENERATION COMPLETE =====")
    print(f"Total Patches:        {len(records)}")
    print(f"Elapsed Time:         {elapsed} s")
    print(f"Throughput:           {round(len(records) / max(0.1, elapsed), 1)} patches/sec")
    print(f"Pool Breakdown:")
    for pool_name, count in pool_counts.items():
        pct = round(count / len(records) * 100.0, 2)
        print(f"  - {pool_name:28s}: {count:6d} ({pct:5.1f}%)")
    print(f"Mixed Snow/Cloud:     {mixed_count}")
    print(f"Report written to:    {report_path}")

    return report_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate versioned patch manifest and quality report.")
    parser.add_argument("--output-dir", type=str, default="alpine_explorer/data/manifests", help="Output directory for manifests.")
    parser.add_argument("--include-composites", action="store_true", help="Include registered composites in addition to strips.")
    parser.add_argument("--patch-size", type=int, default=224, help="Patch size in pixels.")
    parser.add_argument("--stride", type=int, default=224, help="Grid stride in pixels.")
    args = parser.parse_args()

    generate_patch_manifest(
        output_dir=Path(args.output_dir),
        patch_size=args.patch_size,
        stride=args.stride,
        include_composites=args.include_composites,
    )
