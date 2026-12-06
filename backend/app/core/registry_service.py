from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

from rasterio.warp import transform_bounds

from alpine_explorer.config import HILL_STATIONS
from backend.app.schemas.regions import (
    GeoPoint,
    SceneAcquisition,
    StudyRegionMetadata,
)

_REGISTRY_DIR = (
    Path(__file__).resolve().parents[3] / "alpine_explorer" / "data" / "registry"
)
_SCENES_PATH = _REGISTRY_DIR / "scenes.json"
_STRIPS_PATH = _REGISTRY_DIR / "strips.json"

_CANONICAL_STUDY_ORDER = ["Manali", "Munsyari", "Darjeeling", "Ooty"]

_CITY_TO_CANONICAL: Dict[str, str] = {
    "manali": "Manali",
    "munsyari": "Munsyari",
    "darjeeling": "Darjeeling",
    "ooty": "Ooty",
}

_CLIMATE_BASELINE_REGIONS = {"Manali"}


@lru_cache(maxsize=1)
def get_study_regions() -> List[StudyRegionMetadata]:
    """Load satellite study regions from BOTH Phase 1 registries (scenes.json + strips.json)."""
    if not _SCENES_PATH.exists():
        raise FileNotFoundError(f"Phase 1 canonical registry not found: {_SCENES_PATH}")

    grouped: Dict[str, List[SceneAcquisition]] = {k: [] for k in _CANONICAL_STUDY_ORDER}

    # 1. Load 17 historical composites
    raw_scenes = json.loads(_SCENES_PATH.read_text(encoding="utf-8"))
    for entry in raw_scenes.values():
        canonical = _CITY_TO_CANONICAL.get(str(entry.get("city", "")).strip().lower())
        if not canonical:
            continue
        b = entry["bounds"]
        west, south, east, north = transform_bounds(
            entry["crs"],
            "EPSG:4326",
            float(b["left"]),
            float(b["bottom"]),
            float(b["right"]),
            float(b["top"]),
        )
        grouped[canonical].append(
            SceneAcquisition(
                scene_id=entry["scene_id"],
                filename=entry["filename"],
                asset_type="composite",
                year=int(entry["year"]),
                month=int(entry["month"]),
                acquisition_date=entry.get("acquisition_date")
                or entry.get("filename_date")
                or f"{entry['year']}-{entry['month']:02d}",
                date_provenance=entry.get("date_provenance", "filename_inferred"),
                bands=int(entry["bands"]),
                crs=entry["crs"],
                bbox_wgs84=[round(west, 5), round(south, 5), round(east, 5), round(north, 5)],
                has_udm2=bool(entry.get("has_udm2", False)),
                is_duplicate=bool(entry.get("is_duplicate", False)),
                exclude_from_splits=bool(entry.get("exclude_from_splits", False)),
            )
        )

    # 2. Load all 9 SuperDove 8-band strips (with aligned UDM2 masks)
    if _STRIPS_PATH.exists():
        raw_strips = json.loads(_STRIPS_PATH.read_text(encoding="utf-8"))
        for entry in raw_strips.values():
            canonical = _CITY_TO_CANONICAL.get(str(entry.get("city", "")).strip().lower())
            if not canonical:
                continue
            b = entry["bounds"]
            west, south, east, north = transform_bounds(
                entry["crs"],
                "EPSG:4326",
                float(b["left"]),
                float(b["bottom"]),
                float(b["right"]),
                float(b["top"]),
            )
            acq_date = str(entry.get("acquisition_date") or "2026-01-01")
            parts = acq_date.split("-")
            yr = int(parts[0]) if len(parts) >= 1 and parts[0].isdigit() else 2026
            mo = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 1
            grouped[canonical].append(
                SceneAcquisition(
                    scene_id=entry["scene_id"],
                    filename=entry["image_relative_path"].split("/")[-1],
                    asset_type="superdove_strip",
                    year=yr,
                    month=mo,
                    acquisition_date=acq_date,
                    date_provenance=entry.get("date_provenance", "archive_manifest"),
                    bands=int(entry["bands"]),
                    crs=entry["crs"],
                    bbox_wgs84=[round(west, 5), round(south, 5), round(east, 5), round(north, 5)],
                    has_udm2=bool(entry.get("udm2_aligned", False)),
                    is_duplicate=False,
                    exclude_from_splits=bool(entry.get("exclude_from_splits", False)),
                )
            )

    results: List[StudyRegionMetadata] = []
    for canonical in _CANONICAL_STUDY_ORDER:
        scenes = sorted(
            grouped[canonical],
            key=lambda s: (0 if s.asset_type == "composite" else 1, s.year, s.month, s.scene_id),
        )
        hs = HILL_STATIONS.get(canonical, {})

        if scenes:
            min_w = min(s.bbox_wgs84[0] for s in scenes)
            min_s = min(s.bbox_wgs84[1] for s in scenes)
            max_e = max(s.bbox_wgs84[2] for s in scenes)
            max_n = max(s.bbox_wgs84[3] for s in scenes)
            bbox = [round(min_w, 5), round(min_s, 5), round(max_e, 5), round(max_n, 5)]
            center = GeoPoint(
                lat=round((min_s + max_n) / 2.0, 5),
                lon=round((min_w + max_e) / 2.0, 5),
            )
        else:
            lat = float(hs.get("lat", 32.2396))
            lon = float(hs.get("lon", 77.1887))
            bbox = [lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05]
            center = GeoPoint(lat=lat, lon=lon)

        results.append(
            StudyRegionMetadata(
                region_id=canonical,
                name=canonical,
                state=str(hs.get("state", "")),
                elevation_m=int(hs.get("elevation", 2000)),
                center=center,
                bbox_wgs84=bbox,
                scene_count=len(scenes),
                has_climate_baseline=canonical in _CLIMATE_BASELINE_REGIONS,
                scenes=scenes,
            )
        )

    return results


def get_study_region_map() -> Dict[str, StudyRegionMetadata]:
    """Return canonical study regions indexed by region_id."""
    return {r.region_id: r for r in get_study_regions()}
