"""
Alpine Explorer 2.0 - Dataset Registry and Acquisition Provenance Module.

Provides strongly-typed, immutable Pydantic v2 schemas for PlanetScope composite
scenes and SuperDove acquisition strips. Implements fast Rasterio header inspection,
streaming cryptographic SHA256 integrity verification, portable path resolution,
and duplicate isolation to prevent data leakage across dataset splits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import rasterio
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ─────────────────────────────────────────────────────────────────────────────
# Enums and Value Objects
# ─────────────────────────────────────────────────────────────────────────────

class DateProvenance(str, Enum):
    """Source provenance of the acquisition or catalog date."""
    ARCHIVE_MANIFEST = "archive_manifest"
    EXIF_METADATA = "exif_metadata"
    FILENAME_INFERRED = "filename_inferred"
    UNKNOWN = "unknown"


class BoundingBox(BaseModel):
    """Spatial bounding box in dataset native CRS units (UTM meters)."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    left: float
    bottom: float
    right: float
    top: float

    def to_tuple(self) -> Tuple[float, float, float, float]:
        return (self.left, self.bottom, self.right, self.top)


class RasterHeader(BaseModel):
    """Lightweight raster header metadata extracted without reading pixels."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    bands: int
    width: int
    height: int
    crs: str
    transform: Tuple[float, float, float, float, float, float]
    bounds: BoundingBox
    dtype: str = "uint16"


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Records (Immutable)
# ─────────────────────────────────────────────────────────────────────────────

class SceneRecord(BaseModel):
    """Metadata record for a historical composite scene."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    scene_id: str
    filename: str
    relative_path: str
    city: str
    year: int = 2026
    month: Optional[int] = Field(default=None, ge=1, le=12)
    bands: int
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    crs: str
    transform: Tuple[float, float, float, float, float, float]
    bounds: BoundingBox
    sha256: str
    has_udm2: bool = False
    udm2_path: Optional[str] = None
    udm2_sha256: Optional[str] = None
    is_duplicate: bool = False
    duplicate_of: Optional[str] = None
    exclude_from_splits: bool = False
    acquisition_date: Optional[str] = None
    filename_date: Optional[str] = None
    date_provenance: DateProvenance = DateProvenance.UNKNOWN
    sensor_model: Optional[str] = None
    pixel_resolution_m: float = 3.0
    split: str = "UNASSIGNED"

    @property
    def left(self) -> float:
        return self.bounds.left

    @property
    def bottom(self) -> float:
        return self.bounds.bottom

    @property
    def right(self) -> float:
        return self.bounds.right

    @property
    def top(self) -> float:
        return self.bounds.top

    @property
    def path(self) -> str:
        return self.relative_path

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, v: str) -> str:
        clean = v.lower().strip()
        if not re.match(r"^[0-9a-f]{64}$", clean):
            raise ValueError(f"Invalid SHA256 hex digest: {v}")
        return clean

    @field_validator("udm2_sha256")
    @classmethod
    def validate_udm2_sha256(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.lower().strip()
        if not re.match(r"^[0-9a-f]{64}$", clean):
            raise ValueError(f"Invalid UDM2 SHA256 hex digest: {v}")
        return clean

    @field_validator("bands")
    @classmethod
    def validate_bands(cls, v: int) -> int:
        if v not in (4, 8):
            raise ValueError(f"Bands must be 4 or 8, got {v}")
        return v

    @model_validator(mode="after")
    def validate_duplicate_consistency(self) -> "SceneRecord":
        if self.is_duplicate and not self.duplicate_of:
            raise ValueError("Duplicate record must specify duplicate_of target scene")
        if not self.is_duplicate and self.duplicate_of:
            raise ValueError("Non-duplicate record cannot have duplicate_of target")
        return self


class StripRecord(BaseModel):
    """Metadata record for a PlanetScope SuperDove acquisition strip."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    strip_id: str
    scene_id: str
    city: str
    acquisition_date: str
    date_provenance: DateProvenance = DateProvenance.ARCHIVE_MANIFEST
    image_relative_path: str
    udm2_relative_path: str
    bands: int = 8
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    crs: str
    transform: Tuple[float, float, float, float, float, float]
    bounds: BoundingBox
    image_sha256: str
    udm2_sha256: str
    udm2_aligned: bool = True
    exclude_from_splits: bool = False
    split: str = "UNASSIGNED"
    label_status: str = "UNLABELLED"

    @property
    def left(self) -> float:
        return self.bounds.left

    @property
    def bottom(self) -> float:
        return self.bounds.bottom

    @property
    def right(self) -> float:
        return self.bounds.right

    @property
    def top(self) -> float:
        return self.bounds.top

    @property
    def image_path(self) -> str:
        return self.image_relative_path

    @property
    def udm2_path(self) -> str:
        return self.udm2_relative_path

    @field_validator("image_sha256", "udm2_sha256")
    @classmethod
    def validate_sha256(cls, v: str) -> str:
        clean = v.lower().strip()
        if not re.match(r"^[0-9a-f]{64}$", clean):
            raise ValueError(f"Invalid SHA256 hex digest: {v}")
        return clean

    @field_validator("bands")
    @classmethod
    def validate_bands(cls, v: int) -> int:
        if v != 8:
            raise ValueError(f"SuperDove strips must have 8 bands, got {v}")
        return v


# ─────────────────────────────────────────────────────────────────────────────
# Utility Functions
# ─────────────────────────────────────────────────────────────────────────────

def resolve_data_path(
    relative_path: Union[str, Path],
    data_dir: Optional[Union[str, Path]] = None
) -> Path:
    """
    Resolves a relative dataset path against ALPINE_DATA_DIR.
    
    Guarantees no duplicated 'satellite_data/' segments even if relative_path
    contains 'satellite_data/'.
    """
    if data_dir is not None:
        base = Path(data_dir).resolve()
    else:
        env_val = os.getenv("ALPINE_DATA_DIR")
        if env_val:
            base = Path(env_val).resolve()
        else:
            # Default: repo_root / alpine_explorer / satellite_data
            repo_root = Path(__file__).resolve().parent.parent.parent
            base = repo_root / "alpine_explorer" / "satellite_data"

    clean_rel = str(relative_path).strip().replace("\\", "/").lstrip("/")
    if clean_rel.startswith("satellite_data/"):
        clean_rel = clean_rel[len("satellite_data/"):].lstrip("/")

    return (base / clean_rel).resolve()


def inspect_raster_header(file_path: Path) -> RasterHeader:
    """
    Reads raster metadata without decoding raster pixels.
    Typically executes in ~1-15ms.
    """
    with rasterio.open(file_path) as src:
        crs_str = src.crs.to_string() if src.crs else "UNKNOWN"
        t = src.transform
        transform_tuple = (float(t.a), float(t.b), float(t.c), float(t.d), float(t.e), float(t.f))
        b = src.bounds
        bbox = BoundingBox(
            left=float(b.left),
            bottom=float(b.bottom),
            right=float(b.right),
            top=float(b.top),
        )
        return RasterHeader(
            bands=int(src.count),
            width=int(src.width),
            height=int(src.height),
            crs=crs_str,
            transform=transform_tuple,
            bounds=bbox,
            dtype=str(src.dtypes[0]) if src.dtypes else "uint16",
        )


def verify_udm2_alignment(img_header: RasterHeader, udm_header: RasterHeader) -> bool:
    """
    Verifies that a UDM2 mask geometrically matches an image raster.
    Checks width, height, CRS, affine transform, and UDM2 band count (>= 8).
    """
    dims_match = (img_header.width == udm_header.width) and (img_header.height == udm_header.height)
    crs_match = img_header.crs == udm_header.crs
    transform_match = img_header.transform == udm_header.transform
    band_count_ok = udm_header.bands >= 8
    return dims_match and crs_match and transform_match and band_count_ok


def compute_sha256(file_path: Path, chunk_size: int = 1048576) -> str:
    """
    Streams file in 1MB chunks to calculate SHA256 digest without memory blowup.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


# ─────────────────────────────────────────────────────────────────────────────
# DatasetRegistry Container
# ─────────────────────────────────────────────────────────────────────────────

class DatasetRegistry:
    """
    In-memory canonical dataset registry with persistence and verification methods.
    """

    def __init__(
        self,
        scenes: Optional[Dict[str, SceneRecord]] = None,
        strips: Optional[Dict[str, StripRecord]] = None,
    ):
        self.scenes: Dict[str, SceneRecord] = scenes or {}
        self.strips: Dict[str, StripRecord] = strips or {}

    def get_active_scenes(self, exclude_duplicates: bool = True) -> List[SceneRecord]:
        """Returns scenes, optionally filtering out duplicate rasters."""
        if exclude_duplicates:
            return [s for s in self.scenes.values() if not s.exclude_from_splits]
        return list(self.scenes.values())

    def get_active_strips(self, exclude_duplicates: bool = True) -> List[StripRecord]:
        """Returns strips, optionally filtering out duplicate rasters."""
        if exclude_duplicates:
            return [st for st in self.strips.values() if not st.exclude_from_splits]
        return list(self.strips.values())

    def register_scene(self, scene: SceneRecord) -> None:
        """Register or update a single scene record incrementally."""
        self.scenes[scene.filename] = scene

    def register_strip(self, strip: StripRecord) -> None:
        """Register or update a single strip record incrementally."""
        self.strips[strip.strip_id] = strip

    def save_to_json(self, scenes_path: Path, strips_path: Path) -> None:
        """Serializes registry to versioned JSON files."""
        scenes_path.parent.mkdir(parents=True, exist_ok=True)
        strips_path.parent.mkdir(parents=True, exist_ok=True)

        scenes_dict = {
            filename: record.model_dump(mode="json")
            for filename, record in sorted(self.scenes.items())
        }
        strips_dict = {
            strip_id: record.model_dump(mode="json")
            for strip_id, record in sorted(self.strips.items())
        }

        with open(scenes_path, "w", encoding="utf-8") as f:
            json.dump(scenes_dict, f, indent=2)

        with open(strips_path, "w", encoding="utf-8") as f:
            json.dump(strips_dict, f, indent=2)

    @classmethod
    def load_from_json(cls, scenes_path: Path, strips_path: Path) -> DatasetRegistry:
        """Deserializes registry from persistent JSON files."""
        scenes: Dict[str, SceneRecord] = {}
        strips: Dict[str, StripRecord] = {}

        if scenes_path.exists():
            with open(scenes_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for filename, item in data.items():
                scenes[filename] = SceneRecord.model_validate(item)

        if strips_path.exists():
            with open(strips_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for strip_id, item in data.items():
                strips[strip_id] = StripRecord.model_validate(item)

        return cls(scenes=scenes, strips=strips)

    def export_csv(self, scenes_csv: Path, strips_csv: Path) -> None:
        """Exports registry to tabular CSV format for audits and spreadsheets."""
        scenes_csv.parent.mkdir(parents=True, exist_ok=True)
        strips_csv.parent.mkdir(parents=True, exist_ok=True)

        if self.scenes:
            scene_rows = []
            for s in sorted(self.scenes.values(), key=lambda x: x.filename):
                d = s.model_dump()
                d["bounds_left"] = s.bounds.left
                d["bounds_bottom"] = s.bounds.bottom
                d["bounds_right"] = s.bounds.right
                d["bounds_top"] = s.bounds.top
                d.pop("bounds", None)
                d["transform"] = str(s.transform)
                scene_rows.append(d)

            with open(scenes_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(scene_rows[0].keys()))
                writer.writeheader()
                writer.writerows(scene_rows)

        if self.strips:
            strip_rows = []
            for st in sorted(self.strips.values(), key=lambda x: x.strip_id):
                d = st.model_dump()
                d["bounds_left"] = st.bounds.left
                d["bounds_bottom"] = st.bounds.bottom
                d["bounds_right"] = st.bounds.right
                d["bounds_top"] = st.bounds.top
                d.pop("bounds", None)
                d["transform"] = str(st.transform)
                strip_rows.append(d)

            with open(strips_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(strip_rows[0].keys()))
                writer.writeheader()
                writer.writerows(strip_rows)

    def verify_headers(self, data_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """
        Fast inspection verifying that all registered files exist and headers match.
        Measures execution time against the ~0.1s benchmark.
        """
        start = time.perf_counter()
        results: List[Dict[str, Any]] = []
        mismatches: List[str] = []

        # 1. Verify composite scenes
        for s in self.scenes.values():
            abs_path = resolve_data_path(s.relative_path, data_dir=data_dir)
            t0 = time.perf_counter()
            if not abs_path.exists():
                mismatches.append(f"Missing scene: {s.filename} at {abs_path}")
                continue
            hdr = inspect_raster_header(abs_path)
            lat_ms = (time.perf_counter() - t0) * 1000.0

            if hdr.bands != s.bands or hdr.width != s.width or hdr.height != s.height or hdr.crs != s.crs:
                mismatches.append(f"Header mismatch in scene {s.filename}")

            results.append({
                "asset": s.filename,
                "type": "scene",
                "bands": hdr.bands,
                "dims": f"{hdr.width}x{hdr.height}",
                "latency_ms": lat_ms,
                "status": "OK" if hdr.bands == s.bands else "MISMATCH",
            })

            if s.has_udm2 and s.udm2_path:
                abs_udm = resolve_data_path(s.udm2_path, data_dir=data_dir)
                t0 = time.perf_counter()
                if not abs_udm.exists():
                    mismatches.append(f"Missing UDM2 for scene: {s.filename} at {abs_udm}")
                    continue
                udm_hdr = inspect_raster_header(abs_udm)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                results.append({
                    "asset": Path(s.udm2_path).name,
                    "type": "scene_udm2",
                    "bands": udm_hdr.bands,
                    "dims": f"{udm_hdr.width}x{udm_hdr.height}",
                    "latency_ms": lat_ms,
                    "status": "OK",
                })

        # 2. Verify SuperDove strips
        for st in self.strips.values():
            abs_img = resolve_data_path(st.image_relative_path, data_dir=data_dir)
            abs_udm = resolve_data_path(st.udm2_relative_path, data_dir=data_dir)

            t0 = time.perf_counter()
            if not abs_img.exists():
                mismatches.append(f"Missing strip image: {st.strip_id} at {abs_img}")
                continue
            img_hdr = inspect_raster_header(abs_img)
            img_lat_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            if not abs_udm.exists():
                mismatches.append(f"Missing strip UDM2: {st.strip_id} at {abs_udm}")
                continue
            udm_hdr = inspect_raster_header(abs_udm)
            udm_lat_ms = (time.perf_counter() - t0) * 1000.0

            aligned = verify_udm2_alignment(img_hdr, udm_hdr)
            if not aligned:
                mismatches.append(f"Strip {st.strip_id} UDM2 alignment failed")

            results.append({
                "asset": f"strip_{st.strip_id}_image",
                "type": "strip_image",
                "bands": img_hdr.bands,
                "dims": f"{img_hdr.width}x{img_hdr.height}",
                "latency_ms": img_lat_ms,
                "status": "OK" if aligned else "ALIGN_FAIL",
            })
            results.append({
                "asset": f"strip_{st.strip_id}_udm2",
                "type": "strip_udm2",
                "bands": udm_hdr.bands,
                "dims": f"{udm_hdr.width}x{udm_hdr.height}",
                "latency_ms": udm_lat_ms,
                "status": "OK" if aligned else "ALIGN_FAIL",
            })

        total_elapsed_sec = time.perf_counter() - start
        avg_latency_ms = (
            sum(r["latency_ms"] for r in results) / len(results) if results else 0.0
        )

        return {
            "verified_count": len(results),
            "mismatch_count": len(mismatches),
            "mismatches": mismatches,
            "total_elapsed_sec": total_elapsed_sec,
            "avg_latency_ms": avg_latency_ms,
            "results": results,
            "passed": len(mismatches) == 0,
        }

    def verify_hashes(self, data_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """
        Deep cryptographic audit verifying SHA256 digests of all registered rasters.
        Streams in 1MB chunks. Typically takes ~40-60s for full multi-GB dataset.
        """
        start = time.perf_counter()
        results: List[Dict[str, Any]] = []
        mismatches: List[str] = []

        # 1. Verify composite scene hashes
        for s in self.scenes.values():
            abs_path = resolve_data_path(s.relative_path, data_dir=data_dir)
            if not abs_path.exists():
                mismatches.append(f"Missing file for hash check: {s.filename}")
                continue
            t0 = time.perf_counter()
            actual = compute_sha256(abs_path)
            elapsed = time.perf_counter() - t0
            passed = actual == s.sha256
            if not passed:
                mismatches.append(f"SHA256 mismatch in {s.filename}: expected {s.sha256}, got {actual}")
            results.append({
                "asset": s.filename,
                "type": "scene",
                "expected": s.sha256,
                "actual": actual,
                "elapsed_sec": elapsed,
                "passed": passed,
            })

        # 2. Verify strip hashes
        for st in self.strips.values():
            # Image
            abs_img = resolve_data_path(st.image_relative_path, data_dir=data_dir)
            if not abs_img.exists():
                mismatches.append(f"Missing strip image: {st.strip_id}")
            else:
                t0 = time.perf_counter()
                actual_img = compute_sha256(abs_img)
                elapsed_img = time.perf_counter() - t0
                img_passed = actual_img == st.image_sha256
                if not img_passed:
                    mismatches.append(f"Image SHA256 mismatch in strip {st.strip_id}")
                results.append({
                    "asset": f"strip_{st.strip_id}_image",
                    "type": "strip_image",
                    "expected": st.image_sha256,
                    "actual": actual_img,
                    "elapsed_sec": elapsed_img,
                    "passed": img_passed,
                })

            # UDM2
            abs_udm = resolve_data_path(st.udm2_relative_path, data_dir=data_dir)
            if not abs_udm.exists():
                mismatches.append(f"Missing strip UDM2: {st.strip_id}")
            else:
                t0 = time.perf_counter()
                actual_udm = compute_sha256(abs_udm)
                elapsed_udm = time.perf_counter() - t0
                udm_passed = actual_udm == st.udm2_sha256
                if not udm_passed:
                    mismatches.append(f"UDM2 SHA256 mismatch in strip {st.strip_id}")
                results.append({
                    "asset": f"strip_{st.strip_id}_udm2",
                    "type": "strip_udm2",
                    "expected": st.udm2_sha256,
                    "actual": actual_udm,
                    "elapsed_sec": elapsed_udm,
                    "passed": udm_passed,
                })

        total_elapsed_sec = time.perf_counter() - start
        return {
            "verified_count": len(results),
            "mismatch_count": len(mismatches),
            "mismatches": mismatches,
            "total_elapsed_sec": total_elapsed_sec,
            "results": results,
            "passed": len(mismatches) == 0,
        }

    def summary(self) -> str:
        """Returns structured human-readable catalog summary."""
        lines = [
            "================================================================================",
            "                   ALPINE EXPLORER 2.0 DATASET REGISTRY SUMMARY                ",
            "================================================================================",
            f"Total Scenes: {len(self.scenes)} (Active: {len(self.get_active_scenes())}, Duplicates: {len(self.scenes) - len(self.get_active_scenes())})",
            f"Total Strips: {len(self.strips)} (SuperDove 8-band + UDM2)",
            "",
            "SCENE COMPOSITES (17 total):",
            f"{'Filename':<32} {'Bands':<6} {'Dims (WxH)':<14} {'CRS':<12} {'Duplicate?':<12}",
            "-" * 80,
        ]
        for s in sorted(self.scenes.values(), key=lambda x: x.filename):
            dup_str = f"YES ({s.duplicate_of})" if s.is_duplicate else "No"
            dims = f"{s.width}x{s.height}"
            lines.append(f"{s.filename:<32} {s.bands:<6} {dims:<14} {s.crs:<12} {dup_str:<12}")

        lines.extend([
            "",
            "SUPERDOVE STRIPS (9 total):",
            f"{'Strip ID':<10} {'Date':<12} {'City':<10} {'Dims (WxH)':<14} {'UDM2 Aligned':<12}",
            "-" * 80,
        ])
        for st in sorted(self.strips.values(), key=lambda x: x.strip_id):
            dims = f"{st.width}x{st.height}"
            align_str = "YES" if st.udm2_aligned else "NO"
            lines.append(f"{st.strip_id:<10} {st.acquisition_date:<12} {st.city:<10} {dims:<14} {align_str:<12}")

        lines.append("================================================================================")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Alpine Explorer 2.0 Dataset Registry & Provenance CLI"
    )
    parser.add_argument(
        "--verify-headers",
        action="store_true",
        help="Fast inspection of raster headers (<0.5s) across all registered assets.",
    )
    parser.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Deep cryptographic SHA256 integrity verification across all raster files (~50s).",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print structured human-readable catalog summary.",
    )
    parser.add_argument(
        "--export-csv",
        action="store_true",
        help="Export registry state to scenes.csv and strips.csv.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Custom root directory for satellite data overrides.",
    )

    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent
    registry_dir = repo_root / "alpine_explorer" / "data" / "registry"
    scenes_json = registry_dir / "scenes.json"
    strips_json = registry_dir / "strips.json"

    if not scenes_json.exists() or not strips_json.exists():
        print(f"Error: Registry files missing at {registry_dir}. Run registration first.")
        return

    registry = DatasetRegistry.load_from_json(scenes_json, strips_json)

    if args.summary or (not args.verify_headers and not args.verify_hashes and not args.export_csv):
        print(registry.summary())

    if args.export_csv:
        scenes_csv = registry_dir / "scenes.csv"
        strips_csv = registry_dir / "strips.csv"
        registry.export_csv(scenes_csv, strips_csv)
        print(f"Successfully exported CSV mirrors to {registry_dir}")

    if args.verify_headers:
        print("\n--- Verifying Raster Headers ---")
        res = registry.verify_headers(data_dir=args.data_dir)
        print(f"Verified Assets: {res['verified_count']}")
        print(f"Mismatches:      {res['mismatch_count']}")
        print(f"Total Time:      {res['total_elapsed_sec']:.3f} s (Avg: {res['avg_latency_ms']:.2f} ms/asset)")
        if not res["passed"]:
            for m in res["mismatches"]:
                print(f"  [ERROR] {m}")
            raise SystemExit(1)
        print("✅ All raster headers verified successfully.")

    if args.verify_hashes:
        print("\n--- Verifying Deep Cryptographic Hashes (SHA256) ---")
        res = registry.verify_hashes(data_dir=args.data_dir)
        print(f"Verified Assets: {res['verified_count']}")
        print(f"Mismatches:      {res['mismatch_count']}")
        print(f"Total Time:      {res['total_elapsed_sec']:.2f} s")
        if not res["passed"]:
            for m in res["mismatches"]:
                print(f"  [ERROR] {m}")
            raise SystemExit(1)
        print("✅ All cryptographic SHA256 digests verified successfully.")


if __name__ == "__main__":
    main()
