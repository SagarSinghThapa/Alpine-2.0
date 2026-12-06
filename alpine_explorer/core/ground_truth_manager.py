"""
Ground-truth domain models, canonical taxonomy, evaluation reservations,
and registry manager for Alpine Explorer 2.0.

Provides immutable Pydantic v2 schemas for verified human review records,
normalizes legacy informal scene names, calculates native UTM bounding boxes,
enforces strict evaluation reservations (quarantining locked test sets and
prior validation scenes), and guarantees cryptographic data integrity.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from alpine_explorer.core.dataset_registry import resolve_data_path, compute_sha256


# ─────────────────────────────────────────────────────────────────────────────
# Enums and Taxonomy Definitions
# ─────────────────────────────────────────────────────────────────────────────

class CanonicalClass(str, Enum):
    """The canonical 6-class remote sensing landcover taxonomy."""
    FOREST = "forest"
    SNOW_ICE = "snow_ice"
    WATER = "water"
    URBAN = "urban"
    BARREN = "barren"
    CLOUD = "cloud"


class ExclusionTag(str, Enum):
    """Ambiguity and exclusion status tags."""
    AMBIGUOUS_MIXED = "AMBIGUOUS_MIXED"
    EXCLUDED_NODATA_OR_SKIPPED = "EXCLUDED_NODATA_OR_SKIPPED"


class SplitReservation(str, Enum):
    """
    Evaluation reservation status enforcing strict scientific isolation.
    
    LOCKED_TEST:
        Permanently locked test set (156 samples from gui_tasks_v2.csv).
        Must NEVER be used for training, validation, or hyperparameter tuning.
    HISTORICAL_VALIDATION:
        Historical validation set (55 samples from gui_tasks_v2.csv).
    PENDING_SPATIAL_LEAKAGE_AUDIT:
        Annotations from scenes previously used for validation/auditing
        (e.g., Manali March composite). Quarantined until Phase 5 spatial
        buffer and temporal holdout audits are conducted.
    TRAINING_CANDIDATE_PENDING_BUFFER:
        Provisional training candidates (e.g., Munsyari Jan reviews),
        subject to spatial buffer distance verification (>= 2 km) in Phase 5.
    EXCLUDED_AMBIGUOUS:
        Mixed, nodata, or skipped samples excluded from single-label learning.
    """
    LOCKED_TEST = "LOCKED_TEST"
    HISTORICAL_VALIDATION = "HISTORICAL_VALIDATION"
    PENDING_SPATIAL_LEAKAGE_AUDIT = "PENDING_SPATIAL_LEAKAGE_AUDIT"
    TRAINING_CANDIDATE_PENDING_BUFFER = "TRAINING_CANDIDATE_PENDING_BUFFER"
    EXCLUDED_AMBIGUOUS = "EXCLUDED_AMBIGUOUS"


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Domain Models
# ─────────────────────────────────────────────────────────────────────────────

class GroundTruthRecord(BaseModel):
    """
    Immutable representation of a human-reviewed patch observation with
    complete provenance, canonical label, evaluation reservation, and spatial extent.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    patch_id: str
    source_file: str
    original_scene: str
    canonical_scene_id: str
    original_label: str
    canonical_label: str
    is_valid_ground_truth: bool
    original_split: str
    split_reservation: SplitReservation
    split: Optional[str] = None
    assigned_split: Optional[str] = None
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(default=224, gt=0)
    height: int = Field(default=224, gt=0)
    crs: str
    bounds: Tuple[float, float, float, float]  # (left, bottom, right, top)
    transform: Tuple[float, float, float, float, float, float]
    notes: Optional[str] = None

    @field_validator("bounds")
    @classmethod
    def validate_bounds(cls, v: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        if len(v) != 4:
            raise ValueError(f"Bounds must have exactly 4 elements (left, bottom, right, top), got {len(v)}")
        left, bottom, right, top = v
        if left >= right:
            raise ValueError(f"left ({left}) must be strictly less than right ({right})")
        if bottom >= top:
            raise ValueError(f"bottom ({bottom}) must be strictly less than top ({top})")
        return v

    @field_validator("transform")
    @classmethod
    def validate_transform(
        cls, v: Tuple[float, float, float, float, float, float]
    ) -> Tuple[float, float, float, float, float, float]:
        if len(v) != 6:
            raise ValueError(f"Transform must have exactly 6 affine coefficients, got {len(v)}")
        return v


class GroundTruthAuditSummary(BaseModel):
    """
    Summary statistical report of ground-truth catalog composition,
    reservation distributions, and cryptographic checksums.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    total_records: int
    pure_ground_truth_count: int
    excluded_or_ambiguous_count: int
    class_distribution: Dict[str, int]
    reservation_distribution: Dict[str, int]
    source_distribution: Dict[str, int]
    scene_distribution: Dict[str, int]
    source_file_hashes: Dict[str, str]
    output_file_hashes: Optional[Dict[str, str]] = None
    timestamp: str


# ─────────────────────────────────────────────────────────────────────────────
# Normalization and Resolution Helpers
# ─────────────────────────────────────────────────────────────────────────────

def normalize_scene_name(scene_str: str) -> str:
    """
    Normalizes legacy informal scene names to canonical registry scene filenames.
    
    Examples:
        'munsyari_jan26' -> 'munsyari_jan26_composite.tif'
        'manali_mar26' -> 'manali_mar26_composite.tif'
        'manali_mar26_composite.tif' -> 'manali_mar26_composite.tif'
    """
    clean = str(scene_str).strip().lower()
    if clean.endswith("_composite.tif"):
        return clean
    if clean.endswith(".tif"):
        # e.g. 'manali_mar26.tif' -> 'manali_mar26_composite.tif'
        stem = clean[:-4]
        if not stem.endswith("_composite"):
            return f"{stem}_composite.tif"
        return clean
    return f"{clean}_composite.tif"


def map_raw_label_to_canonical(raw_label: str) -> Tuple[str, bool]:
    """
    Maps an informal or legacy human review label to canonical 6-class taxonomy
    or an ambiguity/exclusion tag.
    
    Returns:
        (canonical_label, is_valid_ground_truth)
        
    Raises:
        ValueError if label cannot be mapped.
    """
    if not isinstance(raw_label, str):
        raise ValueError(f"Invalid non-string label: {raw_label}")

    clean = raw_label.strip().lower()
    clean = re.sub(r"[\s\-/]+", "_", clean)

    # 1. Snow / Ice
    if clean in ("snow", "snow_ice", "snow_and_ice"):
        return CanonicalClass.SNOW_ICE.value, True

    # 2. Barren / Rock / Soil
    if clean in ("barren", "rock", "rock_soil", "soil", "exposed_rock", "scree"):
        return CanonicalClass.BARREN.value, True

    # 3. Forest / Trees / Vegetation
    if clean in ("forest", "trees", "woodland", "vegetation"):
        return CanonicalClass.FOREST.value, True

    # 4. Urban / Built / Infrastructure
    if clean in ("urban", "built", "settlement", "infrastructure", "building"):
        return CanonicalClass.URBAN.value, True

    # 5. Water / Lakes / Rivers
    if clean in ("water", "lake", "river", "stream"):
        return CanonicalClass.WATER.value, True

    # 6. Cloud
    if clean in ("cloud", "clouds"):
        return CanonicalClass.CLOUD.value, True

    # Ambiguity / Exclusion
    if clean in ("mixed", "ambiguous", "mixed_or_uncertain"):
        return ExclusionTag.AMBIGUOUS_MIXED.value, False

    if clean in ("nodata", "no_data", "skip", "skipped", "low_quality", "invalid"):
        return ExclusionTag.EXCLUDED_NODATA_OR_SKIPPED.value, False

    raise ValueError(f"Unrecognized ground truth label: '{raw_label}'")


def determine_split_reservation(
    source_file: str,
    scene_id: str,
    original_split: str,
    canonical_label: str,
    is_valid: bool,
) -> SplitReservation:
    """
    Assigns strict evaluation reservations based on provenance, scene history, and label validity.
    
    Guarantees:
    - 156 valid TEST samples from gui_tasks_v2.csv are strictly LOCKED_TEST.
    - 55 VALIDATION samples from gui_tasks_v2.csv are HISTORICAL_VALIDATION.
    - Manali March reviews (from human_review_v2_frozen.csv or snow_candidates) are
      quarantined as PENDING_SPATIAL_LEAKAGE_AUDIT due to historical validation usage.
    - Only Munsyari Jan valid samples are marked TRAINING_CANDIDATE_PENDING_BUFFER.
    - Mixed, nodata, or skipped samples are EXCLUDED_AMBIGUOUS.
    """
    if not is_valid or canonical_label in (
        ExclusionTag.AMBIGUOUS_MIXED.value,
        ExclusionTag.EXCLUDED_NODATA_OR_SKIPPED.value,
    ):
        return SplitReservation.EXCLUDED_AMBIGUOUS

    orig_split = original_split.strip().upper()
    if orig_split == "TEST":
        return SplitReservation.LOCKED_TEST
    if orig_split == "VALIDATION":
        return SplitReservation.HISTORICAL_VALIDATION

    clean_scene = scene_id.lower()
    src_filename = Path(source_file).name.lower()

    # Prior validation scene quarantine: Manali March was used in Phase 6.4 validation/audit
    if "manali_mar26" in clean_scene or ("manali" in clean_scene and "mar" in clean_scene):
        return SplitReservation.PENDING_SPATIAL_LEAKAGE_AUDIT

    if src_filename == "human_review_v2_frozen.csv":
        # All 100 Phase 7 reviews belong to Manali March
        return SplitReservation.PENDING_SPATIAL_LEAKAGE_AUDIT

    if src_filename == "snow_candidates_human_review.csv":
        if "munsyari" in clean_scene and "jan" in clean_scene:
            return SplitReservation.TRAINING_CANDIDATE_PENDING_BUFFER
        return SplitReservation.PENDING_SPATIAL_LEAKAGE_AUDIT

    return SplitReservation.PENDING_SPATIAL_LEAKAGE_AUDIT


def compute_patch_bounds(
    transform: Sequence[float],
    x: int,
    y: int,
    width: int = 224,
    height: int = 224,
) -> Tuple[float, float, float, float]:
    """
    Computes (left, bottom, right, top) coordinates in native CRS from an affine transform.
    
    Transform is represented as (a, b, c, d, e, f):
        X = c + x*a + y*b
        Y = f + x*d + y*e
    """
    if len(transform) != 6:
        raise ValueError(f"Affine transform must have 6 elements, got {len(transform)}")

    a, b, c, d, e, f = transform

    # Calculate 4 corners to support general affine rotations if present
    x0, y0 = x, y
    x1, y1 = x + width, y + height

    corners = [
        (c + x0 * a + y0 * b, f + x0 * d + y0 * e),
        (c + x1 * a + y0 * b, f + x1 * d + y0 * e),
        (c + x0 * a + y1 * b, f + x0 * d + y1 * e),
        (c + x1 * a + y1 * b, f + x1 * d + y1 * e),
    ]

    xs = [pt[0] for pt in corners]
    ys = [pt[1] for pt in corners]

    left = round(min(xs), 3)
    right = round(max(xs), 3)
    bottom = round(min(ys), 3)
    top = round(max(ys), 3)

    return (left, bottom, right, top)


# ─────────────────────────────────────────────────────────────────────────────
# GroundTruthRegistry Container
# ─────────────────────────────────────────────────────────────────────────────

class GroundTruthRegistry:
    """
    Container and query interface for validated ground-truth records.
    Provides filtering, serialization, and cryptographic verification.
    """

    def __init__(self, records: Optional[List[GroundTruthRecord]] = None):
        self._records: List[GroundTruthRecord] = []
        self._records_by_id: Dict[str, GroundTruthRecord] = {}
        self._records_by_reservation: Dict[SplitReservation, List[GroundTruthRecord]] = {
            res: [] for res in SplitReservation
        }
        self._records_by_class: Dict[str, List[GroundTruthRecord]] = {}

        if records:
            for rec in records:
                self.add_record(rec)

    def add_record(self, record: GroundTruthRecord) -> None:
        """Adds a ground truth record, updating internal index lookups."""
        if record.patch_id in self._records_by_id:
            raise ValueError(f"Duplicate patch_id encountered: {record.patch_id}")

        self._records.append(record)
        self._records_by_id[record.patch_id] = record
        self._records_by_reservation[record.split_reservation].append(record)

        if record.canonical_label not in self._records_by_class:
            self._records_by_class[record.canonical_label] = []
        self._records_by_class[record.canonical_label].append(record)

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self):
        return iter(self._records)

    def get_by_id(self, patch_id: str) -> Optional[GroundTruthRecord]:
        """Lookup record by unique patch_id."""
        return self._records_by_id.get(patch_id)

    def filter_by_reservation(self, reservation: SplitReservation) -> List[GroundTruthRecord]:
        """Filters records by reservation status."""
        return list(self._records_by_reservation.get(reservation, []))

    def filter_by_class(self, cls: Union[CanonicalClass, str]) -> List[GroundTruthRecord]:
        """Filters records by canonical class name or exclusion tag."""
        val = cls.value if isinstance(cls, (CanonicalClass, ExclusionTag)) else str(cls)
        return list(self._records_by_class.get(val, []))

    def get_locked_test_records(self) -> List[GroundTruthRecord]:
        """Returns the 156 locked test evaluation records."""
        return self.filter_by_reservation(SplitReservation.LOCKED_TEST)

    def get_historical_validation_records(self) -> List[GroundTruthRecord]:
        """Returns the 55 historical validation records."""
        return self.filter_by_reservation(SplitReservation.HISTORICAL_VALIDATION)

    def get_pending_leakage_audit_records(self) -> List[GroundTruthRecord]:
        """Returns records quarantined pending Phase 5 spatial buffer and temporal holdout audit."""
        return self.filter_by_reservation(SplitReservation.PENDING_SPATIAL_LEAKAGE_AUDIT)

    def get_training_candidates(self) -> List[GroundTruthRecord]:
        """Returns provisional training candidate records."""
        return self.filter_by_reservation(SplitReservation.TRAINING_CANDIDATE_PENDING_BUFFER)

    def get_excluded_records(self) -> List[GroundTruthRecord]:
        """Returns records excluded due to ambiguity (mixed), nodata, or skips."""
        return self.filter_by_reservation(SplitReservation.EXCLUDED_AMBIGUOUS)

    def to_records(self) -> List[Dict[str, Any]]:
        """Exports records as list of dictionaries."""
        return [rec.model_dump(mode="json") for rec in self._records]

    def to_dataframe(self) -> pd.DataFrame:
        """Exports records as a flattened pandas DataFrame."""
        rows = []
        for r in self._records:
            d = r.model_dump(mode="json")
            # Flatten bounds
            d["left"] = r.bounds[0]
            d["bottom"] = r.bounds[1]
            d["right"] = r.bounds[2]
            d["top"] = r.bounds[3]
            del d["bounds"]
            # Convert transform tuple to string or keep as json list
            d["transform"] = str(list(r.transform))
            rows.append(d)
        return pd.DataFrame(rows)

    def to_json(self, path: Union[str, Path], indent: int = 2) -> None:
        """Serializes records to a formatted JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_records(), f, indent=indent)

    def to_csv(self, path: Union[str, Path]) -> None:
        """Serializes records to a tabular CSV file."""
        df = self.to_dataframe()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)

    @classmethod
    def from_records(cls, records: List[GroundTruthRecord]) -> GroundTruthRegistry:
        """Constructs a registry from a list of GroundTruthRecord objects."""
        return cls(records)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> GroundTruthRegistry:
        """Loads registry from a JSON file."""
        p = Path(path)
        with open(p, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        records = [GroundTruthRecord(**item) for item in raw_data]
        return cls(records)

    @classmethod
    def from_csv(cls, path: Union[str, Path]) -> GroundTruthRegistry:
        """Loads registry from a flattened CSV file."""
        p = Path(path)
        df = pd.read_csv(p)
        records = []
        for _, row in df.iterrows():
            d = row.to_dict()
            # Reconstruct bounds
            d["bounds"] = (float(d["left"]), float(d["bottom"]), float(d["right"]), float(d["top"]))
            for k in ("left", "bottom", "right", "top"):
                d.pop(k, None)
            # Reconstruct transform
            t_val = d["transform"]
            if isinstance(t_val, str):
                t_val = json.loads(t_val)
            d["transform"] = tuple(t_val)
            # Fill optional fields if NaN
            if pd.isna(d.get("notes")):
                d["notes"] = None
            if pd.isna(d.get("split")):
                d["split"] = None
            if pd.isna(d.get("assigned_split")):
                d["assigned_split"] = None
            records.append(GroundTruthRecord(**d))
        return cls(records)

    def compute_audit_summary(
        self,
        source_hashes: Optional[Dict[str, str]] = None,
        output_hashes: Optional[Dict[str, str]] = None,
    ) -> GroundTruthAuditSummary:
        """Generates comprehensive audit metrics for the current registry state."""
        class_dist: Dict[str, int] = {}
        for r in self._records:
            class_dist[r.canonical_label] = class_dist.get(r.canonical_label, 0) + 1

        res_dist: Dict[str, int] = {}
        for r in self._records:
            res_key = r.split_reservation.value
            res_dist[res_key] = res_dist.get(res_key, 0) + 1

        src_dist: Dict[str, int] = {}
        for r in self._records:
            src_key = Path(r.source_file).name
            src_dist[src_key] = src_dist.get(src_key, 0) + 1

        scene_dist: Dict[str, int] = {}
        for r in self._records:
            scene_dist[r.canonical_scene_id] = scene_dist.get(r.canonical_scene_id, 0) + 1

        pure_count = sum(1 for r in self._records if r.is_valid_ground_truth)
        excluded_count = len(self._records) - pure_count

        now_str = datetime.now(timezone.utc).isoformat()

        return GroundTruthAuditSummary(
            total_records=len(self._records),
            pure_ground_truth_count=pure_count,
            excluded_or_ambiguous_count=excluded_count,
            class_distribution=class_dist,
            reservation_distribution=res_dist,
            source_distribution=src_dist,
            scene_distribution=scene_dist,
            source_file_hashes=source_hashes or {},
            output_file_hashes=output_hashes,
            timestamp=now_str,
        )

    @staticmethod
    def verify_source_integrity(repo_root: Optional[Union[str, Path]] = None) -> Dict[str, bool]:
        """
        Cryptographically verifies SHA256 hashes of frozen source datasets and
        confirms preservation of historical Phase 6.4 model checkpoints.
        """
        if repo_root is None:
            repo_root = Path(__file__).resolve().parent.parent.parent
        else:
            repo_root = Path(repo_root).resolve()

        results: Dict[str, bool] = {}

        # 1. Phase 7 frozen review CSV SHA256
        frozen_csv = repo_root / "alpine_explorer" / "scratch" / "phase7" / "human_review_v2_frozen.csv"
        expected_csv_sha256 = "f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf"
        if frozen_csv.exists():
            computed = compute_sha256(frozen_csv)
            results["human_review_v2_frozen.csv_sha256"] = (computed.lower() == expected_csv_sha256.lower())
        else:
            results["human_review_v2_frozen.csv_sha256"] = False

        # 2. Phase 6.4 Baseline Model Checkpoint B size (113,121,306 bytes)
        checkpoint_b = (
            repo_root
            / "alpine_explorer"
            / "scratch"
            / "phase6_4"
            / "checkpoints_b"
            / "best_model.pt"
        )
        if checkpoint_b.exists():
            results["phase6_4_checkpoint_b_size"] = (checkpoint_b.stat().st_size == 113_121_306)
        else:
            results["phase6_4_checkpoint_b_size"] = False

        return results
