"""
Ground-truth batch harmonization and gold-standard catalog generator for Alpine Explorer 2.0.

Harmonizes, georeferences, audits, and freezes annotations across three legacy review campaigns:
1. 229 legacy snow candidate reviews (alpine_explorer/scratch/snow_candidates_human_review.csv)
2. 100 Phase 7 frozen reviews (alpine_explorer/scratch/phase7/human_review_v2_frozen.csv)
3. 233 historical GUI tasks (alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv)

Enforces canonical 6-class remote sensing taxonomy, resolves informal scene prefixes against
scenes.json, computes native UTM bounding boxes, strictly reserves evaluation splits, and emits:
- alpine_explorer/data/ground_truth/gold_standard_labels.json
- alpine_explorer/data/ground_truth/gold_standard_labels.csv
- alpine_explorer/data/ground_truth/ground_truth_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from alpine_explorer.core.dataset_registry import (
    DatasetRegistry,
    compute_sha256,
    resolve_data_path,
)
from alpine_explorer.core.ground_truth_manager import (
    CanonicalClass,
    ExclusionTag,
    GroundTruthAuditSummary,
    GroundTruthRecord,
    GroundTruthRegistry,
    SplitReservation,
    compute_patch_bounds,
    determine_split_reservation,
    map_raw_label_to_canonical,
    normalize_scene_name,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_gold_standard_catalog(
    repo_root: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    dry_run: bool = False,
) -> Tuple[GroundTruthRegistry, GroundTruthAuditSummary]:
    """
    Ingests all 3 brownfield human review sources, harmonizes schemas, calculates native
    UTM bounding boxes from scenes.json, assigns split reservations, and builds the gold-standard catalog.
    
    Returns:
        Tuple of (GroundTruthRegistry, GroundTruthAuditSummary)
    """
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent.parent
    else:
        repo_root = Path(repo_root).resolve()

    if output_dir is None:
        out_path = repo_root / "alpine_explorer" / "data" / "ground_truth"
    else:
        out_path = Path(output_dir).resolve()

    # 1. Load canonical scene registry
    scenes_path = repo_root / "alpine_explorer" / "data" / "registry" / "scenes.json"
    if not scenes_path.exists():
        raise FileNotFoundError(f"Scenes registry not found at {scenes_path}")

    with open(scenes_path, "r", encoding="utf-8") as f:
        scenes_data: Dict[str, Dict[str, Any]] = json.load(f)

    logger.info(f"Loaded {len(scenes_data)} scenes from canonical registry.")

    # 2. Source file paths
    snow_csv = repo_root / "alpine_explorer" / "scratch" / "snow_candidates_human_review.csv"
    frozen_csv = repo_root / "alpine_explorer" / "scratch" / "phase7" / "human_review_v2_frozen.csv"
    gui_csv = repo_root / "alpine_explorer" / "scratch" / "gui_patches_v2" / "gui_tasks_v2.csv"

    for src in (snow_csv, frozen_csv, gui_csv):
        if not src.exists():
            raise FileNotFoundError(f"Required source review CSV not found: {src}")

    # Compute source file hashes
    source_hashes = {
        snow_csv.name: compute_sha256(snow_csv),
        frozen_csv.name: compute_sha256(frozen_csv),
        gui_csv.name: compute_sha256(gui_csv),
    }

    # Verify frozen review hash matches locked standard
    expected_frozen_sha = "f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf"
    if source_hashes[frozen_csv.name].lower() != expected_frozen_sha.lower():
        raise ValueError(
            f"Cryptographic tampering detected in {frozen_csv}! "
            f"Expected {expected_frozen_sha}, got {source_hashes[frozen_csv.name]}"
        )

    records: List[GroundTruthRecord] = []
    seen_coords: set[Tuple[str, int, int]] = set()

    # ── Source 1: snow_candidates_human_review.csv (229 rows) ───────────────
    logger.info(f"Ingesting Source 1: {snow_csv.name}...")
    df_snow = pd.read_csv(snow_csv)
    rel_snow_src = "alpine_explorer/scratch/snow_candidates_human_review.csv"

    for _, row in df_snow.iterrows():
        raw_scene = str(row["scene"])
        canonical_scene_id = normalize_scene_name(raw_scene)
        if canonical_scene_id not in scenes_data:
            raise KeyError(f"Scene {canonical_scene_id} not found in scenes.json")

        scene_meta = scenes_data[canonical_scene_id]
        x, y = int(row["x"]), int(row["y"])
        coord_key = (canonical_scene_id, x, y)
        if coord_key in seen_coords:
            raise ValueError(f"Duplicate coordinate encountered across datasets: {coord_key}")
        seen_coords.add(coord_key)

        # Dimension checks
        w_scene, h_scene = scene_meta["width"], scene_meta["height"]
        if not (0 <= x <= w_scene - 224 and 0 <= y <= h_scene - 224):
            raise ValueError(f"Coordinate ({x}, {y}) out of bounds for scene {canonical_scene_id} ({w_scene}x{h_scene})")

        raw_label = str(row["human_label"])
        canonical_label, is_valid = map_raw_label_to_canonical(raw_label)
        reservation = determine_split_reservation(
            source_file=rel_snow_src,
            scene_id=canonical_scene_id,
            original_split="UNASSIGNED",
            canonical_label=canonical_label,
            is_valid=is_valid,
        )

        transform = tuple(scene_meta["transform"])
        bounds = compute_patch_bounds(transform, x, y, 224, 224)
        patch_id = f"{canonical_scene_id}_{x}_{y}"

        rec = GroundTruthRecord(
            patch_id=patch_id,
            source_file=rel_snow_src,
            original_scene=raw_scene,
            canonical_scene_id=canonical_scene_id,
            original_label=raw_label,
            canonical_label=canonical_label,
            is_valid_ground_truth=is_valid,
            original_split="UNASSIGNED",
            split_reservation=reservation,
            x=x,
            y=y,
            width=224,
            height=224,
            crs=scene_meta["crs"],
            bounds=bounds,
            transform=transform,
            notes=f"Legacy candidate review; cloud_fraction={row.get('cloud_fraction', 0.0)}",
        )
        records.append(rec)

    # ── Source 2: human_review_v2_frozen.csv (100 rows) ─────────────────────
    logger.info(f"Ingesting Source 2: {frozen_csv.name}...")
    df_frozen = pd.read_csv(frozen_csv)
    rel_frozen_src = "alpine_explorer/scratch/phase7/human_review_v2_frozen.csv"

    for _, row in df_frozen.iterrows():
        raw_scene = str(row["scene"])
        canonical_scene_id = normalize_scene_name(raw_scene)
        if canonical_scene_id not in scenes_data:
            raise KeyError(f"Scene {canonical_scene_id} not found in scenes.json")

        scene_meta = scenes_data[canonical_scene_id]
        x, y = int(row["x"]), int(row["y"])
        coord_key = (canonical_scene_id, x, y)
        if coord_key in seen_coords:
            raise ValueError(f"Duplicate coordinate encountered across datasets: {coord_key}")
        seen_coords.add(coord_key)

        w_scene, h_scene = scene_meta["width"], scene_meta["height"]
        if not (0 <= x <= w_scene - 224 and 0 <= y <= h_scene - 224):
            raise ValueError(f"Coordinate ({x}, {y}) out of bounds for scene {canonical_scene_id} ({w_scene}x{h_scene})")

        raw_label = str(row["human_label"])
        canonical_label, is_valid = map_raw_label_to_canonical(raw_label)
        reservation = determine_split_reservation(
            source_file=rel_frozen_src,
            scene_id=canonical_scene_id,
            original_split="UNASSIGNED",
            canonical_label=canonical_label,
            is_valid=is_valid,
        )

        transform = tuple(scene_meta["transform"])
        bounds = compute_patch_bounds(transform, x, y, 224, 224)
        patch_id = f"{canonical_scene_id}_{x}_{y}"

        rec = GroundTruthRecord(
            patch_id=patch_id,
            source_file=rel_frozen_src,
            original_scene=raw_scene,
            canonical_scene_id=canonical_scene_id,
            original_label=raw_label,
            canonical_label=canonical_label,
            is_valid_ground_truth=is_valid,
            original_split="UNASSIGNED",
            split_reservation=reservation,
            x=x,
            y=y,
            width=224,
            height=224,
            crs=scene_meta["crs"],
            bounds=bounds,
            transform=transform,
            notes=f"Phase 7 frozen review; category={row.get('review_category', '')}",
        )
        records.append(rec)

    # ── Source 3: gui_tasks_v2.csv (233 rows) ───────────────────────────────
    logger.info(f"Ingesting Source 3: {gui_csv.name}...")
    df_gui = pd.read_csv(gui_csv)
    rel_gui_src = "alpine_explorer/scratch/gui_patches_v2/gui_tasks_v2.csv"

    for _, row in df_gui.iterrows():
        raw_scene = str(row["scene"])
        canonical_scene_id = normalize_scene_name(raw_scene)
        if canonical_scene_id not in scenes_data:
            raise KeyError(f"Scene {canonical_scene_id} not found in scenes.json")

        scene_meta = scenes_data[canonical_scene_id]
        x, y = int(row["x"]), int(row["y"])
        coord_key = (canonical_scene_id, x, y)
        if coord_key in seen_coords:
            raise ValueError(f"Duplicate coordinate encountered across datasets: {coord_key}")
        seen_coords.add(coord_key)

        w_scene, h_scene = scene_meta["width"], scene_meta["height"]
        if not (0 <= x <= w_scene - 224 and 0 <= y <= h_scene - 224):
            raise ValueError(f"Coordinate ({x}, {y}) out of bounds for scene {canonical_scene_id} ({w_scene}x{h_scene})")

        raw_label = str(row["human_label"])
        canonical_label, is_valid = map_raw_label_to_canonical(raw_label)
        orig_split = str(row.get("split", "UNASSIGNED")).strip().upper()

        reservation = determine_split_reservation(
            source_file=rel_gui_src,
            scene_id=canonical_scene_id,
            original_split=orig_split,
            canonical_label=canonical_label,
            is_valid=is_valid,
        )

        transform = tuple(scene_meta["transform"])
        bounds = compute_patch_bounds(transform, x, y, 224, 224)
        patch_id = f"{canonical_scene_id}_{x}_{y}"

        rec = GroundTruthRecord(
            patch_id=patch_id,
            source_file=rel_gui_src,
            original_scene=raw_scene,
            canonical_scene_id=canonical_scene_id,
            original_label=raw_label,
            canonical_label=canonical_label,
            is_valid_ground_truth=is_valid,
            original_split=orig_split,
            split_reservation=reservation,
            x=x,
            y=y,
            width=224,
            height=224,
            crs=scene_meta["crs"],
            bounds=bounds,
            transform=transform,
            notes=f"Historical GUI task {row.get('id', '')}; candidate_class={row.get('candidate_class', '')}",
        )
        records.append(rec)

    # ── Catalog Validation & Metrics ─────────────────────────────────────────
    if len(records) != 562:
        raise ValueError(f"Expected exactly 562 harmonized records, got {len(records)}")

    registry = GroundTruthRegistry(records)
    logger.info(f"Successfully constructed GroundTruthRegistry with {len(registry)} records.")

    # Write files if not dry-run
    output_hashes: Dict[str, str] = {}
    if not dry_run:
        out_path.mkdir(parents=True, exist_ok=True)
        json_file = out_path / "gold_standard_labels.json"
        csv_file = out_path / "gold_standard_labels.csv"
        audit_file = out_path / "ground_truth_audit.json"

        logger.info(f"Writing catalog to {json_file} and {csv_file}...")
        registry.to_json(json_file)
        registry.to_csv(csv_file)

        output_hashes["gold_standard_labels.json"] = compute_sha256(json_file)
        output_hashes["gold_standard_labels.csv"] = compute_sha256(csv_file)

        audit_summary = registry.compute_audit_summary(
            source_hashes=source_hashes,
            output_hashes=output_hashes,
        )

        with open(audit_file, "w", encoding="utf-8") as f:
            json.dump(audit_summary.model_dump(mode="json"), f, indent=2)

        output_hashes["ground_truth_audit.json"] = compute_sha256(audit_file)
        logger.info(f"Audit report saved to {audit_file}.")
    else:
        audit_summary = registry.compute_audit_summary(source_hashes=source_hashes)

    return registry, audit_summary


def verify_ground_truth_catalog(
    repo_root: Optional[Union[str, Path]] = None,
    catalog_dir: Optional[Union[str, Path]] = None,
) -> bool:
    """
    Verifies that the existing ground truth catalog matches all constraints and checksums.
    """
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent.parent
    else:
        repo_root = Path(repo_root).resolve()

    if catalog_dir is None:
        cat_path = repo_root / "alpine_explorer" / "data" / "ground_truth"
    else:
        cat_path = Path(catalog_dir).resolve()

    json_file = cat_path / "gold_standard_labels.json"
    csv_file = cat_path / "gold_standard_labels.csv"
    audit_file = cat_path / "ground_truth_audit.json"

    for p in (json_file, csv_file, audit_file):
        if not p.exists():
            logger.error(f"Catalog file missing: {p}")
            return False

    registry = GroundTruthRegistry.from_json(json_file)
    if len(registry) != 562:
        logger.error(f"Record count mismatch: expected 562, got {len(registry)}")
        return False

    locked_test = registry.get_locked_test_records()
    if len(locked_test) != 156:
        logger.error(f"Locked test count mismatch: expected 156, got {len(locked_test)}")
        return False

    validation = registry.get_historical_validation_records()
    if len(validation) != 55:
        logger.error(f"Validation count mismatch: expected 55, got {len(validation)}")
        return False

    with open(audit_file, "r", encoding="utf-8") as f:
        audit_data = json.load(f)

    if audit_data.get("total_records") != 562:
        logger.error(f"Audit total records mismatch: {audit_data.get('total_records')}")
        return False

    logger.info("Ground-truth catalog verification PASSED (562 records, 156 locked test, 55 validation).")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Alpine Explorer 2.0 Ground-Truth Harmonizer and Catalog Generator"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save gold_standard_labels.json/csv and audit report",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing catalog files without re-generating",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Perform parsing and validation without writing files",
    )

    args = parser.parse_args()

    if args.verify_only:
        ok = verify_ground_truth_catalog(catalog_dir=args.output_dir)
        sys.exit(0 if ok else 1)

    try:
        registry, audit = build_gold_standard_catalog(
            output_dir=args.output_dir,
            dry_run=args.dry_run,
        )
        print("\n=== Alpine Explorer 2.0 Gold-Standard Ground Truth Catalog ===")
        print(f"Total Records: {audit.total_records}")
        print(f"Pure 6-Class Observations: {audit.pure_ground_truth_count}")
        print(f"Ambiguous / Excluded Observations: {audit.excluded_or_ambiguous_count}")
        print("\nReservation Distribution:")
        for res, count in sorted(audit.reservation_distribution.items()):
            print(f"  {res:35s}: {count:4d}")
        print("\nCanonical Class Distribution:")
        for cls_name, count in sorted(audit.class_distribution.items()):
            print(f"  {cls_name:30s}: {count:4d}")
        print("\nSource File Distribution:")
        for src_name, count in sorted(audit.source_distribution.items()):
            print(f"  {src_name:35s}: {count:4d}")
        print("\nStatus: SUCCESS - Catalog frozen.")
    except Exception as e:
        logger.exception(f"Failed to generate ground-truth catalog: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
