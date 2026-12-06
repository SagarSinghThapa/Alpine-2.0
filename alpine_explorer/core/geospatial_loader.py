"""
Alpine Explorer 2.0 - Multispectral Geospatial Data Loader Module.

Provides memory-efficient, out-of-core windowed patch extraction (224x224) directly
from PlanetScope 4-band Dove Classic and 8-band SuperDove GeoTIFFs using Rasterio.
Features worker-local LRU handle caching for Windows multiprocessing safety,
sensor-explicit spectral routing (RGB, RGB+NIR, 8-band multispectral), surface
reflectance normalization [0..10000] -> [0.0..1.0], georeferenced coordinate
preservation, auxiliary UDM2 quality mask isolation, and custom batch collation.
"""

from __future__ import annotations

import collections
import os
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import rasterio
from rasterio.windows import Window
import torch
from torch.utils.data import Dataset

from alpine_explorer.core.dataset_registry import resolve_data_path


# ─────────────────────────────────────────────────────────────────────────────
# Spectral Routing Modes & Band Mapping
# ─────────────────────────────────────────────────────────────────────────────

class SpectralMode(str, Enum):
    """Supported spectral channel representation modes."""
    RGB = "rgb"
    RGB_NIR = "rgb_nir"
    MULTISPECTRAL = "multispectral"


def get_band_indices(sensor_model: str, mode: Union[str, SpectralMode], total_bands: int) -> List[int]:
    """
    Returns 1-based band indices for Rasterio window reads based on verified sensor model.
    
    Dove Classic (4-band):
      B1: Blue, B2: Green, B3: Red, B4: NIR
      - RGB:     [3, 2, 1]
      - RGB_NIR: [3, 2, 1, 4]
      - MULTISPECTRAL: Unsupported (raises ValueError)
      
    SuperDove (8-band):
      B1: Coastal Blue, B2: Blue, B3: Green I, B4: Green II,
      B5: Yellow, B6: Red, B7: RedEdge, B8: NIR
      - RGB:           [6, 4, 2]
      - RGB_NIR:       [6, 4, 2, 8]
      - MULTISPECTRAL: [1, 2, 3, 4, 5, 6, 7, 8]
    """
    if isinstance(mode, str):
        mode = SpectralMode(mode.lower())

    sensor = sensor_model.lower() if sensor_model else ""
    is_dove_classic = "dove classic" in sensor or "ps2" in sensor or total_bands == 4

    if is_dove_classic:
        if mode == SpectralMode.RGB:
            return [3, 2, 1]
        elif mode == SpectralMode.RGB_NIR:
            return [3, 2, 1, 4]
        elif mode == SpectralMode.MULTISPECTRAL:
            raise ValueError(
                f"Multispectral mode requires 8-band SuperDove imagery, but found 4-band Dove Classic ({sensor_model})."
            )
        else:
            raise ValueError(f"Unsupported spectral mode: {mode}")
    else:
        # SuperDove 8-band
        if mode == SpectralMode.RGB:
            return [6, 4, 2]
        elif mode == SpectralMode.RGB_NIR:
            return [6, 4, 2, 8]
        elif mode == SpectralMode.MULTISPECTRAL:
            if total_bands < 8:
                raise ValueError(f"Multispectral mode requires 8 bands, but raster only has {total_bands} bands.")
            return [1, 2, 3, 4, 5, 6, 7, 8]
        else:
            raise ValueError(f"Unsupported spectral mode: {mode}")


# ─────────────────────────────────────────────────────────────────────────────
# Worker-Local LRU Handle Cache
# ─────────────────────────────────────────────────────────────────────────────

class WorkerHandleCache:
    """
    LRU dataset reader cache maintained per worker process.
    Prevents pickling errors across Windows spawn multiprocessing and
    avoids opening/closing file descriptors on every individual patch.
    """

    def __init__(self, max_handles: int = 4):
        self.max_handles = max(1, max_handles)
        self._cache: collections.OrderedDict[Path, rasterio.DatasetReader] = collections.OrderedDict()

    def get(self, path: Union[str, Path]) -> rasterio.DatasetReader:
        p = Path(path)
        if not p.is_absolute() and not p.exists():
            p = resolve_data_path(p)
        else:
            p = p.resolve()

        if p in self._cache:
            self._cache.move_to_end(p)
            return self._cache[p]

        # Evict oldest if capacity reached
        if len(self._cache) >= self.max_handles:
            old_path, old_src = self._cache.popitem(last=False)
            try:
                old_src.close()
            except Exception:
                pass

        src = rasterio.open(p)
        self._cache[p] = src
        return src

    def close(self) -> None:
        """Closes all cached raster handles deterministically."""
        for p, src in list(self._cache.items()):
            try:
                src.close()
            except Exception:
                pass
        self._cache.clear()

    def __del__(self) -> None:
        self.close()


# ─────────────────────────────────────────────────────────────────────────────
# Geospatial Patch Dataset
# ─────────────────────────────────────────────────────────────────────────────

class GeospatialPatchDataset(Dataset):
    """
    Out-of-core PyTorch Dataset extracting 224x224 patch windows from multispectral GeoTIFFs.
    """

    def __init__(
        self,
        patches: List[Dict[str, Any]],
        mode: Union[str, SpectralMode] = SpectralMode.RGB,
        data_dir: Optional[Union[str, Path]] = None,
        max_cached_handles: int = 4,
    ):
        self.patches = patches
        self.mode = SpectralMode(mode.lower()) if isinstance(mode, str) else mode
        self.data_dir = data_dir
        self.max_cached_handles = max_cached_handles
        # _handle_cache is lazily initialized on the worker process in __getitem__
        self._handle_cache: Optional[WorkerHandleCache] = None

    def _get_cache(self) -> WorkerHandleCache:
        if self._handle_cache is None:
            self._handle_cache = WorkerHandleCache(self.max_cached_handles)
        return self._handle_cache

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        patch = self.patches[idx]
        cache = self._get_cache()

        # 1. Resolve image path & handle
        rel_path = patch.get("relative_path") or patch.get("image_relative_path") or patch.get("path")
        if not rel_path:
            raise KeyError(f"Patch specification missing relative path: {patch}")
        abs_img_path = resolve_data_path(rel_path, data_dir=self.data_dir)
        src = cache.get(abs_img_path)

        # 2. Strict boundary clamping within raster extents
        target_w = int(patch.get("width", 224))
        target_h = int(patch.get("height", 224))

        raw_x = int(patch.get("col_off", patch.get("x", 0)))
        raw_y = int(patch.get("row_off", patch.get("y", 0)))

        max_x = max(0, src.width - target_w)
        max_y = max(0, src.height - target_h)
        col_off = max(0, min(raw_x, max_x))
        row_off = max(0, min(raw_y, max_y))

        window = Window(col_off=col_off, row_off=row_off, width=target_w, height=target_h)

        # 3. Resolve spectral channel indices
        sensor_model = patch.get("sensor_model", "")
        if not sensor_model:
            sensor_model = "PlanetScope SuperDove" if src.count == 8 else "PlanetScope Dove Classic"
        band_indices = get_band_indices(sensor_model, self.mode, src.count)

        # 4. Out-of-core windowed read
        raw_data = src.read(indexes=band_indices, window=window)  # (C, 224, 224) uint16

        # 5. Surface reflectance normalization [0..10000] -> [0.0..1.0]
        clipped = np.clip(raw_data, 0, 10000).astype(np.float32)
        pixel_values = torch.from_numpy(clipped / 10000.0)

        # 6. Calculate valid pixel ratio (non-zero pixels across channels)
        valid_pixel_ratio = float((raw_data > 0).mean())

        # 7. Spatial transform and native UTM bounding box
        patch_transform = rasterio.windows.transform(window, src.transform)
        b = rasterio.windows.bounds(window, src.transform)
        bounds_tuple = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))  # (left, bottom, right, top)
        transform_tuple = (
            float(patch_transform.a), float(patch_transform.b), float(patch_transform.c),
            float(patch_transform.d), float(patch_transform.e), float(patch_transform.f),
        )

        # 8. Read auxiliary UDM2 quality mask if available
        udm2_rel = patch.get("udm2_relative_path") or patch.get("udm2_path")
        udm2_tensor: Optional[torch.Tensor] = None
        if udm2_rel:
            abs_udm_path = resolve_data_path(udm2_rel, data_dir=self.data_dir)
            if abs_udm_path.exists():
                try:
                    udm_src = cache.get(abs_udm_path)
                    # UDM2 has 8 quality bands
                    udm2_raw = udm_src.read(indexes=list(range(1, 9)), window=window)
                    udm2_tensor = torch.from_numpy(udm2_raw.astype(np.uint8))
                except Exception:
                    udm2_tensor = None

        metadata = {
            "patch_id": str(patch.get("patch_id", f"{patch.get('scene_id')}_{col_off}_{row_off}")),
            "scene_id": str(patch.get("scene_id", "")),
            "city": str(patch.get("city", "")),
            "acquisition_date": patch.get("acquisition_date"),
            "crs": src.crs.to_string() if src.crs else "UNKNOWN",
            "bounds": bounds_tuple,
            "transform": transform_tuple,
            "valid_pixel_ratio": float(valid_pixel_ratio),
            "sensor_model": sensor_model,
            "mode": self.mode.value,
        }

        return {
            "pixel_values": pixel_values,
            "udm2": udm2_tensor,
            "metadata": metadata,
        }

    def close(self) -> None:
        """Explicitly closes worker handle cache."""
        if self._handle_cache is not None:
            self._handle_cache.close()
            self._handle_cache = None

    def __del__(self) -> None:
        self.close()


# ─────────────────────────────────────────────────────────────────────────────
# Custom Batch Collate Function
# ─────────────────────────────────────────────────────────────────────────────

def geospatial_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate function supporting variable UDM2 availability across a batch.
    
    If some or all items lack UDM2, creates a zero-filled tensor and provides
    a boolean mask `has_udm2: torch.BoolTensor(B)`.
    """
    if not batch:
        return {}

    # 1. Stack spectral pixel values
    pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)

    # 2. Check UDM2 availability
    has_udm2_list = [item["udm2"] is not None for item in batch]
    has_udm2 = torch.tensor(has_udm2_list, dtype=torch.bool)

    if all(has_udm2_list):
        udm2_batch = torch.stack([item["udm2"] for item in batch], dim=0)
    elif not any(has_udm2_list):
        udm2_batch = None
    else:
        # Mixed batch: allocate (B, 8, 224, 224) uint8
        B = len(batch)
        udm2_batch = torch.zeros((B, 8, 224, 224), dtype=torch.uint8)
        for i, item in enumerate(batch):
            if item["udm2"] is not None:
                udm2_batch[i] = item["udm2"]

    # 3. Collate metadata dictionary of lists
    first_meta = batch[0]["metadata"]
    metadata_batch: Dict[str, List[Any]] = {k: [] for k in first_meta.keys()}
    for item in batch:
        for k, v in item["metadata"].items():
            metadata_batch[k].append(v)

    return {
        "pixel_values": pixel_values,
        "udm2": udm2_batch,
        "has_udm2": has_udm2,
        "metadata": metadata_batch,
    }
