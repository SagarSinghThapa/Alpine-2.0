from __future__ import annotations

import time
import torch
from fastapi import APIRouter

from backend.app.core.config import settings
from backend.app.core.dependencies import get_climate_engine, get_suitability_engine

router = APIRouter()
_START_TIME = time.monotonic()


@router.get("/", summary="System health and engine readiness probe")
def health_check():
    """Return service health, compute device, and readiness of core engines."""
    suitability_ready = "READY"
    climate_ready = "READY"
    try:
        get_climate_engine()
    except Exception:
        climate_ready = "ERROR"
    try:
        get_suitability_engine()
    except Exception:
        suitability_ready = "ERROR"

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    return {
        "status": "HEALTHY",
        "version": settings.VERSION,
        "uptime_seconds": round(time.monotonic() - _START_TIME, 2),
        "device": device,
        "engines": {
            "suitability_engine": suitability_ready,
            "historical_climate_engine": climate_ready,
            "tile_generator": "READY",
        },
        "tile_cache_path": str(settings.TILES_DIR),
    }
