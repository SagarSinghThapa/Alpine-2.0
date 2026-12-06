from __future__ import annotations

from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query, Response

from backend.app.schemas.terrain import (
    InferenceScope,
    TerrainAnalyticsSummary,
    TerrainAnalyzeRequest,
    TerrainJobStatus,
    TerrainModelInfo,
    TerrainPreflightResponse,
)
from backend.app.services.terrain_analysis import (
    cancel_terrain_job,
    export_analytics_csv,
    get_existing_result,
    get_terrain_job,
    list_compatible_models,
    run_preflight,
    start_terrain_job,
)

router = APIRouter()


@router.get("/models", response_model=List[TerrainModelInfo], summary="List compatible terrain models")
def get_models() -> List[TerrainModelInfo]:
    """Return compatible historical checkpoints with experimental provenance."""
    return list_compatible_models()


@router.get("/preflight", response_model=TerrainPreflightResponse, summary="Check raster and compute resource preflight")
def preflight_check(
    scene_id: str = Query(default="manali_jun26"),
    scope: InferenceScope = Query(default="quick_preview"),
    preview_size: int = Query(default=512, ge=256, le=1024),
) -> TerrainPreflightResponse:
    """Return raster dimensions, RAM/VRAM/disk availability, and workload estimate."""
    return run_preflight(scene_id=scene_id, scope=scope, preview_size=preview_size)


@router.post("/analyze", response_model=TerrainJobStatus, summary="Start background terrain analysis job")
def analyze_terrain(req: TerrainAnalyzeRequest) -> TerrainJobStatus:
    """Launch bounded background terrain inference (single GPU job lock enforced)."""
    try:
        return start_terrain_job(req)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/jobs/{job_id}", response_model=TerrainJobStatus, summary="Get terrain job status")
def job_status(job_id: str) -> TerrainJobStatus:
    """Poll background terrain inference job progress."""
    return get_terrain_job(job_id)


@router.post("/jobs/{job_id}/cancel", response_model=TerrainJobStatus, summary="Cancel terrain job")
def cancel_job(job_id: str) -> TerrainJobStatus:
    """Request cancellation of a running or queued terrain job."""
    return cancel_terrain_job(job_id)


@router.get("/results/{region_id}", response_model=Optional[TerrainAnalyticsSummary], summary="Get existing terrain results")
def existing_results(
    region_id: str,
    scene_id: Optional[str] = None,
    model_id: Optional[str] = None,
    result_key: Optional[str] = None,
    scope: Optional[InferenceScope] = None,
) -> Optional[TerrainAnalyticsSummary]:
    """Return terrain analytics matching the exact (region, scene, model, scope) key."""
    return get_existing_result(
        region_id, scene_id=scene_id, model_id=model_id, result_key=result_key, scope=scope
    )


@router.get("/export/{region_id}/csv", summary="Export terrain class statistics as CSV")
def export_csv(
    region_id: str,
    scene_id: Optional[str] = None,
    model_id: Optional[str] = None,
    result_key: Optional[str] = None,
):
    """Download per-class terrain statistics CSV (excluding restricted imagery)."""
    csv_text = export_analytics_csv(
        region_id, scene_id=scene_id, model_id=model_id, result_key=result_key
    )
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{region_id.lower()}_terrain_stats.csv"'},
    )
