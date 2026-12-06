from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

InferenceScope = Literal["quick_preview", "selected_area", "full_scene"]


class TerrainModelInfo(BaseModel):
    """Compatible historical model checkpoint metadata."""

    model_id: str
    name: str
    checkpoint_path: str
    available: bool
    experimental: bool = True
    benchmark_note: str


class TerrainAnalyzeRequest(BaseModel):
    """Request to start bounded background terrain inference."""

    region_id: str = Field(default="Manali")
    scene_id: str = Field(default="manali_jun26")
    model_id: str = Field(default="phase6_4_best")
    scope: InferenceScope = Field(default="quick_preview")
    preview_size: int = Field(default=512, ge=256, le=1024)
    aoi_bbox: Optional[List[float]] = Field(
        default=None,
        description="Optional [west, south, east, north] in WGS84 for selected_area scope",
    )


class TerrainPreflightResponse(BaseModel):
    """Resource preflight diagnostics before launching terrain inference."""

    scene_id: str
    scope: InferenceScope
    raster_width: int
    raster_height: int
    effective_width: int
    effective_height: int
    bands: int
    estimated_windows: int
    estimated_memmap_mb: float
    free_ram_gb: float
    free_disk_gb: float
    gpu_name: str
    gpu_vram_gb: float
    feasible: bool
    warnings: List[str] = Field(default_factory=list)
    blocking_reason: Optional[str] = None


class TerrainClassStat(BaseModel):
    """Per-class terrain distribution statistics excluding NoData."""

    class_id: int
    class_name: str
    pixel_count: int
    percentage: float
    area_km2: float
    color_hex: str


class TerrainAnalyticsSummary(BaseModel):
    """Scientific terrain analytics computed from classified & entropy rasters."""

    result_key: str
    region_id: str
    scene_id: str
    acquisition_date: str
    sensor_type: str
    spectral_mode: str
    scope: InferenceScope
    aoi_dims: str
    aoi_bounds_wgs84: Optional[List[float]] = None
    full_scene_bounds_wgs84: Optional[List[float]] = None
    aoi_coverage_of_scene_pct: Optional[float] = None
    model_id: str
    model_fingerprint: str
    inference_config: dict
    experimental_label: str = "EXPERIMENTAL"
    diagnostic_warning: Optional[str] = None
    total_valid_pixels: int
    valid_coverage_pct: float
    entropy_available: bool = True
    mean_entropy: Optional[float] = None
    snow_ice_pct: float
    cloud_pct: float
    uncertain_pct: float = 0.0
    udm2_available: bool = False
    udm2_snow_pct: Optional[float] = None
    udm2_cloud_pct: Optional[float] = None
    udm2_shadow_pct: Optional[float] = None
    udm2_haze_pct: Optional[float] = None
    udm2_disagreement_pct: Optional[float] = None
    spectral_diagnostics: Optional[dict] = None
    elapsed_seconds: float = 0.0
    peak_vram_mb: float = 0.0
    abstention_config: dict = Field(default_factory=dict)
    class_stats: List[TerrainClassStat]
    raw_class_stats: List[TerrainClassStat] = Field(default_factory=list)
    classified_cog_path: str
    uncertainty_cog_path: str
    geojson_path: str


class TerrainJobStatus(BaseModel):
    """Background terrain inference job state with live pipeline stage telemetry."""

    job_id: str
    status: str  # QUEUED | RUNNING | COMPLETED | CANCELLED | FAILED
    stage: str
    completed_windows: int = 0
    total_windows: int = 0
    progress_pct: int = Field(ge=0, le=100)
    elapsed_seconds: float = 0.0
    eta_seconds: Optional[float] = None
    peak_vram_mb: float = 0.0
    message: str
    region_id: str
    scene_id: str
    model_id: str
    scope: InferenceScope = "quick_preview"
    analytics: Optional[TerrainAnalyticsSummary] = None
    error: Optional[str] = None
