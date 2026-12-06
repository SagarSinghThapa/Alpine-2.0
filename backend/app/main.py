from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from alpine_explorer.models.suitability_schemas import InconsistentAHPMatrixError
from backend.app.core.config import settings
from backend.app.routers import assistant, health, regions, suitability, terrain, tiles
from backend.app.schemas.common import ErrorDetail


def _problem_response(
    request: Request,
    status: int,
    title: str,
    detail: str,
    code: str,
    problem_type: str = "about:blank",
) -> JSONResponse:
    payload = ErrorDetail(
        type=problem_type,
        title=title,
        status=status,
        detail=detail,
        instance=str(request.url.path),
        code=code,
    )
    return JSONResponse(status_code=status, content=payload.model_dump())


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url=f"{settings.API_V1_STR}/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(InconsistentAHPMatrixError)
    async def ahp_matrix_handler(request: Request, exc: InconsistentAHPMatrixError):
        return _problem_response(
            request=request,
            status=422,
            title="Inconsistent AHP Pairwise Matrix",
            detail=str(exc),
            code="INCONSISTENT_AHP_MATRIX",
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        return _problem_response(
            request=request,
            status=422,
            title="Request Validation Error",
            detail=str(exc),
            code="VALIDATION_ERROR",
        )

    @app.exception_handler(KeyError)
    async def key_error_handler(request: Request, exc: KeyError):
        return _problem_response(
            request=request,
            status=404,
            title="Resource Not Found",
            detail=str(exc),
            code="RESOURCE_NOT_FOUND",
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return _problem_response(
            request=request,
            status=exc.status_code,
            title="HTTP Error",
            detail=str(exc.detail),
            code="HTTP_ERROR",
        )

    app.include_router(health.router, prefix=f"{settings.API_V1_STR}/health", tags=["Health"])
    app.include_router(regions.router, prefix=f"{settings.API_V1_STR}/regions", tags=["Regions"])
    app.include_router(tiles.router, prefix=f"{settings.API_V1_STR}/tiles", tags=["Tiles"])
    app.include_router(
        suitability.router,
        prefix=f"{settings.API_V1_STR}/suitability",
        tags=["Suitability"],
    )
    app.include_router(
        assistant.router,
        prefix=f"{settings.API_V1_STR}/assistant",
        tags=["Assistant"],
    )
    app.include_router(
        terrain.router,
        prefix=f"{settings.API_V1_STR}/terrain",
        tags=["Terrain"],
    )

    return app


app = create_app()
