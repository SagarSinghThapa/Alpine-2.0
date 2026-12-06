from __future__ import annotations

from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or defaults."""

    API_V1_STR: str = "/api/v1"
    PROJECT_NAME: str = "Alpine Explorer 2.0 Geospatial & Suitability API"
    VERSION: str = "2.0.0"
    ALLOWED_ORIGINS: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    TILES_DIR: Path = Path("outputs/tiles")
    CACHE_CONTROL_TILES: str = "public, max-age=86400, immutable"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
