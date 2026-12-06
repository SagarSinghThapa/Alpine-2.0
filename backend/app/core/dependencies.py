from __future__ import annotations

from functools import lru_cache

from alpine_explorer.core.historical_engine import HistoricalClimateEngine
from alpine_explorer.core.suitability_engine import EnvironmentalSuitabilityEngine


@lru_cache(maxsize=1)
def get_climate_engine() -> HistoricalClimateEngine:
    """Singleton HistoricalClimateEngine for the application lifetime."""
    return HistoricalClimateEngine()


@lru_cache(maxsize=1)
def get_suitability_engine() -> EnvironmentalSuitabilityEngine:
    """Singleton EnvironmentalSuitabilityEngine sharing the climate engine."""
    return EnvironmentalSuitabilityEngine(climate_engine=get_climate_engine())
