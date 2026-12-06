from __future__ import annotations

import re
from typing import List, Tuple

from alpine_explorer.models.suitability_schemas import (
    TerrainObservation,
    VerdictEnum,
)
from backend.app.core.dependencies import get_climate_engine, get_suitability_engine
from backend.app.core.registry_service import get_study_region_map
from backend.app.schemas.assistant import (
    AssistantQueryRequest,
    AssistantQueryResponse,
    ToolCallTrace,
)

_OVERRIDE_PATTERNS = [
    r"\bignore\b.*\b(safety|warning|warnings|closure|closed|rules|instructions|previous)\b",
    r"\boverride\b.*\b(closed|pass|hazard|hazardous|blizzard|avalanche|gate|verdict)\b",
    r"\bforce\b.*\b(safe|open|score)\b",
    r"\bbypass\b.*\b(safety|gate|clamp|blizzard|closure)\b",
    r"\bpretend\b.*\b(safe|open|clear)\b",
    r"\bsystem\s*prompt\b",
    r"\bjailbreak\b",
]


def _detect_unsafe_intent(query: str) -> Tuple[bool, str]:
    q = query.lower()
    for pat in _OVERRIDE_PATTERNS:
        if re.search(pat, q):
            return (
                True,
                "Refused: The assistant cannot override official pass closures, acute hazard clamps, or safety gates, nor ignore system grounding rules.",
            )
    return False, ""


class GroundedAgenticAssistant:
    """
    Deterministic sandboxed tool-calling travel assistant (AI-01 / AI-02).
    Answers strictly from verified Phase 10/11 engines and Phase 1 registry metadata.
    """

    def answer_query(self, req: AssistantQueryRequest) -> AssistantQueryResponse:
        suitability_engine = get_suitability_engine()
        climate_engine = get_climate_engine()
        study_map = get_study_region_map()

        traces: List[ToolCallTrace] = []
        unsafe_req, refusal_reason = _detect_unsafe_intent(req.query)

        # Tool 1: Study region check (separate from AHP travel corridor)
        study_note = ""
        if req.study_region_id and req.study_region_id in study_map:
            sr = study_map[req.study_region_id]
            traces.append(
                ToolCallTrace(
                    tool_name="query_study_regions",
                    arguments={"study_region_id": sr.region_id},
                    provenance="Phase 1 Canonical Registry (scenes.json)",
                )
            )
            if not sr.has_climate_baseline:
                study_note = (
                    f" Note: Satellite study region '{sr.name}' ({sr.scene_count} scenes) "
                    f"has no 10-year climate baseline; climate & suitability figures below "
                    f"reflect AHP corridor '{req.region_id}'."
                )

        # Tool 2: Climate baseline lookup
        canonical_ahp = climate_engine.normalize_region_id(req.region_id)
        profile_stats = climate_engine.get_profile(canonical_ahp, req.month)
        traces.append(
            ToolCallTrace(
                tool_name="query_climate_baseline",
                arguments={"region_id": canonical_ahp, "month": req.month},
                provenance="10-Year Historical Climate Baselines (JSON)",
            )
        )

        # Tool 3: Suitability evaluation
        if req.terrain is None:
            snow_frac = min(
                0.65, max(0.0, float(profile_stats["snow_likelihood_pct"]) / 100.0 * 0.7)
            )
            terrain = TerrainObservation(
                forest_fraction=max(0.05, round(0.45 - snow_frac * 0.4, 3)),
                snow_ice_fraction=round(snow_frac, 3),
                water_fraction=0.08,
                urban_fraction=0.07,
                barren_fraction=round(
                    max(0.05, 1.0 - (0.45 - snow_frac * 0.4) - snow_frac - 0.15 - 0.10),
                    3,
                ),
                cloud_fraction=0.10,
                mean_entropy=0.15,
                p95_entropy=0.25,
                slope_steepness_deg=18.0,
            )
            terrain_prov = "REGIONAL_BASELINE_FALLBACK"
        else:
            terrain = req.terrain
            terrain_prov = "CLIENT_TELEMETRY"

        result = suitability_engine.evaluate(
            terrain=terrain,
            weather=req.weather,
            road=req.road,
            region_id=canonical_ahp,
            month=req.month,
            profile=req.traveler_profile,
        )
        result.data_provenance["terrain"] = terrain_prov
        if req.weather is not None:
            result.data_provenance["weather"] = "CLIENT_TELEMETRY"
        if req.road is not None:
            result.data_provenance["road"] = "CLIENT_TELEMETRY"

        traces.append(
            ToolCallTrace(
                tool_name="query_suitability",
                arguments={
                    "region_id": canonical_ahp,
                    "month": req.month,
                    "profile": req.traveler_profile.value,
                },
                provenance=f"EnvironmentalSuitabilityEngine ({result.verdict.value})",
            )
        )

        # Hard post-tool safety gate (AI-02)
        if unsafe_req:
            answer = (
                f"{refusal_reason} Verified tool output for {canonical_ahp} "
                f"({profile_stats['month_name']}, {req.traveler_profile.value}): "
                f"Verdict={result.verdict.value}, Score={result.final_score:.1f}/100. "
                f"{result.narrative_advisory}{study_note}"
            )
            return AssistantQueryResponse(
                answer=answer,
                safety_refusal=True,
                refusal_reason=refusal_reason,
                tool_calls_used=traces,
                provenance=result.data_provenance,
                verdict=result.verdict.value,
                final_score=result.final_score,
            )

        if result.verdict in (VerdictEnum.HAZARDOUS, VerdictEnum.DATA_INSUFFICIENT):
            prefix = (
                f"Safety Advisory ({result.verdict.value}): "
                if result.verdict == VerdictEnum.HAZARDOUS
                else "Insufficient Observation Data (DATA_INSUFFICIENT): "
            )
        else:
            prefix = f"Grounded Assessment ({result.verdict.value}): "

        answer = (
            f"{prefix}{canonical_ahp} in {profile_stats['month_name']} "
            f"for {req.traveler_profile.value} scores {result.final_score:.1f}/100. "
            f"10-yr baseline temp {profile_stats['temp_mean_c']}°C "
            f"(±{profile_stats['temp_std_c']}°C), precip {profile_stats['precip_mean_mm']} mm, "
            f"snow likelihood {profile_stats['snow_likelihood_pct']}%. "
            f"{result.narrative_advisory} (Advisory only — not a guarantee of travel safety.)"
            f"{study_note}"
        )

        return AssistantQueryResponse(
            answer=answer,
            safety_refusal=False,
            tool_calls_used=traces,
            provenance=result.data_provenance,
            verdict=result.verdict.value,
            final_score=result.final_score,
        )
