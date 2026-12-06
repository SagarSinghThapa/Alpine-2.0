from __future__ import annotations

from fastapi import APIRouter

from backend.app.schemas.assistant import (
    AssistantQueryRequest,
    AssistantQueryResponse,
)
from backend.app.services.agentic_assistant import GroundedAgenticAssistant

router = APIRouter()
_assistant = GroundedAgenticAssistant()


@router.post(
    "/query",
    response_model=AssistantQueryResponse,
    summary="Query grounded agentic travel assistant",
)
def query_assistant(req: AssistantQueryRequest) -> AssistantQueryResponse:
    """Execute sandboxed tool calls and return grounded travel guidance."""
    return _assistant.answer_query(req)
