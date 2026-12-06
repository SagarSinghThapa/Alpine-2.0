---
phase: "12"
plan: "02"
subsystem: "agentic-ai"
tags: ["agentic-ai", "tool-sandbox", "safety-guardrails", "prompt-injection"]
requires:
  - "Phase 10 Suitability & Climate Engines"
  - "Phase 11 FastAPI Backend & Registry Service"
provides:
  - "backend/app/services/agentic_assistant.py (deterministic sandboxed tool router + safety gate)"
  - "backend/app/routers/assistant.py (POST /api/v1/assistant/query)"
  - "frontend/src/components/assistant/AssistantPanel.tsx"
  - "tests/test_agent_safety.py"
duration: "10m"
completed: "2026-12-06"
---

# Plan 12-02 Summary: Grounded Agentic AI Assistant & Safety Guardrails

Implemented `GroundedAgenticAssistant` (`backend/app/services/agentic_assistant.py`) executing sandboxed tool calls (`query_study_regions`, `query_climate_baseline`, `query_suitability`) with hard pre/post safety gates refusing unsafe travel overrides and prompt-injection attempts, wired to `POST /api/v1/assistant/query` and `AssistantPanel.tsx`.

## Verification
- `pytest tests/test_agent_safety.py -v`: **6 passed** (included in 25 passed across Phase 11/12 suites in `13.28s`)
