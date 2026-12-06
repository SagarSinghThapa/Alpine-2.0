from __future__ import annotations

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """RFC 7807 Problem Details structured error envelope."""

    type: str = Field(description="URI reference identifying the problem type")
    title: str = Field(description="Short human-readable summary of the problem")
    status: int = Field(description="HTTP status code")
    detail: str = Field(description="Specific human-readable explanation")
    instance: str = Field(description="URI reference of the request occurrence")
    code: str = Field(description="Machine-readable application error code")
