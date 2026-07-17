from __future__ import annotations

from typing import Any

from pydantic import ConfigDict, Field

from .base import StrictModel


class TraceEvent(StrictModel):
    event: str
    created_at: str = ""

    model_config = ConfigDict(extra="allow", validate_assignment=True)


class TapeEntry(StrictModel):
    tape_event: str
    created_at: str = ""

    model_config = ConfigDict(extra="allow", validate_assignment=True)


class Report(StrictModel):
    run_id: str = ""
    task_id: str = ""
    status: str = ""
    stop_reason: str = ""
    final_answer: str = ""
    tool_steps: int = 0
    attempts: int = 0
    checkpoint_id: str = ""
    resume_status: str = ""
    task_state: dict[str, Any] = Field(default_factory=dict)
    prompt_metadata: dict[str, Any] = Field(default_factory=dict)
    durable_promotions: list[Any] = Field(default_factory=list)
    durable_rejections: list[Any] = Field(default_factory=list)
    durable_superseded: list[Any] = Field(default_factory=list)
    redacted_env: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="allow", validate_assignment=True)
