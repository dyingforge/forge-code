from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .base import StrictModel


class ToolCallAction(StrictModel):
    kind: Literal["tool"] = "tool"
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: str = ""
    raw_arguments: str = ""
    argument_error: str = ""


class FinalAction(StrictModel):
    kind: Literal["final"] = "final"
    text: str


class RetryAction(StrictModel):
    kind: Literal["retry"] = "retry"
    notice: str


class ModelRequest(StrictModel):
    prompt: str
    max_output_tokens: int = 512
    tools: list[dict[str, Any]] = Field(default_factory=list)
    tool_choice: str | dict[str, Any] = "auto"
    prompt_cache_key: str | None = None
    prompt_cache_retention: str | None = None
    temperature: float | None = None
    previous_response_id: str | None = None
    input_items: list[dict[str, Any]] = Field(default_factory=list)
    parallel_tool_calls: bool = True


class ModelResponse(StrictModel):
    actions: list[ToolCallAction | FinalAction | RetryAction] = Field(default_factory=list)
    response_id: str = ""
    raw_text: str = ""
    usage: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    output_items: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def primary(self) -> ToolCallAction | FinalAction | RetryAction:
        if not self.actions:
            return RetryAction(notice="model returned an empty response")
        return self.actions[0]
