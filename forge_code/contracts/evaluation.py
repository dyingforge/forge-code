from __future__ import annotations

from typing import Any

from pydantic import Field, field_validator, model_validator

from .base import StrictModel
from .versions import BENCHMARK_SCHEMA_VERSION, REPLAY_CASE_SCHEMA_VERSION


class BenchmarkTask(StrictModel):
    id: str
    prompt: str
    fixture_repo: str
    allowed_tools: list[str]
    step_budget: int = Field(ge=1)
    expected_artifact: str
    verifier: str
    category: str
    setup: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "prompt", "fixture_repo", "expected_artifact", "verifier", "category")
    @classmethod
    def non_empty(cls, value: str) -> str:
        text = str(value).strip()
        if not text:
            raise ValueError("must not be empty")
        return text

    @field_validator("allowed_tools")
    @classmethod
    def tools_non_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("allowed_tools must be a non-empty list")
        normalized = [str(item).strip() for item in value]
        if any(not item for item in normalized):
            raise ValueError("allowed_tools entries must not be empty")
        return normalized


class Benchmark(StrictModel):
    schema_version: int = BENCHMARK_SCHEMA_VERSION
    description: str = ""
    tasks: list[BenchmarkTask]

    @model_validator(mode="after")
    def check_version_and_ids(self) -> Benchmark:
        if self.schema_version != BENCHMARK_SCHEMA_VERSION:
            raise ValueError("unsupported benchmark schema_version")
        if not self.tasks:
            raise ValueError("benchmark tasks must be a non-empty list")
        ids = [task.id for task in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate benchmark task id")
        return self


class ReplayTurn(StrictModel):
    step: int
    attempt: int | None = None
    parsed_kind: str | None = None
    model_output: str
    tool: dict[str, Any] | None = None
    expected_tool_status: str | None = None
    expected_result_digest: str | None = None
    security_event_type: str | None = None

class ReplayCase(StrictModel):
    schema_version: int = REPLAY_CASE_SCHEMA_VERSION
    case_id: str
    source_run_id: str = ""
    captured_at: str = ""
    runtime_identity: dict[str, Any] = Field(default_factory=dict)
    user_input: str
    fixture: dict[str, Any] = Field(default_factory=dict)
    setup: dict[str, Any] = Field(default_factory=dict)
    allowed_tools: list[str] | None = None
    step_budget: int = 0
    turns: list[ReplayTurn]
    recovery_expectations: dict[str, Any] = Field(default_factory=dict)
    context_baseline: dict[str, Any] = Field(default_factory=dict)
    final_delivery: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_case(self) -> ReplayCase:
        if self.schema_version != REPLAY_CASE_SCHEMA_VERSION:
            raise ValueError("unsupported replay case schema_version")
        if not self.turns:
            raise ValueError("replay case turns must be a non-empty list")
        if not any(turn.parsed_kind == "final" for turn in self.turns):
            raise ValueError("replay case must contain a final delivery turn")
        for turn in self.turns:
            if not str(turn.model_output):
                raise ValueError("replay case turn missing model_output")
            if turn.tool is not None and turn.expected_result_digest is None:
                raise ValueError("replay case tool turn missing expected_result_digest")
        return self
