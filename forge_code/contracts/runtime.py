from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from .base import StrictModel
from .versions import CHECKPOINT_SCHEMA_VERSION, SESSION_SCHEMA_VERSION


class RuntimeIdentity(StrictModel):
    session_id: str = ""
    cwd: str = ""
    model: str = ""
    model_client: str = ""
    approval_policy: str = ""
    read_only: bool = False
    max_steps: int = 0
    max_new_tokens: int = 0
    feature_flags: dict[str, bool] = Field(default_factory=dict)
    shell_env_allowlist: list[str] = Field(default_factory=list)
    workspace_fingerprint: str = ""
    tool_signature: str = ""


class ResumeState(StrictModel):
    status: str = "no-checkpoint"
    stale_paths: list[str] = Field(default_factory=list)
    runtime_identity_mismatch_fields: list[str] = Field(default_factory=list)
    stale_summary_invalidations: int = 0


class CheckpointKeyFile(StrictModel):
    path: str
    freshness: dict[str, Any] | str | None = None


class Checkpoint(StrictModel):
    checkpoint_id: str
    parent_checkpoint_id: str = ""
    schema_version: str = CHECKPOINT_SCHEMA_VERSION
    created_at: str = ""
    current_goal: str = ""
    completed: list[str] = Field(default_factory=list)
    excluded: list[str] = Field(default_factory=list)
    current_blocker: str = ""
    next_step: str = ""
    key_files: list[CheckpointKeyFile] = Field(default_factory=list)
    freshness: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    runtime_identity: dict[str, Any] = Field(default_factory=dict)


class CheckpointStore(StrictModel):
    current_id: str = ""
    items: dict[str, Checkpoint] = Field(default_factory=dict)


class MessageHistoryEntry(StrictModel):
    role: Literal["user", "assistant"]
    content: str
    created_at: str = ""


class ToolHistoryEntry(StrictModel):
    role: Literal["tool"]
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    content: str
    created_at: str = ""
    call_id: str = ""
    corrections: list[dict[str, Any]] = Field(default_factory=list)


HistoryEntry = Annotated[MessageHistoryEntry | ToolHistoryEntry, Field(discriminator="role")]


class SessionDocument(StrictModel):
    schema_version: str = SESSION_SCHEMA_VERSION
    id: str
    created_at: str = ""
    workspace_root: str = ""
    history: list[HistoryEntry] = Field(default_factory=list)
    memory: dict[str, Any] = Field(default_factory=dict)
    checkpoints: CheckpointStore = Field(default_factory=CheckpointStore)
    runtime_identity: RuntimeIdentity = Field(default_factory=RuntimeIdentity)
    resume_state: ResumeState = Field(default_factory=ResumeState)
