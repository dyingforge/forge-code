import re

from pydantic import Field

from .contracts.base import StrictModel
from .validation.errors import PathEscapeError, ToolValidationError
from .validation.input_validator import validate_tool_call
from .workspace import clip


class ToolExecutionMetadata(StrictModel):
    tool_status: str
    tool_error_code: str = ""
    security_event_type: str = ""
    risk_level: str = "low"
    read_only: bool = True
    affected_paths: list[str] = Field(default_factory=list)
    workspace_changed: bool = False
    workspace_fingerprint: str = ""
    diff_summary: list[str] = Field(default_factory=list)
    corrections: list[dict] = Field(default_factory=list)
    validation_issues: list[dict] = Field(default_factory=list)

    def to_dict(self):
        data = self.model_dump()
        if not data.get("workspace_fingerprint"):
            data.pop("workspace_fingerprint", None)
        return data

    def __getitem__(self, key):
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)


class ToolExecutionResult(StrictModel):
    content: str
    metadata: ToolExecutionMetadata
    arguments: dict = Field(default_factory=dict)


def _metadata(
    tool_status,
    tool_error_code="",
    security_event_type="",
    risk_level="low",
    read_only=True,
    affected_paths=None,
    workspace_changed=False,
    workspace_fingerprint="",
    diff_summary=None,
    corrections=None,
    validation_issues=None,
):
    return ToolExecutionMetadata(
        tool_status=tool_status,
        tool_error_code=tool_error_code,
        security_event_type=security_event_type,
        risk_level=risk_level,
        read_only=read_only,
        affected_paths=list(affected_paths or []),
        workspace_changed=bool(workspace_changed),
        workspace_fingerprint=workspace_fingerprint or "",
        diff_summary=list(diff_summary or []),
        corrections=list(corrections or []),
        validation_issues=list(validation_issues or []),
    )


class ToolExecutor:
    def __init__(self, agent):
        self.agent = agent

    def execute(self, name, args):
        agent = self.agent
        if agent.allowed_tools is not None and name not in agent.allowed_tools:
            return ToolExecutionResult(
                content=f"error: tool '{name}' is not allowed in this run",
                metadata=_metadata(
                    "rejected",
                    tool_error_code="tool_not_allowed",
                    risk_level="high",
                    read_only=False,
                ),
            )

        tool = agent.tools.get(name)
        if tool is None:
            return ToolExecutionResult(
                content=f"error: unknown tool '{name}'",
                metadata=_metadata(
                    "rejected",
                    tool_error_code="unknown_tool",
                    risk_level="high",
                    read_only=False,
                ),
            )

        corrections = []
        try:
            validated = validate_tool_call(name, args, context=agent.tool_context())
            corrections = list(validated.corrections)
            typed_args = validated.args.model_dump()
        except Exception as exc:
            failure = exc.failure if isinstance(exc, ToolValidationError) else None
            example = agent.tool_example(name)
            message = f"error: invalid arguments for {name}: {exc}"
            if example:
                message += f"\nexample: {example}"
            security_event_type = (
                "path_escape"
                if failure is not None and failure.code == "path_escape"
                else ""
            )
            return ToolExecutionResult(
                content=message,
                metadata=_metadata(
                    "rejected",
                    tool_error_code=failure.code if failure is not None else "invalid_arguments",
                    security_event_type=security_event_type,
                    risk_level="high" if tool["risky"] else "low",
                    read_only=not tool["risky"],
                    corrections=failure.corrections if failure is not None else [],
                    validation_issues=[
                        issue.model_dump() for issue in failure.issues
                    ] if failure is not None else [],
                ),
            )

        if agent.repeated_tool_call(name, typed_args):
            return ToolExecutionResult(
                content=f"error: repeated identical tool call for {name}; choose a different tool or return a final answer",
                metadata=_metadata(
                    "rejected",
                    tool_error_code="repeated_identical_call",
                    risk_level="high" if tool["risky"] else "low",
                    read_only=not tool["risky"],
                    corrections=corrections,
                ),
                arguments=typed_args,
            )

        if tool["risky"] and not agent.approve(name, typed_args):
            return ToolExecutionResult(
                content=f"error: approval denied for {name}",
                metadata=_metadata(
                    "rejected",
                    tool_error_code="approval_denied",
                    security_event_type="read_only_block" if agent.read_only else "approval_denied",
                    risk_level="high",
                    read_only=False,
                    corrections=corrections,
                ),
                arguments=typed_args,
            )

        before_snapshot = agent.capture_workspace_snapshot() if tool["risky"] else {}
        after_snapshot = before_snapshot
        try:
            content = clip(tool["run"](typed_args))
            after_snapshot = agent.capture_workspace_snapshot() if tool["risky"] else before_snapshot
            affected_paths, diff_summary = agent.diff_workspace_snapshots(before_snapshot, after_snapshot)
            workspace_changed = bool(affected_paths)
            tool_status = "ok"
            tool_error_code = ""
            if name == "run_shell":
                match = re.search(r"exit_code:\s*(-?\d+)", content)
                exit_code = int(match.group(1)) if match else 0
                if exit_code != 0 and workspace_changed:
                    tool_status = "partial_success"
                    tool_error_code = "tool_partial_success"
                elif exit_code != 0:
                    tool_status = "error"
                    tool_error_code = "tool_failed"
            agent.update_memory_after_tool(name, typed_args, content)
            metadata = _metadata(
                tool_status,
                tool_error_code=tool_error_code,
                risk_level="high" if tool["risky"] else "low",
                read_only=not tool["risky"],
                affected_paths=affected_paths,
                workspace_changed=workspace_changed,
                workspace_fingerprint=agent.workspace.fingerprint(),
                diff_summary=diff_summary,
                corrections=corrections,
            )
            if hasattr(agent, "update_repo_index_after_tool"):
                agent.update_repo_index_after_tool(name, typed_args, metadata.to_dict())
            agent.record_process_note_for_tool(name, metadata.to_dict())
            return ToolExecutionResult(content=content, metadata=metadata, arguments=typed_args)
        except Exception as exc:
            after_snapshot = agent.capture_workspace_snapshot() if tool["risky"] else before_snapshot
            affected_paths, diff_summary = agent.diff_workspace_snapshots(before_snapshot, after_snapshot)
            workspace_changed = bool(affected_paths)
            security_event_type = "path_escape" if isinstance(exc, PathEscapeError) else ""
            metadata = _metadata(
                "partial_success" if workspace_changed else "error",
                tool_error_code="tool_partial_success" if workspace_changed else "tool_failed",
                security_event_type=security_event_type,
                risk_level="high" if tool["risky"] else "low",
                read_only=not tool["risky"],
                affected_paths=affected_paths,
                workspace_changed=workspace_changed,
                workspace_fingerprint=agent.workspace.fingerprint(),
                diff_summary=diff_summary,
                corrections=corrections,
            )
            if workspace_changed and hasattr(agent, "update_repo_index_after_tool"):
                agent.update_repo_index_after_tool(name, typed_args, metadata.to_dict())
            agent.record_process_note_for_tool(name, metadata.to_dict())
            return ToolExecutionResult(
                content=f"error: tool {name} failed: {exc}",
                metadata=metadata,
                arguments=typed_args,
            )
