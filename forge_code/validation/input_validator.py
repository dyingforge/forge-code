from __future__ import annotations

import json
from typing import Any, Generic, TypeVar

from pydantic import Field, ValidationError

from ..contracts.base import StrictModel
from ..contracts.tools import TOOL_ARG_MODELS, tool_contracts
from .coercion import coerce_arguments
from .errors import PathEscapeError, ValidationFailure, ValidationIssue

ArgsT = TypeVar("ArgsT", bound=StrictModel)


class ValidatedToolCall(StrictModel, Generic[ArgsT]):
    name: str
    args: ArgsT
    raw_args: dict[str, Any]
    corrections: list[dict[str, Any]] = Field(default_factory=list)


def validate_tool_call(name: str, args: Any, *, context=None) -> ValidatedToolCall:
    if name not in TOOL_ARG_MODELS:
        failure = ValidationFailure(code="unknown_tool", message=f"unknown tool '{name}'")
        failure.raise_error()
    if args is None:
        args = {}
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError as exc:
            failure = ValidationFailure(message=f"arguments must be valid JSON: {exc}")
            failure.raise_error()
    if not isinstance(args, dict):
        failure = ValidationFailure(message="arguments must be an object")
        failure.raise_error()

    contract = tool_contracts()[name]
    schema = contract.json_schema()
    coerced, corrections = coerce_arguments(schema, args)
    model_cls = TOOL_ARG_MODELS[name]
    try:
        typed = model_cls.model_validate(coerced, strict=True)
    except ValidationError as exc:
        issues = [
            ValidationIssue(
                loc=[str(part) for part in err.get("loc", ())],
                msg=err.get("msg", "invalid"),
                type=err.get("type", "value_error"),
                input=err.get("input"),
            )
            for err in exc.errors()
        ]
        message = "; ".join(f"{'.'.join(map(str, issue.loc))}: {issue.msg}" if issue.loc else issue.msg for issue in issues)
        failure = ValidationFailure(message=message or str(exc), issues=issues, corrections=corrections)
        failure.raise_error()

    if context is not None:
        try:
            _validate_domain(context, name, typed)
        except ValueError as exc:
            failure = ValidationFailure(
                code="path_escape" if isinstance(exc, PathEscapeError) else "invalid_arguments",
                message=str(exc),
                issues=[
                    ValidationIssue(
                        msg=str(exc),
                        type="domain_validation_error",
                    )
                ],
                corrections=corrections,
            )
            failure.raise_error()

    result_type = ValidatedToolCall[model_cls]
    return result_type(name=name, args=typed, raw_args=dict(args), corrections=corrections)


def _validate_domain(context, name: str, typed: StrictModel) -> None:
    data = typed.model_dump()
    if name == "list_files":
        path = context.path(data.get("path", "."))
        if not path.is_dir():
            raise ValueError("path is not a directory")
        return
    if name == "read_file":
        path = context.path(data["path"])
        if not path.is_file():
            raise ValueError("path is not a file")
        return
    if name == "search":
        context.path(data.get("path", "."))
        return
    if name == "run_shell":
        return
    if name == "write_file":
        path = context.path(data["path"])
        if path.exists() and path.is_dir():
            raise ValueError("path is a directory")
        return
    if name == "patch_file":
        path = context.path(data["path"])
        if not path.is_file():
            raise ValueError("path is not a file")
        text = path.read_text(encoding="utf-8")
        count = text.count(data["old_text"])
        if count != 1:
            raise ValueError(f"old_text must occur exactly once, found {count}")
        return
    if name == "delegate":
        if context.depth >= context.max_depth:
            raise ValueError("delegate depth exceeded")
        return
    if name == "index_tree":
        if getattr(context, "repo_index", None) is None:
            raise ValueError("repository index is unavailable")
        path = data.get("path", ".")
        if str(path).strip() not in {".", ""}:
            context.path(path)
        return
    if name == "index_symbol":
        if getattr(context, "repo_index", None) is None:
            raise ValueError("repository index is unavailable")
        return
    if name in {"index_deps", "file_summary"}:
        if getattr(context, "repo_index", None) is None:
            raise ValueError("repository index is unavailable")
        context.path(data["path"])
        return
