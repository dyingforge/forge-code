from __future__ import annotations

from typing import Annotated, Any, Callable, Type

from pydantic import Field, StrictInt, field_validator, model_validator

from .base import StrictModel


class ListFilesArgs(StrictModel):
    path: str = "."


class ReadFileArgs(StrictModel):
    path: str
    start: Annotated[StrictInt, Field(ge=1)] = 1
    end: Annotated[StrictInt, Field(ge=1)] = 200

    @field_validator("path")
    @classmethod
    def path_required(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("path must not be empty")
        return value

    @model_validator(mode="after")
    def valid_line_range(self):
        if self.end < self.start:
            raise ValueError("end must be greater than or equal to start")
        return self


class SearchArgs(StrictModel):
    pattern: str
    path: str = "."

    @field_validator("pattern")
    @classmethod
    def pattern_required(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("pattern must not be empty")
        return value


class RunShellArgs(StrictModel):
    command: str
    timeout: Annotated[StrictInt, Field(ge=1, le=120)] = 20

    @field_validator("command")
    @classmethod
    def command_required(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("command must not be empty")
        return value


class WriteFileArgs(StrictModel):
    path: str
    content: str

    @field_validator("path")
    @classmethod
    def path_required(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("path must not be empty")
        return value


class PatchFileArgs(StrictModel):
    path: str
    old_text: str
    new_text: str

    @field_validator("path")
    @classmethod
    def path_required(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("path must not be empty")
        return value

    @field_validator("old_text")
    @classmethod
    def old_text_required(cls, value: str) -> str:
        if not value:
            raise ValueError("old_text must not be empty")
        return value


class DelegateArgs(StrictModel):
    task: str
    max_steps: Annotated[StrictInt, Field(ge=1, le=20)] = 3

    @field_validator("task")
    @classmethod
    def task_required(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("task must not be empty")
        return value


class IndexTreeArgs(StrictModel):
    path: str = "."
    depth: Annotated[StrictInt, Field(ge=1, le=8)] = 2


class IndexSymbolArgs(StrictModel):
    name: str

    @field_validator("name")
    @classmethod
    def name_required(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("name must not be empty")
        return value


class IndexDepsArgs(StrictModel):
    path: str

    @field_validator("path")
    @classmethod
    def path_required(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("path must not be empty")
        return value


class FileSummaryArgs(StrictModel):
    path: str

    @field_validator("path")
    @classmethod
    def path_required(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("path must not be empty")
        return value


TOOL_ARG_MODELS: dict[str, Type[StrictModel]] = {
    "list_files": ListFilesArgs,
    "read_file": ReadFileArgs,
    "search": SearchArgs,
    "run_shell": RunShellArgs,
    "write_file": WriteFileArgs,
    "patch_file": PatchFileArgs,
    "delegate": DelegateArgs,
    "index_tree": IndexTreeArgs,
    "index_symbol": IndexSymbolArgs,
    "index_deps": IndexDepsArgs,
    "file_summary": FileSummaryArgs,
}


class ToolContract(StrictModel):
    name: str
    description: str
    risky: bool
    args_model: Type[StrictModel]
    runner: Callable[..., str] | None = None

    model_config = {"extra": "forbid", "arbitrary_types_allowed": True}

    def json_schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return _normalize_schema(schema)

    def openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": _openai_strict_schema(self.json_schema()),
            "strict": True,
        }

    def prompt_fields(self) -> str:
        props = self.json_schema().get("properties", {})
        required = set(self.json_schema().get("required", []))
        parts = []
        for key, meta in props.items():
            type_name = meta.get("type", "any")
            if "default" in meta:
                parts.append(f"{key}: {type_name}={meta['default']!r}")
            elif key in required:
                parts.append(f"{key}: {type_name}")
            else:
                parts.append(f"{key}: {type_name}?")
        return ", ".join(parts)


def _normalize_schema(schema: dict[str, Any]) -> dict[str, Any]:
    defs = schema.pop("$defs", None) or schema.pop("definitions", None)
    if defs:
        schema = _inline_refs(schema, defs)
    if "properties" in schema:
        for key, value in list(schema["properties"].items()):
            schema["properties"][key] = _normalize_schema(value) if isinstance(value, dict) else value
        schema["additionalProperties"] = False
    return schema


def _openai_strict_schema(node: Any) -> Any:
    if isinstance(node, dict):
        result = {
            key: _openai_strict_schema(value)
            for key, value in node.items()
            if key != "default"
        }
        if "properties" in result:
            result["additionalProperties"] = False
            result["required"] = sorted(result["properties"])
        return result
    if isinstance(node, list):
        return [_openai_strict_schema(item) for item in node]
    return node


def _inline_refs(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        if "$ref" in node:
            ref = node["$ref"]
            name = ref.rsplit("/", 1)[-1]
            return _inline_refs(defs[name], defs)
        return {key: _inline_refs(value, defs) for key, value in node.items()}
    if isinstance(node, list):
        return [_inline_refs(item, defs) for item in node]
    return node


def tool_contracts() -> dict[str, ToolContract]:
    return {
        "list_files": ToolContract(
            name="list_files",
            description="List files in the workspace.",
            risky=False,
            args_model=ListFilesArgs,
        ),
        "read_file": ToolContract(
            name="read_file",
            description="Read a UTF-8 file by line range.",
            risky=False,
            args_model=ReadFileArgs,
        ),
        "search": ToolContract(
            name="search",
            description="Search the workspace with rg or a simple fallback.",
            risky=False,
            args_model=SearchArgs,
        ),
        "run_shell": ToolContract(
            name="run_shell",
            description="Run a shell command in the repo root.",
            risky=True,
            args_model=RunShellArgs,
        ),
        "write_file": ToolContract(
            name="write_file",
            description="Write a text file.",
            risky=True,
            args_model=WriteFileArgs,
        ),
        "patch_file": ToolContract(
            name="patch_file",
            description="Replace one exact text block in a file.",
            risky=True,
            args_model=PatchFileArgs,
        ),
        "delegate": ToolContract(
            name="delegate",
            description="Ask a bounded read-only child agent to investigate.",
            risky=False,
            args_model=DelegateArgs,
        ),
        "index_tree": ToolContract(
            name="index_tree",
            description="Show a repository index tree for a path.",
            risky=False,
            args_model=IndexTreeArgs,
        ),
        "index_symbol": ToolContract(
            name="index_symbol",
            description="Look up symbols in the repository index.",
            risky=False,
            args_model=IndexSymbolArgs,
        ),
        "index_deps": ToolContract(
            name="index_deps",
            description="Show indexed dependencies for a file.",
            risky=False,
            args_model=IndexDepsArgs,
        ),
        "file_summary": ToolContract(
            name="file_summary",
            description="Show indexed file metadata and summary.",
            risky=False,
            args_model=FileSummaryArgs,
        ),
    }


def legal_tool_names() -> set[str]:
    return set(TOOL_ARG_MODELS)


def openai_tools_payload(names: list[str] | None = None) -> list[dict[str, Any]]:
    contracts = tool_contracts()
    selected = names or sorted(contracts)
    return [contracts[name].openai_tool() for name in selected if name in contracts]
