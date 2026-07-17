from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..contracts.model import ModelRequest, ModelResponse


@runtime_checkable
class ModelClient(Protocol):
    supports_prompt_cache: bool
    supports_native_tools: bool
    last_completion_metadata: dict[str, Any]

    def complete(self, prompt: str, max_new_tokens: int, **kwargs: Any) -> str: ...

    def respond(self, request: ModelRequest) -> ModelResponse: ...
