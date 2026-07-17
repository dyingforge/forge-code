"""Model provider adapters."""

from .clients import AnthropicCompatibleModelClient, FakeModelClient, OllamaModelClient, OpenAICompatibleModelClient
from .protocol import ModelClient

__all__ = [
    "AnthropicCompatibleModelClient",
    "FakeModelClient",
    "ModelClient",
    "OllamaModelClient",
    "OpenAICompatibleModelClient",
]
