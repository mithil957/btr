"""Model provider backends for `btr`."""
from __future__ import annotations

from .agy import AgyProvider
from .anthropic import AnthropicHttpProvider
from .base import (
    Provider,
    ProviderError,
    ProviderRequestError,
    ProviderTransientError,
    ToolCall,
    TurnResult,
    Usage,
    classify_provider_error,
)
from .copilot import CopilotProvider
from .gemini import GeminiHttpProvider
from .openai_compat import OpenAICompatibleHttpProvider
from .replay import ReplayCallRecord, ReplayProvider

__all__ = [
    "AgyProvider",
    "AnthropicHttpProvider",
    "CopilotProvider",
    "GeminiHttpProvider",
    "OpenAICompatibleHttpProvider",
    "Provider",
    "ProviderError",
    "ProviderRequestError",
    "ProviderTransientError",
    "ReplayCallRecord",
    "ReplayProvider",
    "ToolCall",
    "TurnResult",
    "Usage",
    "classify_provider_error",
]
