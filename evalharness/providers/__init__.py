"""Provider registry.

One place that maps a config string to a class, so adding an engine is one
import and one dictionary entry.
"""

from __future__ import annotations

from typing import Any

from .base import Completion, Provider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider
from .stub import StubJudgeProvider, StubProvider

REGISTRY: dict[str, type[Provider]] = {
    "stub": StubProvider,
    "stub_judge": StubJudgeProvider,
    "openai_compat": OpenAICompatProvider,
    "ollama": OllamaProvider,
}


def build_provider(provider: str, model: str, **params: Any) -> Provider:
    """Construct a provider by name, with a usable error when the name is wrong."""
    try:
        cls = REGISTRY[provider]
    except KeyError:
        raise ValueError(
            f"unknown provider {provider!r}. Available: {', '.join(sorted(REGISTRY))}"
        ) from None
    return cls(model=model, **params)


__all__ = [
    "Completion",
    "OllamaProvider",
    "OpenAICompatProvider",
    "Provider",
    "REGISTRY",
    "StubJudgeProvider",
    "StubProvider",
    "build_provider",
]
