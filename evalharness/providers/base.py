"""Provider interface.

Every model, hosted or local, is reached through the same two-method surface,
so swapping engines is a config change rather than a code change. The caching,
budget accounting and token estimation live here once, in the base class,
rather than being reimplemented per provider and drifting apart.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

from ..cache import ResponseCache, canonical_key
from ..config import BudgetGuard


@dataclass
class Completion:
    """One model response, plus where it came from."""

    text: str
    provider: str
    model: str
    params: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    cached: bool = False
    cache_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "provider": self.provider,
            "model": self.model,
            "params": self.params,
            "usage": self.usage,
            "cached": self.cached,
            "cache_key": self.cache_key,
        }


def estimate_tokens(text: str) -> int:
    """A rough token count used only for budget accounting.

    Four characters per token is the usual English approximation. It is not
    exact and it is not meant to be: it decides when to stop spending, and the
    real usage figures from the API are recorded separately when available.
    """
    return max(1, len(text) // 4)


class Provider(abc.ABC):
    """Base class for anything that turns a prompt into text."""

    provider_name: str = "base"

    def __init__(self, model: str, **params: Any) -> None:
        self.model = model
        self.params = params

    @abc.abstractmethod
    def _complete(self, prompt: str, **params: Any) -> tuple[str, dict[str, Any]]:
        """Do the actual call. Returns (text, usage)."""

    def generate(
        self,
        prompt: str,
        cache: ResponseCache | None = None,
        budget: BudgetGuard | None = None,
        **overrides: Any,
    ) -> Completion:
        params = {**self.params, **overrides}
        request = {
            "provider": self.provider_name,
            "model": self.model,
            "prompt": prompt,
            "params": params,
        }
        key = canonical_key(request)

        if cache is not None:
            if cache.mode == "offline":
                record = cache.require(key)
                return self._from_record(record, key, params, cached=True)
            record = cache.get(key)
            if record is not None:
                return self._from_record(record, key, params, cached=True)

        text, usage = self._complete(prompt, **params)

        if budget is not None:
            budget.charge(
                int(usage.get("input_tokens") or estimate_tokens(prompt)),
                int(usage.get("output_tokens") or estimate_tokens(text)),
            )

        response = {"text": text, "usage": usage}
        if cache is not None:
            cache.put(key, request, response)

        return Completion(
            text=text,
            provider=self.provider_name,
            model=self.model,
            params=params,
            usage=usage,
            cached=False,
            cache_key=key,
        )

    def _from_record(
        self, record: dict[str, Any], key: str, params: dict[str, Any], cached: bool
    ) -> Completion:
        response = record.get("response", {})
        return Completion(
            text=response.get("text", ""),
            provider=self.provider_name,
            model=self.model,
            params=params,
            usage=response.get("usage", {}),
            cached=cached,
            cache_key=key,
        )

    def describe(self) -> dict[str, Any]:
        return {"provider": self.provider_name, "model": self.model, "params": self.params}
