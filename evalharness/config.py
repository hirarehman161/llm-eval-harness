"""Configuration loading.

TOML via the standard library. Missing keys fall back to the defaults below,
so a short config file is valid and an old one does not break when a new
setting is added.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "run": {"name": "default", "results_dir": "results", "seed": 20261026},
    "corpus": {
        "path": "corpus/text",
        "chunk_target_chars": 1200,
        "chunk_overlap_chars": 180,
        "heading_patterns": [
            r"^Article\s+\d+",
            r"^ANNEX\s+[IVXLC]+",
            r"^CHAPTER\s+[IVXLC]+",
            r"^SECTION\s+\d+",
            r"^\(\d{1,3}\)\s",
        ],
    },
    "retrieval": {"k": 5, "bm25_k1": 1.5, "bm25_b": 0.75},
    "model": {
        "provider": "stub",
        "name": "stub-extractive-v1",
        "temperature": 0.0,
        "max_tokens": 400,
    },
    "cache": {"dir": ".cache/responses", "mode": "auto"},
    "budget": {"max_usd": 1.0, "usd_per_1k_input": 0.0, "usd_per_1k_output": 0.0},
    "checks": {
        "grounding": {
            "citation_pattern": r"\[(chunk-[0-9a-f]{8})\]",
            "claim_support_threshold": 0.55,
        },
        "judge": {"enabled": False, "provider": "stub", "name": "stub-judge-v1"},
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


@dataclass
class Config:
    """A loaded configuration, plus the path it came from."""

    data: dict[str, Any] = field(default_factory=lambda: _deep_merge(DEFAULTS, {}))
    source_path: str | None = None

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls()
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"config file not found: {p}")
        with p.open("rb") as fh:
            loaded = tomllib.load(fh)
        return cls(data=_deep_merge(DEFAULTS, loaded), source_path=str(p))

    def get(self, *keys: str, default: Any = None) -> Any:
        """Read a nested value: cfg.get('retrieval', 'k')."""
        node: Any = self.data
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def set(self, value: Any, *keys: str) -> None:
        """Write a nested value, used to apply command-line overrides."""
        node = self.data
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value

    def to_dict(self) -> dict[str, Any]:
        return {"source_path": self.source_path, **self.data}


@dataclass
class BudgetGuard:
    """Hard spending limit.

    Every provider call reports its estimated cost here before the response is
    returned. Going over the limit raises rather than warns: a budget that can
    be exceeded is not a budget.
    """

    max_usd: float
    usd_per_1k_input: float = 0.0
    usd_per_1k_output: float = 0.0
    spent_usd: float = 0.0
    calls: int = 0

    @classmethod
    def from_config(cls, cfg: Config) -> "BudgetGuard":
        return cls(
            max_usd=float(cfg.get("budget", "max_usd", default=1.0)),
            usd_per_1k_input=float(cfg.get("budget", "usd_per_1k_input", default=0.0)),
            usd_per_1k_output=float(cfg.get("budget", "usd_per_1k_output", default=0.0)),
        )

    def estimate(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens / 1000.0 * self.usd_per_1k_input
            + output_tokens / 1000.0 * self.usd_per_1k_output
        )

    def charge(self, input_tokens: int, output_tokens: int) -> float:
        cost = self.estimate(input_tokens, output_tokens)
        if self.spent_usd + cost > self.max_usd:
            raise BudgetExceeded(
                f"budget limit reached: spent ${self.spent_usd:.4f}, "
                f"this call ${cost:.4f}, limit ${self.max_usd:.2f}. "
                f"Raise [budget].max_usd or reduce the question set."
            )
        self.spent_usd += cost
        self.calls += 1
        return cost

    def summary(self) -> dict[str, Any]:
        return asdict(self)


class BudgetExceeded(RuntimeError):
    """Raised when a run would spend more than the configured limit."""
