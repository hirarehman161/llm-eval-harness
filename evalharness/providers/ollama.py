"""A local model through the Ollama daemon.

This is the second engine in the cross-engine comparison, and it is free, which
matters when the alternative is paying per run to re-check a result. Running a
local open model next to a hosted one is also the honest version of a question
that comes up constantly in regulated settings: can this run on our own
hardware, and what do we lose if it does.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from .base import Provider, estimate_tokens

DEFAULT_BASE_URL = "http://localhost:11434"


class OllamaError(RuntimeError):
    """A call to the local Ollama daemon failed."""


class OllamaProvider(Provider):
    provider_name = "ollama"

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str | None = None,
        timeout: float = 180.0,
        **params: Any,
    ) -> None:
        super().__init__(model, **params)
        self.base_url = (
            base_url or os.environ.get("OLLAMA_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")

        self.timeout = timeout

    def _complete(self, prompt: str, **params: Any) -> tuple[str, dict[str, Any]]:
        body = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": params.get("temperature", 0.0),
                "num_predict": params.get("max_tokens", 400),
            },
        }
        if params.get("seed") is not None:
            body["options"]["seed"] = params["seed"]

        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"cannot reach Ollama at {self.base_url}: {exc}. "
                f"Start it with `ollama serve` and pull the model with "
                f"`ollama pull {self.model}`."
            ) from exc

        text = payload.get("response", "")
        usage = {
            "input_tokens": payload.get("prompt_eval_count", estimate_tokens(prompt)),
            "output_tokens": payload.get("eval_count", estimate_tokens(text)),
            "estimated": "eval_count" not in payload,
            "total_duration_ns": payload.get("total_duration"),
        }
        return text, usage
