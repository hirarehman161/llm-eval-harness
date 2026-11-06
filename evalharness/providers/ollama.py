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
            # Cut off by max_tokens. Recorded rather than hidden: a truncated
            # answer can lose its last citation and score as less grounded
            # than the model actually was.
            "truncated": payload.get("done_reason") == "length",
        }
        return text, usage

    def model_identity(self) -> dict[str, Any]:
        """The exact model build, not just its tag.

        A tag such as `qwen2.5:3b` is mutable: the registry can point it at a
        new build tomorrow. The digest is what a result is actually about, so
        it goes into every results file. Quantisation is recorded too, since a
        4-bit and an 8-bit build of the same model are different systems.
        """
        identity: dict[str, Any] = {"tag": self.model}
        try:
            request = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(request, timeout=15) as response:
                tags = json.loads(response.read().decode("utf-8"))
            for entry in tags.get("models", []):
                if entry.get("name") == self.model or entry.get("model") == self.model:
                    details = entry.get("details", {})
                    identity.update(
                        digest=entry.get("digest"),
                        size_bytes=entry.get("size"),
                        family=details.get("family"),
                        parameter_size=details.get("parameter_size"),
                        quantization_level=details.get("quantization_level"),
                        format=details.get("format"),
                    )
                    break
            else:
                identity["note"] = "tag not found in the local Ollama registry"
        except (urllib.error.URLError, OSError, ValueError) as exc:
            # Offline replay from the cache never needs the daemon, so a
            # missing daemon here is expected in CI, not an error.
            identity["note"] = f"model identity not available: {exc.__class__.__name__}"
        return identity

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "identity": self.model_identity()}
