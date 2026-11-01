"""Any OpenAI-compatible chat completions endpoint.

Works against OpenAI, Azure OpenAI, Groq, Together, OpenRouter and most hosted
gateways, because they all speak the same /chat/completions shape. urllib
rather than a client library, so the repo keeps its no-dependency property and
cannot break when a vendor SDK makes a major release.

The key is read from the environment, never from the config file, so a config
can be committed without thinking about it.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from .base import Provider, estimate_tokens

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class ProviderError(RuntimeError):
    """A call to a model endpoint failed."""


class OpenAICompatProvider(Provider):
    provider_name = "openai_compat"

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key_env: str = "EVALHARNESS_API_KEY",
        timeout: float = 60.0,
        max_retries: int = 3,
        **params: Any,
    ) -> None:
        super().__init__(model, **params)
        self.base_url = (
            base_url or os.environ.get("EVALHARNESS_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.max_retries = max_retries

    @property
    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise ProviderError(
                f"no API key in ${self.api_key_env}. Copy .env.example to .env and "
                f"set it, or run with --provider stub to work offline."
            )
        return key

    def _complete(self, prompt: str, **params: Any) -> tuple[str, dict[str, Any]]:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": params.get("temperature", 0.0),
            "max_tokens": params.get("max_tokens", 400),
        }
        # A seed does not make a hosted model deterministic, but where the
        # vendor honours it the run-to-run variance is at least comparable.
        if params.get("seed") is not None:
            body["seed"] = params["seed"]

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:400]
                # 4xx other than rate limiting will not fix itself on a retry.
                if exc.code not in (408, 429) and exc.code < 500:
                    raise ProviderError(f"HTTP {exc.code} from {self.base_url}: {detail}") from exc
                last_error = ProviderError(f"HTTP {exc.code}: {detail}")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = ProviderError(f"{type(exc).__name__}: {exc}")
            time.sleep(2.0 * (attempt + 1))
        else:
            raise ProviderError(
                f"{self.max_retries} attempts failed against {self.base_url}: {last_error}"
            )

        try:
            text = payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"unexpected response shape: {str(payload)[:300]}") from exc

        api_usage = payload.get("usage") or {}
        usage = {
            "input_tokens": api_usage.get("prompt_tokens", estimate_tokens(prompt)),
            "output_tokens": api_usage.get("completion_tokens", estimate_tokens(text)),
            "estimated": "usage" not in payload,
            "response_id": payload.get("id"),
        }
        return text, usage
