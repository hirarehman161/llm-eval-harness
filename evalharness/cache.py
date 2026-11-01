"""Response cache.

Every model response is stored on disk under a hash of exactly what produced
it: provider, model, prompt and parameters. Three things follow from that.

1. Re-running an evaluation costs nothing, so the analysis can be redone
   without paying for inference again.
2. CI can run the whole suite offline. It cannot flake on an API outage and it
   cannot quietly spend money on a pull request.
3. A stranger can clone the repo and reproduce the published numbers exactly,
   because the responses the numbers came from are in the repo.

Point 3 is the one that matters. Results nobody can reproduce are an opinion.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class CacheMiss(RuntimeError):
    """Raised in offline mode when a response is not already cached."""


def canonical_key(payload: dict[str, Any]) -> str:
    """A stable hash of a request.

    Sorted keys and a fixed separator, so the same request always produces the
    same key regardless of dictionary ordering.
    """
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    """A content-addressed store of model responses, one JSON file per response."""

    VALID_MODES = ("auto", "offline", "refresh")

    def __init__(self, directory: str | Path, mode: str = "auto") -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"cache mode must be one of {self.VALID_MODES}, got {mode!r}")
        self.directory = Path(directory)
        self.mode = mode
        self.hits = 0
        self.misses = 0
        self.writes = 0

    def _path(self, key: str) -> Path:
        # Two-character prefix directory, so a few thousand cached responses do
        # not land in one flat folder that git and file managers struggle with.
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        if self.mode == "refresh":
            return None
        path = self._path(key)
        if not path.is_file():
            self.misses += 1
            return None
        try:
            with path.open("r", encoding="utf-8") as fh:
                record = json.load(fh)
        except (OSError, json.JSONDecodeError):
            # A corrupt cache entry is treated as absent rather than fatal.
            self.misses += 1
            return None
        self.hits += 1
        return record

    def put(self, key: str, request: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
        record = {
            "key": key,
            "request": request,
            "response": response,
            "cached_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary file and move it into place, so an interrupted
        # run never leaves a half-written entry that later reads as corrupt.
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(record, fh, ensure_ascii=False, indent=2, sort_keys=True)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        self.writes += 1
        return record

    def require(self, key: str) -> dict[str, Any]:
        """Fetch a cached response or fail, for offline mode."""
        record = self.get(key)
        if record is None:
            raise CacheMiss(
                f"no cached response for key {key[:12]}... and the cache is in "
                f"offline mode. Run with --cache-mode auto on a machine with "
                f"model access, then commit {self.directory}."
            )
        return record

    def stats(self) -> dict[str, int | str]:
        return {
            "mode": self.mode,
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "directory": str(self.directory),
        }
