"""Fetch the real corpus from the publisher of record.

    python scripts/fetch_corpus.py              # fetch and verify
    python scripts/fetch_corpus.py --check      # verify what is on disk, fetch nothing
    python scripts/fetch_corpus.py --pin        # fetch and write the checksums back

The corpus text is not committed. Two reasons: the repository stays small, and
the provenance of every document stays a URL plus a checksum rather than
"someone pasted this in once". What is committed is corpus/manifest.json, which
records what was fetched, when, and what it hashed to.

Checksums are verified when sources.json has them. Until then the script prints
what it got and tells you to pin it. That gap is deliberate: pinning a checksum
you have not looked at only automates trusting a stranger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "corpus" / "sources.json"
RAW_DIR = ROOT / "corpus" / "raw"
TEXT_DIR = ROOT / "corpus" / "text"
MANIFEST = ROOT / "corpus" / "manifest.json"

USER_AGENT = (
    "p3-llm-eval-harness/0.1 (corpus fetcher; contact via the repository)"
)
SKIP_TAGS = {"script", "style", "head", "noscript"}
BLOCK_TAGS = {
    "p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6",
    "table", "section", "article",
}


class TextExtractor(HTMLParser):
    """Strip tags, keep block structure.

    Deliberately simple. The chunker downstream reads headings off the start of
    a line, so what it needs from this is line breaks in the right places, not
    a faithful rendering.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in SKIP_TAGS:
            self._skip_depth += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in ("sup", "span") and self._is_exponent(tag, attrs):
            # Stripping tags turns 10<sup>25</sup> into "1025". In Article 51(2)
            # that is the systemic-risk threshold for general-purpose models,
            # so a flattened exponent is a wrong number in the corpus that
            # every model would read and repeat faithfully. Footnote markers
            # are superscripts too, but they sit inside brackets, so only a
            # superscript directly after a digit is written as a power.
            self.parts.append("^")

    def _is_exponent(self, tag: str, attrs: Any) -> bool:
        classes = dict(attrs).get("class", "") or ""
        is_super = tag == "sup" or "oj-super" in classes.split()
        if not is_super or "oj-note-tag" in classes:
            return False
        tail = "".join(self.parts[-1:])
        return bool(tail) and tail[-1].isdigit()

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data.strip():
            self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t ]+", " ", raw)
        raw = re.sub(r" *\n *", "\n", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def fetch(url: str, timeout: float = 90.0) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,*/*",
            # The Publications Office repository (CELLAR) picks the language
            # version by content negotiation. Without this it may serve any of
            # the 24 official languages. EUR-Lex ignores it.
            "Accept-Language": "eng, en;q=0.9",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        status = response.status
        body = response.read()
    if status == 202 or not body:
        # EUR-Lex answers 202 with an empty body while it renders, and some
        # corporate networks return the same shape for a blocked host. Either
        # way there is no document here, and writing an empty file would
        # produce an empty corpus and a run full of abstentions that looked
        # like a model problem.
        raise RuntimeError(
            f"HTTP {status} with {len(body)} bytes from {url}. The document was not "
            f"served. EUR-Lex renders asynchronously and some networks block it; "
            f"retry, or fetch the document in a browser and save it to "
            f"{RAW_DIR} by hand, then re-run with --check."
        )
    return body


def to_text(body: bytes, fmt: str) -> str:
    decoded = body.decode("utf-8", errors="replace")
    if fmt != "html":
        return decoded
    parser = TextExtractor()
    parser.feed(decoded)
    return parser.text()


def sha256_of(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def process(doc: dict[str, Any], pin: bool, check_only: bool) -> dict[str, Any]:
    doc_id = doc["id"]
    raw_path = RAW_DIR / f"{doc_id}.html"
    text_path = TEXT_DIR / f"{doc_id}.txt"

    if check_only:
        if not raw_path.is_file():
            return {"id": doc_id, "status": "missing", "note": "nothing on disk to check"}
        body = raw_path.read_bytes()
    else:
        urls = [doc["url"], *doc.get("fallback_urls", [])]
        expected_pin = doc.get("sha256")
        body, errors = None, []
        for url in urls:
            try:
                candidate = fetch(url)
            except (urllib.error.URLError, RuntimeError, TimeoutError) as exc:
                errors.append(f"{url}: {exc}")
                continue
            # The same Act is served as different bytes by different front ends
            # (EUR-Lex HTML, the CELLAR XHTML manifestation). When a checksum is
            # pinned, only the copy that matches it is the pinned document, so
            # a different-but-valid copy moves on to the next URL instead of
            # failing the whole fetch on the first one that happens to answer.
            if expected_pin and sha256_of(candidate) != expected_pin:
                errors.append(f"{url}: served a document that does not match the pinned sha256")
                continue
            body = candidate
            doc = {**doc, "fetched_from": url}
            break
        if body is None:
            if expected_pin and any("does not match the pinned" in e for e in errors):
                return {"id": doc_id, "status": "checksum_mismatch", "errors": errors,
                        "expected_sha256": expected_pin,
                        "note": "no source served the pinned document. Do not update the pin "
                                "without reading what changed."}
            return {"id": doc_id, "status": "failed", "errors": errors}
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(body)

    digest = sha256_of(body)
    expected = doc.get("sha256")

    if expected and digest != expected:
        return {
            "id": doc_id,
            "status": "checksum_mismatch",
            "expected_sha256": expected,
            "actual_sha256": digest,
            "note": "the source changed, or this is not the document that was pinned. "
                    "Do not update the pin without reading what changed.",
        }

    text = to_text(body, doc.get("format", "html"))
    if len(text) < 5000:
        return {
            "id": doc_id,
            "status": "suspiciously_short",
            "chars": len(text),
            "note": "fewer than 5000 characters of text. Probably a holding page "
                    "rather than the document. Not written to the corpus.",
        }

    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    text_path.write_text(text, encoding="utf-8")

    return {
        "id": doc_id,
        "status": "ok",
        "title": doc.get("title", doc_id),
        "fetched_from": doc.get("fetched_from", doc["url"]),
        "raw_sha256": digest,
        "text_sha256": sha256_of(text),
        "raw_bytes": len(body),
        "text_chars": len(text),
        "pinned": bool(expected),
        "text_path": str(text_path.relative_to(ROOT)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify local files, fetch nothing")
    parser.add_argument("--pin", action="store_true", help="write the fetched checksums into sources.json")
    args = parser.parse_args(argv)

    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    results = [process(doc, args.pin, args.check) for doc in sources["documents"]]

    failures = [r for r in results if r["status"] not in ("ok",)]
    optional_ids = {d["id"] for d in sources["documents"] if d.get("optional")}
    hard_failures = [r for r in failures if r["id"] not in optional_ids]

    MANIFEST.write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "documents": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for r in results:
        if r["status"] == "ok":
            pin_note = "pinned" if r["pinned"] else "NOT PINNED, add this to sources.json"
            print(f"  ok   {r['id']}: {r['text_chars']:,} chars, sha256 {r['raw_sha256']} ({pin_note})")
        else:
            print(f"  {r['status'].upper()}  {r['id']}: {r.get('note') or r.get('errors')}")

    if args.pin:
        for doc in sources["documents"]:
            match = next((r for r in results if r["id"] == doc["id"] and r["status"] == "ok"), None)
            if match:
                doc["sha256"] = match["raw_sha256"]
        SOURCES.write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
        print("\n  checksums written to corpus/sources.json. Confirm the documents "
              "are the ones you wanted before committing.")

    print(f"\n  manifest: {MANIFEST.relative_to(ROOT)}")
    if hard_failures:
        print("\n  one or more required documents were not fetched.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
