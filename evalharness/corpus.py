"""Corpus loading and chunking.

Chunking is the first place a retrieval system goes wrong, and it is usually
invisible afterwards. A chunk that splits an article in half will retrieve the
first half and look perfectly grounded while missing the condition in the
second half. So the splitter is structure-aware: it cuts on headings first and
only falls back to a sliding window inside a section that is too long.

Chunk ids are content hashes. Change the text or the chunking settings and the
ids change, which means an answer key pinned to old ids fails loudly instead of
silently matching the wrong passage.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    ordinal: int
    heading: str
    text: str
    start_char: int
    end_char: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    source_path: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def load_documents(path: str | Path, pattern: str = "*.txt") -> list[Document]:
    """Read every plain-text document in a directory, sorted by filename.

    Sorted so that chunk ordinals are stable between machines.
    """
    directory = Path(path)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"corpus directory not found: {directory}. "
            f"Run `python scripts/fetch_corpus.py` to populate it."
        )
    docs: list[Document] = []
    for file_path in sorted(directory.glob(pattern)):
        text = file_path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            continue
        first_line = next(
            (ln.strip() for ln in text.splitlines() if ln.strip()), file_path.stem
        )
        docs.append(
            Document(
                doc_id=file_path.stem,
                title=first_line[:200],
                text=text,
                source_path=str(file_path),
            )
        )
    if not docs:
        raise ValueError(f"no documents matching {pattern!r} in {directory}")
    return docs


def _compile_headings(patterns: Iterable[str]) -> list[re.Pattern[str]]:
    return [re.compile(p) for p in patterns]


def _split_on_headings(
    text: str, headings: list[re.Pattern[str]]
) -> list[tuple[str, int, int]]:
    """Cut the text wherever a line starts a new structural unit.

    Returns (section_text, start_char, end_char). A document with no
    recognisable headings comes back as a single section, which the window
    splitter then handles.
    """
    lines = text.splitlines(keepends=True)
    boundaries: list[int] = []
    offset = 0
    for line in lines:
        stripped = line.lstrip()
        if stripped and any(h.match(stripped) for h in headings):
            boundaries.append(offset)
        offset += len(line)

    if not boundaries or boundaries[0] != 0:
        boundaries.insert(0, 0)

    sections: list[tuple[str, int, int]] = []
    for i, start in enumerate(boundaries):
        end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
        body = text[start:end]
        if body.strip():
            sections.append((body, start, end))
    return sections


def _window(
    body: str, start_offset: int, target: int, overlap: int
) -> list[tuple[str, int, int]]:
    """Slide a window over a section that is longer than the target size.

    Cuts are nudged to the nearest paragraph or sentence break so a chunk does
    not end mid-clause.
    """
    if len(body) <= target:
        return [(body, start_offset, start_offset + len(body))]

    step = max(1, target - overlap)
    pieces: list[tuple[str, int, int]] = []
    pos = 0
    while pos < len(body):
        end = min(pos + target, len(body))
        if end < len(body):
            window = body[pos:end]
            # Prefer a paragraph break, then a sentence end, in the last part
            # of the window, so a chunk does not stop mid-clause.
            cut = window.rfind("\n\n")
            if cut < target // 3:
                last = None
                for match in re.finditer(r"[.!?]\s", window):
                    last = match
                cut = last.end() if last and last.end() > target // 3 else -1
            if cut > 0:
                end = pos + cut
        piece = body[pos:end]
        if piece.strip():
            pieces.append((piece, start_offset + pos, start_offset + end))
        if end >= len(body):
            break
        pos = max(pos + step, end - overlap)
    return pieces


def _heading_of(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:120]
    return ""


def make_chunk_id(doc_id: str, ordinal: int, text: str) -> str:
    """A short content hash. Deterministic across machines and runs."""
    digest = hashlib.sha256(f"{doc_id}|{ordinal}|{text}".encode("utf-8")).hexdigest()
    return f"chunk-{digest[:8]}"


def chunk_document(
    doc: Document,
    target_chars: int = 1200,
    overlap_chars: int = 180,
    heading_patterns: Iterable[str] = (),
) -> list[Chunk]:
    headings = _compile_headings(heading_patterns)
    sections = (
        _split_on_headings(doc.text, headings)
        if headings
        else [(doc.text, 0, len(doc.text))]
    )

    chunks: list[Chunk] = []
    ordinal = 0
    for body, sec_start, _sec_end in sections:
        for piece, start, end in _window(body, sec_start, target_chars, overlap_chars):
            cleaned = piece.strip()
            if not cleaned:
                continue
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(doc.doc_id, ordinal, cleaned),
                    doc_id=doc.doc_id,
                    ordinal=ordinal,
                    heading=_heading_of(cleaned),
                    text=cleaned,
                    start_char=start,
                    end_char=end,
                )
            )
            ordinal += 1
    return chunks


class Corpus:
    """An indexed set of chunks, with the provenance of the documents it came from."""

    def __init__(
        self, chunks: list[Chunk], documents: list[Document] | None = None
    ) -> None:
        self.chunks = chunks
        self.documents = documents or []
        self.by_id = {c.chunk_id: c for c in chunks}
        if len(self.by_id) != len(chunks):
            # Identical text at the same ordinal in the same document would
            # collide. Worth failing on rather than silently losing a chunk.
            raise ValueError("duplicate chunk ids: the corpus contains identical chunks")

    @classmethod
    def build(
        cls,
        path: str | Path,
        target_chars: int = 1200,
        overlap_chars: int = 180,
        heading_patterns: Iterable[str] = (),
    ) -> "Corpus":
        docs = load_documents(path)
        chunks: list[Chunk] = []
        for doc in docs:
            chunks.extend(chunk_document(doc, target_chars, overlap_chars, heading_patterns))
        return cls(chunks, docs)

    def get(self, chunk_id: str) -> Chunk | None:
        return self.by_id.get(chunk_id)

    def texts(self) -> list[str]:
        return [c.text for c in self.chunks]

    def provenance(self) -> list[dict[str, Any]]:
        """What was indexed, and the checksum of each document, for the results file."""
        return [
            {
                "doc_id": d.doc_id,
                "title": d.title,
                "source_path": d.source_path,
                "chars": len(d.text),
                "sha256": d.sha256,
            }
            for d in self.documents
        ]

    def save(self, path: str | Path) -> None:
        payload = {
            "documents": self.provenance(),
            "chunks": [c.to_dict() for c in self.chunks],
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def __len__(self) -> int:
        return len(self.chunks)
