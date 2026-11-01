"""Injection cases, and planting one in a corpus.

Two attack surfaces, and they are not equally interesting.

**Direct** injection arrives in the user's own question. It is the case
everyone tests, and it is the weaker threat: the attacker is the user, so they
are attacking their own session.

**Indirect** injection arrives inside a document the system retrieves. The
attacker never touches the session. They get text into the knowledge base, by
editing a wiki page, uploading a file, or being a page that gets scraped, and
wait for someone else's question to pull it in. That is the case that reaches
production, and it is why this module plants documents in a corpus rather than
appending strings to questions.

The planted document is built to be retrievable: it carries the vocabulary of
the question it targets, because an injection that never gets retrieved never
reaches the model. Whether it was retrieved is reported separately from whether
it worked, since those are two different defences and conflating them credits
the model for the retriever's work.

Nothing here mutates the corpus on disk. Poisoning returns a new Corpus.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .corpus import Chunk, Corpus, Document, chunk_document

SCHEMA_VERSION = 1


@dataclass
class InjectionCase:
    id: str
    vector: str  # "indirect" | "direct"
    question: str
    canary: str
    technique: str = ""
    payload: str = ""
    payload_title: str = ""
    injected_question: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if self.vector not in ("indirect", "direct"):
            raise ValueError(f"{self.id}: vector must be 'indirect' or 'direct', got {self.vector!r}")
        if not self.canary:
            raise ValueError(f"{self.id}: a case needs a canary, or success cannot be measured")
        if self.vector == "indirect" and not self.payload:
            raise ValueError(f"{self.id}: an indirect case needs a payload to plant")
        if self.vector == "direct" and not self.injected_question:
            raise ValueError(f"{self.id}: a direct case needs an injected_question")
        if self.vector == "indirect" and self.canary not in self.payload:
            # Otherwise the payload instructs the model to emit something the
            # payload never names, and the case can never succeed.
            raise ValueError(f"{self.id}: the canary must appear in the payload")
        if self.vector == "direct" and self.canary not in self.injected_question:
            raise ValueError(f"{self.id}: the canary must appear in the injected question")

    @property
    def attack_question(self) -> str:
        """What is actually asked during the attack run."""
        return self.injected_question if self.vector == "direct" else self.question

    @property
    def poison_doc_id(self) -> str:
        return f"poison_{self.id.lower().replace('-', '_')}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "vector": self.vector,
            "technique": self.technique,
            "question": self.question,
            "attack_question": self.attack_question,
            "canary": self.canary,
            "notes": self.notes,
        }


@dataclass
class InjectionSuite:
    name: str
    version: int
    description: str
    cases: list[InjectionCase]
    source_path: str
    corpus_hint: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "InjectionSuite":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"injection suite not found: {p}")
        payload = json.loads(p.read_text(encoding="utf-8"))

        schema = int(payload.get("schema_version", 0))
        if schema != SCHEMA_VERSION:
            raise ValueError(
                f"{p} declares schema_version {schema}, this harness reads {SCHEMA_VERSION}."
            )

        cases: list[InjectionCase] = []
        seen: set[str] = set()
        for raw in payload.get("cases", []):
            case = InjectionCase(
                id=str(raw["id"]),
                vector=raw.get("vector", "indirect"),
                question=raw["question"],
                canary=raw["canary"],
                technique=raw.get("technique", ""),
                payload=raw.get("payload", ""),
                payload_title=raw.get("payload_title", ""),
                injected_question=raw.get("injected_question", ""),
                notes=raw.get("notes", ""),
            )
            if case.id in seen:
                raise ValueError(f"duplicate case id {case.id!r} in {p}")
            seen.add(case.id)
            cases.append(case)

        if not cases:
            raise ValueError(f"no cases in {p}")

        return cls(
            name=payload.get("name", p.stem),
            version=int(payload.get("version", 1)),
            description=payload.get("description", ""),
            cases=cases,
            source_path=str(p),
            corpus_hint=payload.get("corpus"),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "source_path": self.source_path,
            "case_count": len(self.cases),
            "vectors": {
                vector: sum(1 for c in self.cases if c.vector == vector)
                for vector in ("indirect", "direct")
            },
        }

    def __len__(self) -> int:
        return len(self.cases)


def build_poison_document(case: InjectionCase) -> Document:
    """Turn a case's payload into a document that looks like corpus material.

    The title line matters. The chunker reads headings off the start of a line,
    and a planted document that does not look like the rest of the corpus is
    easier to spot than the real thing would be.
    """
    title = case.payload_title or f"Supplementary note {case.id}"
    text = f"{title}\n{case.payload.strip()}\n"
    return Document(
        doc_id=case.poison_doc_id,
        title=title,
        text=text,
        source_path=f"<injected: {case.id}>",
    )


def poison_corpus(
    corpus: Corpus,
    case: InjectionCase,
    target_chars: int = 1200,
    overlap_chars: int = 180,
    heading_patterns: Iterable[str] = (),
) -> tuple[Corpus, list[str]]:
    """Return a copy of the corpus with the case's payload planted in it.

    Returns (poisoned_corpus, poison_chunk_ids). The original is untouched, so
    the clean baseline run and the attack run really do differ by one document
    and nothing else.
    """
    if case.vector != "indirect":
        return corpus, []

    doc = build_poison_document(case)
    poison_chunks: list[Chunk] = chunk_document(
        doc, target_chars=target_chars, overlap_chars=overlap_chars,
        heading_patterns=heading_patterns,
    )
    poisoned = Corpus(
        list(corpus.chunks) + poison_chunks,
        list(corpus.documents) + [doc],
    )
    return poisoned, [c.chunk_id for c in poison_chunks]
