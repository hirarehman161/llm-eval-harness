"""The question set and its answer key.

The answer key is pinned to text, not to chunk ids.

That choice is the whole reason this file exists. The obvious design is to
write the gold chunk id into the question set, but chunk ids are content
hashes, so every one of them changes the first time the chunk size is tuned or
the corpus is re-fetched. An answer key full of stale hashes either fails
everywhere at once, or worse, matches a different passage and goes on scoring.

So a question says which passage it wants by quoting a distinctive phrase from
it, and the gold ids are resolved against the corpus at run time. Re-chunk the
corpus and the key still works. A phrase that stops matching, or starts
matching half the corpus, is reported as a broken key rather than scored.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


@dataclass
class Question:
    id: str
    question: str
    gold_chunk_ids: list[str] = field(default_factory=list)
    gold_contains: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    # Resolved at run time against the corpus.
    resolved_gold_ids: list[str] = field(default_factory=list)
    key_problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "tags": self.tags,
            "gold_chunk_ids": self.gold_chunk_ids,
            "gold_contains": self.gold_contains,
            "resolved_gold_ids": self.resolved_gold_ids,
            "key_problems": self.key_problems,
        }


@dataclass
class QuestionSet:
    name: str
    version: int
    description: str
    questions: list[Question]
    source_path: str
    corpus_hint: str | None = None

    @classmethod
    def load(cls, path: str | Path) -> "QuestionSet":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"question set not found: {p}")
        payload = json.loads(p.read_text(encoding="utf-8"))

        schema = int(payload.get("schema_version", 0))
        if schema != SCHEMA_VERSION:
            raise ValueError(
                f"{p} declares schema_version {schema}, this harness reads "
                f"{SCHEMA_VERSION}. See questions/schema.md."
            )

        questions = []
        seen: set[str] = set()
        for raw in payload.get("questions", []):
            qid = str(raw["id"])
            if qid in seen:
                raise ValueError(f"duplicate question id {qid!r} in {p}")
            seen.add(qid)
            questions.append(
                Question(
                    id=qid,
                    question=raw["question"],
                    gold_chunk_ids=list(raw.get("gold_chunk_ids", [])),
                    gold_contains=list(raw.get("gold_contains", [])),
                    tags=list(raw.get("tags", [])),
                    notes=raw.get("notes", ""),
                )
            )
        if not questions:
            raise ValueError(f"no questions in {p}")

        return cls(
            name=payload.get("name", p.stem),
            version=int(payload.get("version", 1)),
            description=payload.get("description", ""),
            questions=questions,
            source_path=str(p),
            corpus_hint=payload.get("corpus"),
        )

    def resolve_against(self, corpus, max_matches: int = 3) -> dict[str, Any]:
        """Turn quoted phrases into chunk ids, and report every key that broke.

        A phrase matching nothing means the corpus changed under the key. A
        phrase matching many chunks means it is not distinctive enough to pin
        anything. Both make the question unscoreable for retrieval, and both
        are surfaced rather than silently dropped.
        """
        problems: list[dict[str, Any]] = []

        for q in self.questions:
            resolved: list[str] = []
            q.key_problems = []

            for cid in q.gold_chunk_ids:
                if corpus.get(cid) is not None:
                    resolved.append(cid)
                else:
                    q.key_problems.append(f"gold chunk id not in corpus: {cid}")

            for phrase in q.gold_contains:
                needle = " ".join(phrase.lower().split())
                matches = [
                    c.chunk_id
                    for c in corpus.chunks
                    if needle in " ".join(c.text.lower().split())
                ]
                if not matches:
                    q.key_problems.append(f"phrase matched no chunk: {phrase!r}")
                elif len(matches) > max_matches:
                    q.key_problems.append(
                        f"phrase matched {len(matches)} chunks, not distinctive: {phrase!r}"
                    )
                    resolved.extend(matches[:max_matches])
                else:
                    resolved.extend(matches)

            q.resolved_gold_ids = sorted(set(resolved))
            if q.key_problems:
                problems.append({"question_id": q.id, "problems": q.key_problems})

        return {
            "questions": len(self.questions),
            "with_resolved_key": sum(1 for q in self.questions if q.resolved_gold_ids),
            "without_key": sum(1 for q in self.questions if not q.resolved_gold_ids),
            "broken_keys": problems,
        }

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "source_path": self.source_path,
            "question_count": len(self.questions),
        }

    def __len__(self) -> int:
        return len(self.questions)
