"""Lexical retrieval, BM25 Okapi.

Why BM25 and not embeddings. Three reasons, in order of how much they matter
to this project:

1. It is deterministic. The same query returns the same chunks on any machine,
   in any year, with no model to pin and no vector store to version. For a
   harness whose output is meant to be evidence, that is worth more than a few
   points of recall.
2. It has no dependencies and no inference cost, so CI runs it for free.
3. Retrieval quality is measured here, not assumed. The answer key in the
   question set says which chunk should come back, so if BM25 is the weak link
   the hit rate says so out loud. Swapping in a dense retriever later is a
   contained change behind the same interface, and the hit rate is how you
   would show it was worth it.

The weakness is real and is stated in the README: BM25 matches words, not
meaning, so a question phrased entirely differently from the source text will
miss. That shows up as a low hit@k, which is the point of measuring it.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .text import tokenize


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float
    rank: int


class BM25Index:
    """A BM25 Okapi index over a fixed list of documents."""

    def __init__(
        self,
        doc_ids: Sequence[str],
        texts: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts must be the same length")
        if not doc_ids:
            raise ValueError("cannot build an index over an empty corpus")

        self.doc_ids = list(doc_ids)
        self.k1 = k1
        self.b = b

        self.term_freqs: list[Counter[str]] = [Counter(tokenize(t)) for t in texts]
        self.doc_lengths: list[int] = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_doc_length = (
            sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        )

        doc_freq: Counter[str] = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        self.doc_freq = doc_freq

        n = len(self.doc_ids)
        # Standard BM25 idf with the +1 inside the log, which keeps the value
        # positive for terms that appear in most documents. Without it, a term
        # in more than half the corpus gets a negative weight and a chunk can
        # be pushed down for containing a word the query asked for.
        self.idf = {
            term: math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """Return the top k chunks for a query, highest score first."""
        query_terms = tokenize(query)
        if not query_terms:
            return []

        scores: list[float] = [0.0] * len(self.doc_ids)
        for term in query_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.term_freqs):
                freq = tf.get(term, 0)
                if not freq:
                    continue
                length_norm = 1.0 - self.b + self.b * (
                    self.doc_lengths[i] / self.avg_doc_length
                    if self.avg_doc_length
                    else 1.0
                )
                scores[i] += idf * (freq * (self.k1 + 1.0)) / (
                    freq + self.k1 * length_norm
                )

        # Ties broken by index order, so results are reproducible rather than
        # dependent on the sort being stable in a particular interpreter.
        ranked = sorted(
            ((s, i) for i, s in enumerate(scores) if s > 0.0),
            key=lambda pair: (-pair[0], pair[1]),
        )[:k]
        return [
            Hit(chunk_id=self.doc_ids[i], score=round(score, 6), rank=rank)
            for rank, (score, i) in enumerate(ranked, start=1)
        ]

    def __len__(self) -> int:
        return len(self.doc_ids)


class Retriever:
    """Thin wrapper tying an index to the corpus it was built from."""

    def __init__(self, corpus, k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus
        self.index = BM25Index(
            [c.chunk_id for c in corpus.chunks],
            [c.text for c in corpus.chunks],
            k1=k1,
            b=b,
        )

    def retrieve(self, question: str, k: int = 5):
        """Return (hit, chunk) pairs for a question."""
        hits = self.index.search(question, k=k)
        return [(hit, self.corpus.get(hit.chunk_id)) for hit in hits]
