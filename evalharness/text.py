"""Tokenisation and sentence splitting.

Shared by retrieval and by the grounding checks so that "a word" means the
same thing in both. If the two used different tokenisers, a claim could be
scored as unsupported against a chunk the retriever matched it to, and the
disagreement would be invisible.
"""

from __future__ import annotations

import re

# A small, explicit stop list. Deliberately short: aggressive stop-word removal
# hurts legal text, where "shall", "not" and "without" carry the meaning.
STOPWORDS = frozenset("""
a an and are as at be been being by for from had has have in into is it its
of on or that the their there these this those to was were which with
""".split())

_WORD_RE = re.compile(r"[a-z0-9]+")

# Sentence splitting on terminal punctuation, with a guard for the
# abbreviations that actually occur in regulatory text. It is not a parser and
# it will get some cases wrong; see the limitations section of the README.
_ABBREVIATIONS = (
    "no.", "art.", "arts.", "para.", "paras.", "cf.", "e.g.", "i.e.", "etc.",
    "ref.", "fig.", "vs.", "approx.", "eu.", "ec.",
)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])[\s\n]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stop words and single characters removed."""
    return [
        t for t in _WORD_RE.findall(text.lower())
        if len(t) > 1 and t not in STOPWORDS
    ]


def content_words(text: str) -> set[str]:
    """The distinct meaningful tokens in a piece of text."""
    return set(tokenize(text))


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, rejoining splits caused by known abbreviations."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []

    parts = _SENTENCE_END_RE.split(text)
    merged: list[str] = []
    for part in parts:
        if merged and merged[-1].lower().endswith(_ABBREVIATIONS):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return [s.strip() for s in merged if s.strip()]


def jaccard(a: set[str], b: set[str]) -> float:
    """Overlap of two token sets, 0.0 when both are empty."""
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0
