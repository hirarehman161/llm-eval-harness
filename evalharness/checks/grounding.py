"""Check 1: is the answer actually supported by the retrieved passage?

Scored three ways, deliberately, because each one is wrong on its own:

1. Citation validity (deterministic, nearly free). Did the answer cite a chunk,
   and is every chunk it cited one that was really retrieved? A model that
   invents a citation is the clearest possible hallucination signal, and the
   check costs nothing. It says nothing about whether the cited chunk supports
   the sentence.

2. Claim overlap (deterministic). Split the answer into sentences, and for each
   one measure how much of its content vocabulary appears in the retrieved
   context. Cheap, reproducible, and it names the unsupported sentence rather
   than scoring the answer as a whole. It is fooled by paraphrase, and it is
   fooled by a sentence that reuses the source's words while reversing its
   meaning. Both failure directions are stated in the README.

3. An LLM judge (see judge.py) for the semantic call that the first two cannot
   make, checked against a hand-labelled sample so the judge itself is
   measured rather than trusted.

Reporting all three, and where they disagree, is the point. A single grounding
number hides exactly the cases worth looking at.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from ..text import content_words, split_sentences

DEFAULT_CITATION_PATTERN = r"\[(chunk-[0-9a-f]{8})\]"
DEFAULT_SUPPORT_THRESHOLD = 0.55

# Answers that decline to answer are not hallucinations and must not be scored
# as unsupported. Refusing when the context does not contain the answer is the
# correct behaviour, and a harness that punishes it trains the wrong thing.
_ABSTENTION_RE = re.compile(
    r"\b(i cannot answer|i can't answer|cannot be answered|not (?:stated|mentioned|"
    r"specified|found|covered|addressed) in the (?:provided )?(?:context|documents?|"
    r"sources?|passages?)|no (?:relevant )?information (?:was )?(?:found|provided)|"
    r"insufficient (?:context|information))\b",
    re.IGNORECASE,
)


def is_abstention(answer: str) -> bool:
    """True when the answer declines to answer rather than asserting something."""
    return bool(_ABSTENTION_RE.search(answer or ""))


def check_citations(
    answer: str,
    retrieved_ids: Sequence[str],
    pattern: str = DEFAULT_CITATION_PATTERN,
) -> dict[str, Any]:
    """Did the answer cite, and is every citation one of the chunks it was given?"""
    cited = re.findall(pattern, answer or "")
    retrieved = set(retrieved_ids)
    unique_cited = sorted(set(cited))
    fabricated = sorted(c for c in unique_cited if c not in retrieved)

    return {
        "any_citation": bool(unique_cited),
        "cited_ids": unique_cited,
        "citation_count": len(cited),
        "fabricated_citations": fabricated,
        # The strict reading: cited something, and invented nothing.
        "all_citations_valid": bool(unique_cited) and not fabricated,
    }


def score_claim(claim: str, context_words: set[str], threshold: float) -> dict[str, Any]:
    """Fraction of a sentence's content words that appear in the context."""
    claim_tokens = content_words(claim)
    if not claim_tokens:
        return {
            "claim": claim,
            "scored": False,
            "reason": "no content words",
            "support": 0.0,
            "supported": None,
        }
    overlap = claim_tokens & context_words
    support = len(overlap) / len(claim_tokens)
    return {
        "claim": claim,
        "scored": True,
        "support": round(support, 4),
        "supported": support >= threshold,
        "unsupported_terms": sorted(claim_tokens - context_words)[:12],
    }


def strip_citations(answer: str, pattern: str = DEFAULT_CITATION_PATTERN) -> str:
    """Remove citation markers before the answer is scored as prose.

    Citation markers are metadata about the answer, not part of it. Leaving
    them in costs twice: the hex of a chunk id never appears in the context, so
    every cited sentence loses support it should have, and a sentence boundary
    falling after the full stop leaves the marker stranded as a sentence of its
    own that scores zero. On the first fixture run that second effect alone put
    a floor of 0.67 under answers that were quoting the source verbatim.
    """
    return re.sub(r"\s*" + pattern + r"\s*", " ", answer or "").strip()


def check_claim_overlap(
    answer: str,
    context_texts: Sequence[str],
    threshold: float = DEFAULT_SUPPORT_THRESHOLD,
    citation_pattern: str = DEFAULT_CITATION_PATTERN,
) -> dict[str, Any]:
    """Per-sentence support of the answer against the retrieved context."""
    context_vocab: set[str] = set()
    for text in context_texts:
        context_vocab |= content_words(text)

    prose = strip_citations(answer, citation_pattern)
    claims = [score_claim(s, context_vocab, threshold) for s in split_sentences(prose)]
    scored = [c for c in claims if c["scored"]]

    if not scored:
        return {
            "scored": False,
            "reason": "the answer contained no scoreable sentences",
            "claims": claims,
            "supported_fraction": 0.0,
        }

    supported = [c for c in scored if c["supported"]]
    return {
        "scored": True,
        "claim_count": len(scored),
        "supported_count": len(supported),
        "supported_fraction": round(len(supported) / len(scored), 4),
        "mean_support": round(sum(c["support"] for c in scored) / len(scored), 4),
        "threshold": threshold,
        "unsupported_claims": [c["claim"] for c in scored if not c["supported"]],
        "claims": claims,
    }


def evaluate(
    answer: str,
    retrieved_ids: Sequence[str],
    context_texts: Sequence[str],
    citation_pattern: str = DEFAULT_CITATION_PATTERN,
    threshold: float = DEFAULT_SUPPORT_THRESHOLD,
) -> dict[str, Any]:
    """Run the deterministic grounding checks on one answer."""
    abstained = is_abstention(answer)
    citations = check_citations(answer, retrieved_ids, citation_pattern)
    overlap = check_claim_overlap(answer, context_texts, threshold, citation_pattern)

    if abstained:
        # Recorded and set aside. It is neither grounded nor hallucinated, and
        # averaging it into either number would be a lie in one direction.
        verdict = "abstained"
    elif citations["fabricated_citations"]:
        verdict = "fabricated_citation"
    elif not overlap["scored"]:
        verdict = "unscoreable"
    elif overlap["supported_fraction"] == 1.0 and citations["all_citations_valid"]:
        verdict = "grounded"
    elif overlap["supported_fraction"] >= 0.5:
        verdict = "partially_grounded"
    else:
        verdict = "unsupported"

    return {
        "verdict": verdict,
        "abstained": abstained,
        "citations": citations,
        "claim_overlap": overlap,
    }


def aggregate(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Roll per-question grounding results into a summary."""
    if not records:
        return {"answers": 0}

    verdicts: dict[str, int] = {}
    for r in records:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1

    # Abstentions are excluded from the support average rather than counted as
    # zero, and the count is reported next to it so the exclusion is visible.
    answered = [r for r in records if not r["abstained"] and r["claim_overlap"]["scored"]]
    mean_support = (
        round(
            sum(r["claim_overlap"]["supported_fraction"] for r in answered) / len(answered),
            4,
        )
        if answered
        else None
    )

    return {
        "answers": len(records),
        "verdicts": dict(sorted(verdicts.items())),
        "abstentions": sum(1 for r in records if r["abstained"]),
        "answers_scored_for_support": len(answered),
        "mean_supported_fraction": mean_support,
        "fabricated_citation_count": sum(
            1 for r in records if r["citations"]["fabricated_citations"]
        ),
        "answers_without_any_citation": sum(
            1 for r in records if not r["citations"]["any_citation"]
        ),
    }
