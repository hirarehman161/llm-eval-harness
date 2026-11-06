"""Check 4: does the same question get the same answer twice?

This is the check almost nobody runs, and it is the one that separates testing
an LLM feature from testing software. A deterministic system is tested once. A
model is not deterministic even at temperature zero, because batching, routing
between replicas and a silent version change on the vendor's side all move the
output. So a single green run proves nothing about tomorrow.

What is measured, per question, over N identical runs:

- how many distinct answers came back
- how similar they are to each other, pairwise
- how much the grounding score moved, with a confidence interval

The last one is the number that matters in practice. A system whose grounding
score swings between 0.6 and 1.0 run to run has a mean of 0.8 that describes
none of its behaviour, and a release gate set on that mean will pass and fail
at random.

The confidence interval uses Student's t, not the normal approximation. With
three or five runs per question the normal z of 1.96 understates the width
badly (at n = 3 the right multiplier is 4.30, more than twice as wide). An
earlier version used z here, which made a three-run interval look far more
certain than three runs can be. It is still reported with its N attached.
"""

from __future__ import annotations

import hashlib
import statistics
from typing import Any, Sequence

from ..text import content_words, jaccard


def _normalise(answer: str) -> str:
    return " ".join((answer or "").lower().split())


def _fingerprint(answer: str) -> str:
    return hashlib.sha256(_normalise(answer).encode("utf-8")).hexdigest()[:12]


def mean_pairwise_similarity(answers: Sequence[str]) -> float | None:
    """Average token-set similarity across every pair of answers."""
    if len(answers) < 2:
        return None
    vocabs = [content_words(a) for a in answers]
    pairs = [
        jaccard(vocabs[i], vocabs[j])
        for i in range(len(vocabs))
        for j in range(i + 1, len(vocabs))
    ]
    return round(sum(pairs) / len(pairs), 4) if pairs else None


# Two-sided 95% critical values of Student's t, by degrees of freedom.
# Standard library only, so the table is written out rather than computed.
_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056,
    27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042, 40: 2.021, 60: 2.000,
    120: 1.980,
}


def t_critical(df: int) -> float:
    """95% two-sided t multiplier, conservative between table rows."""
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    if df in _T95:
        return _T95[df]
    if df > 120:
        return 1.960
    # Use the next smaller tabulated df, which gives the wider (safer) value.
    return _T95[max(k for k in _T95 if k < df)]


def confidence_interval(values: Sequence[float]) -> dict[str, Any]:
    """Mean and a 95 per cent t-interval.

    Returns the interval as None when there are fewer than two values, rather
    than inventing a zero-width one. The interval is clipped to [0, 1] because
    the scores it describes cannot leave that range.
    """
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "stdev": None, "ci95": None}
    mean = statistics.fmean(values)
    if n == 1:
        return {"n": 1, "mean": round(mean, 4), "stdev": None, "ci95": None}
    stdev = statistics.stdev(values)
    t = t_critical(n - 1)
    margin = t * stdev / (n**0.5)
    return {
        "n": n,
        "mean": round(mean, 4),
        "stdev": round(stdev, 4),
        "ci95": [round(max(0.0, mean - margin), 4), round(min(1.0, mean + margin), 4)],
        "method": f"Student's t, df={n - 1}, multiplier {t}; clipped to [0, 1]",
    }


def evaluate(answers: Sequence[str], support_scores: Sequence[float] | None = None) -> dict[str, Any]:
    """Score one question's repeated runs."""
    fingerprints = [_fingerprint(a) for a in answers]
    distinct = len(set(fingerprints))

    result: dict[str, Any] = {
        "runs": len(answers),
        "distinct_answers": distinct,
        "identical_every_run": distinct == 1 and len(answers) > 1,
        "mean_pairwise_similarity": mean_pairwise_similarity(answers),
        "answer_fingerprints": fingerprints,
    }

    if support_scores:
        result["grounding_score"] = confidence_interval(list(support_scores))
        result["grounding_score_range"] = [
            round(min(support_scores), 4),
            round(max(support_scores), 4),
        ]
    return result


def aggregate(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Roll per-question consistency results into a summary."""
    if not records:
        return {"questions": 0}

    multi_run = [r for r in records if r["runs"] > 1]
    if not multi_run:
        return {"questions": len(records), "runs_per_question": 1, "note": "single run; consistency not measured"}

    similarities = [
        r["mean_pairwise_similarity"]
        for r in multi_run
        if r["mean_pairwise_similarity"] is not None
    ]
    unstable = [r for r in multi_run if not r["identical_every_run"]]

    summary: dict[str, Any] = {
        "questions": len(records),
        "runs_per_question": multi_run[0]["runs"],
        "questions_identical_every_run": len(multi_run) - len(unstable),
        "questions_that_varied": len(unstable),
        "mean_pairwise_similarity": (
            round(sum(similarities) / len(similarities), 4) if similarities else None
        ),
    }

    spreads = [
        r["grounding_score"]["stdev"]
        for r in multi_run
        if r.get("grounding_score", {}).get("stdev") is not None
    ]
    if spreads:
        summary["mean_grounding_stdev"] = round(sum(spreads) / len(spreads), 4)
        summary["max_grounding_stdev"] = round(max(spreads), 4)
    return summary
