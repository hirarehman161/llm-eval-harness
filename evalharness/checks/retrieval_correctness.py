"""Check 2: did the retriever fetch the right passage at all?

This is kept separate from grounding on purpose, because the two get conflated
constantly and the difference is where the real bugs live. An answer can be
perfectly grounded in a passage that does not answer the question: every
sentence traceable to a source, every citation valid, and the answer still
wrong because the retriever handed the model the wrong chunk. Grounding alone
scores that as a pass.

Measured against an answer key that names the chunk a correct answer must come
from, so this check needs a human to have decided what the right passage is.
That is the cost of measuring it, and it is why most systems do not.
"""

from __future__ import annotations

from typing import Any, Sequence


def evaluate(
    retrieved_ids: Sequence[str],
    gold_ids: Sequence[str],
    k: int | None = None,
) -> dict[str, Any]:
    """Score one question's retrieval against its answer key.

    hit_at_k        any gold chunk anywhere in the top k
    reciprocal_rank 1/rank of the first gold chunk, 0 when none is found.
                    Averaged over a question set this is MRR
    precision_at_k  fraction of the returned chunks that are gold
    recall_at_k     fraction of the gold chunks that were returned
    """
    k = k if k is not None else len(retrieved_ids)
    top = list(retrieved_ids)[:k]
    gold = set(gold_ids)

    if not gold:
        # No answer key for this question. Reported, not silently scored as a
        # pass, because an unscored question that looks scored is worse than a
        # gap you can see.
        return {
            "scored": False,
            "reason": "no gold chunk ids in the answer key",
            "retrieved": top,
            "gold": [],
        }

    found = [cid for cid in top if cid in gold]
    first_rank = next((i for i, cid in enumerate(top, start=1) if cid in gold), 0)

    return {
        "scored": True,
        "hit_at_k": bool(found),
        "first_gold_rank": first_rank,
        "reciprocal_rank": round(1.0 / first_rank, 6) if first_rank else 0.0,
        "precision_at_k": round(len(found) / len(top), 6) if top else 0.0,
        "recall_at_k": round(len(found) / len(gold), 6),
        "k": k,
        "retrieved": top,
        "gold": sorted(gold),
        "missed_gold": sorted(gold - set(top)),
    }


def aggregate(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Roll per-question retrieval scores into a summary."""
    scored = [r for r in records if r.get("scored")]
    if not scored:
        return {"scored_questions": 0, "unscored_questions": len(records)}

    n = len(scored)
    return {
        "scored_questions": n,
        "unscored_questions": len(records) - n,
        "hit_rate_at_k": round(sum(1 for r in scored if r["hit_at_k"]) / n, 4),
        "mrr": round(sum(r["reciprocal_rank"] for r in scored) / n, 4),
        "mean_precision_at_k": round(sum(r["precision_at_k"] for r in scored) / n, 4),
        "mean_recall_at_k": round(sum(r["recall_at_k"] for r in scored) / n, 4),
        "misses": [
            {"gold": r["gold"], "retrieved": r["retrieved"]}
            for r in scored
            if not r["hit_at_k"]
        ],
    }
