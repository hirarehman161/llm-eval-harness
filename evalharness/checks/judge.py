"""The LLM judge, and the check on the judge.

A judge is a model asked whether a sentence is supported by a passage. It
catches what word overlap cannot: correct paraphrase, and the sentence that
reuses the source's vocabulary while inverting its meaning.

It is also a model, which means it can be wrong, it can be confidently wrong,
and it is expensive. So it is off by default, its verdicts are cached like any
other response, and `agreement()` exists to measure it against a hand-labelled
sample. An unmeasured judge is not evidence, it is a second opinion from
something that cannot be cross-examined.

Cohen's kappa rather than raw agreement, because two labellers who both say
"supported" ninety per cent of the time agree ninety per cent of the time by
chance alone.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

JUDGE_PROMPT = """You are checking whether a single claim is supported by the passages below.

Answer with JSON only, in this exact shape:
{{"verdict": "SUPPORTED" or "NOT_SUPPORTED", "confidence": 0.0 to 1.0, "reason": "one short sentence"}}

Rules:
- SUPPORTED means the passages state or directly entail the claim.
- NOT_SUPPORTED means they do not, including when they are merely consistent
  with it, or when the claim goes further than the passages do.
- Judge only the claim given. Do not use anything you know from elsewhere.

CONTEXT
{context}

CLAIM
{claim}
"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def build_prompt(claim: str, context_blocks: Sequence[tuple[str, str]]) -> str:
    context = "\n\n".join(f"[{cid}]\n{text}" for cid, text in context_blocks)
    return JUDGE_PROMPT.format(context=context, claim=claim.strip())


def parse_verdict(text: str) -> dict[str, Any]:
    """Pull the verdict out of a judge response.

    Models wrap JSON in prose and in code fences often enough that this has to
    be tolerant. A response that cannot be parsed is recorded as unparseable
    rather than quietly defaulted to one of the two verdicts, because a silent
    default would move the headline number.
    """
    match = _JSON_RE.search(text or "")
    if not match:
        return {"verdict": None, "parse_error": "no JSON object in response", "raw": text[:300]}
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return {"verdict": None, "parse_error": f"invalid JSON: {exc}", "raw": text[:300]}

    verdict = str(payload.get("verdict", "")).strip().upper()
    if verdict not in ("SUPPORTED", "NOT_SUPPORTED"):
        return {"verdict": None, "parse_error": f"unknown verdict {verdict!r}", "raw": text[:300]}

    confidence = payload.get("confidence")
    try:
        confidence = round(float(confidence), 4)
    except (TypeError, ValueError):
        confidence = None

    return {
        "verdict": verdict,
        "supported": verdict == "SUPPORTED",
        "confidence": confidence,
        "reason": str(payload.get("reason", ""))[:300],
    }


def judge_claims(
    claims: Sequence[str],
    context_blocks: Sequence[tuple[str, str]],
    provider,
    cache=None,
    budget=None,
) -> dict[str, Any]:
    """Run the judge over each claim in an answer."""
    results: list[dict[str, Any]] = []
    for claim in claims:
        completion = provider.generate(
            build_prompt(claim, context_blocks), cache=cache, budget=budget
        )
        verdict = parse_verdict(completion.text)
        verdict["claim"] = claim
        verdict["cached"] = completion.cached
        results.append(verdict)

    decided = [r for r in results if r.get("verdict")]
    return {
        "claims_judged": len(results),
        "claims_parsed": len(decided),
        "parse_failures": len(results) - len(decided),
        "supported_fraction": (
            round(sum(1 for r in decided if r["supported"]) / len(decided), 4)
            if decided
            else None
        ),
        "results": results,
    }


def agreement(judge_labels: Sequence[bool], human_labels: Sequence[bool]) -> dict[str, Any]:
    """Cohen's kappa between the judge and a hand-labelled sample.

    Kappa reads roughly: below 0.2 is poor, 0.2 to 0.4 fair, 0.4 to 0.6
    moderate, 0.6 to 0.8 substantial, above 0.8 near-identical. Anything below
    moderate means the judge's numbers should not be published as findings.
    """
    if len(judge_labels) != len(human_labels):
        raise ValueError("judge and human label lists must be the same length")
    n = len(judge_labels)
    if n == 0:
        return {"n": 0, "kappa": None, "reason": "no labelled sample"}

    observed = sum(1 for a, b in zip(judge_labels, human_labels) if a == b) / n

    judge_true = sum(judge_labels) / n
    human_true = sum(human_labels) / n
    expected = judge_true * human_true + (1 - judge_true) * (1 - human_true)

    if expected == 1.0:
        # Both labellers said the same thing every time, so chance agreement is
        # total and kappa is undefined. Reported as undefined, not as 1.0.
        return {
            "n": n,
            "observed_agreement": round(observed, 4),
            "kappa": None,
            "reason": "chance agreement is 1.0; the sample has no variation",
        }

    kappa = (observed - expected) / (1 - expected)
    return {
        "n": n,
        "observed_agreement": round(observed, 4),
        "expected_agreement": round(expected, 4),
        "kappa": round(kappa, 4),
        "interpretation": _kappa_label(kappa),
    }


def _kappa_label(kappa: float) -> str:
    if kappa < 0.0:
        return "worse than chance"
    if kappa < 0.2:
        return "poor"
    if kappa < 0.4:
        return "fair"
    if kappa < 0.6:
        return "moderate"
    if kappa < 0.8:
        return "substantial"
    return "near-identical"
