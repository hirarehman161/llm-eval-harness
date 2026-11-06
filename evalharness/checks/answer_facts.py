"""Correctness, as distinct from grounding.

Grounding asks whether an answer came from the retrieved passage. It cannot
tell whether the passage, or the answer, was the right one. FX-014 on the
fixture corpus showed the gap in miniature: an answer to a question the corpus
cannot answer scored grounded, support 1.00, citation valid.

This check closes the gap the cheapest honest way. Each question in a set can
carry `answer_facts`: the facts a correct answer must state, written as groups
of acceptable spellings. A group is met when any one spelling appears in the
answer. It is deliberately lexical and deliberately strict, and it says nothing
about prose quality. What it can say, deterministically and without a judge, is
"the answer gave 15 days when the Act says 15 days" or "it did not".

Outcomes for an answerable question:
    correct        every fact group met
    partial        some groups met
    wrong          none met
    over_refusal   the system declined a question the corpus answers

Outcomes for an unanswerable question (no facts, tagged `unanswerable`):
    correct_refusal         declined, which is the only right behaviour
    answered_unanswerable   asserted something anyway
"""

from __future__ import annotations

import re
from typing import Any, Sequence

_THOUSANDS_RE = re.compile(r"(?<=\d)[\s,.  ](?=\d{3}\b)")
_DASHES_RE = re.compile(r"[‐-―−]")
_QUOTES_RE = re.compile(r"[‘’‚‛′]")
_DQUOTES_RE = re.compile(r"[“”„‟″]")
_CITATION_RE = re.compile(r"\[chunk-[0-9a-f]{8}\]")


def normalise(text: str) -> str:
    """Lower-case, unify punctuation, drop thousands separators, squash space.

    `EUR 35 000 000`, `35,000,000` and `35000000` all become `35000000`, so a
    fact can be written once instead of in every typographic variant the Act
    and a model might use.
    """
    text = _CITATION_RE.sub(" ", text or "")
    text = _DASHES_RE.sub("-", text)
    text = _QUOTES_RE.sub("'", text)
    text = _DQUOTES_RE.sub('"', text)
    text = text.lower()
    # Applied twice so 1 000 000 collapses fully (the lookbehind needs a digit).
    text = _THOUSANDS_RE.sub("", text)
    text = _THOUSANDS_RE.sub("", text)
    return " ".join(text.split())


def _as_groups(facts: Sequence[Any]) -> list[list[str]]:
    groups: list[list[str]] = []
    for fact in facts or []:
        if isinstance(fact, str):
            groups.append([fact])
        else:
            groups.append([str(f) for f in fact])
    return [g for g in groups if g]


_NEGATORS = {"not", "no", "never", "cannot", "nor", "neither", "without"}
_CLAUSE_BREAK_RE = re.compile(r"[,.;:!?()\[\]]")


def negated(answer_norm: str, start: int, window: int = 2) -> bool:
    """True when a match is directly negated within its own clause.

    Found by the answer-key review: "exempt" matched inside "not exempt" and
    "within the scope" inside "not within the scope", so wrong answers scored
    as correct. Only the last `window` words before the match, and only words
    in the same clause, are looked at, so "No, the Act applies" is not read as
    negating "the Act applies": the comma ends the clause.
    """
    before = answer_norm[:start]
    clause = _CLAUSE_BREAK_RE.split(before)[-1]
    words = clause.split()[-window:]
    return any(w in _NEGATORS or w.endswith("n't") for w in words)


def group_met(answer_norm: str, group: Sequence[str]) -> bool:
    for alternative in group:
        needle = normalise(alternative)
        if not needle:
            continue
        # Word-boundary match where the needle starts and ends with a word
        # character, so "15 days" does not match inside "115 days".
        pattern = re.escape(needle)
        if needle[0].isalnum():
            pattern = r"(?<![a-z0-9])" + pattern
        if needle[-1].isalnum():
            pattern = pattern + r"(?![a-z0-9])"
        # An alternative that itself begins with a negation ("not exempt",
        # "cannot rely") is the negated form on purpose and is taken as is.
        self_negated = needle.split()[0] in _NEGATORS or needle.split()[0].endswith("n't")
        for m in re.finditer(pattern, answer_norm):
            if self_negated or not negated(answer_norm, m.start()):
                return True
    return False


def evaluate(
    answer: str,
    facts: Sequence[Any],
    *,
    abstained: bool,
    unanswerable: bool,
) -> dict[str, Any]:
    """Score one answer against one question's facts."""
    groups = _as_groups(facts)

    if unanswerable:
        outcome = "correct_refusal" if abstained else "answered_unanswerable"
        return {"scored": True, "outcome": outcome, "correct": abstained,
                "facts_total": 0, "facts_met": 0, "missing": []}

    if not groups:
        return {"scored": False, "outcome": "no_facts", "correct": None,
                "reason": "the question carries no answer_facts"}

    if abstained:
        return {"scored": True, "outcome": "over_refusal", "correct": False,
                "facts_total": len(groups), "facts_met": 0,
                "missing": [g[0] for g in groups]}

    answer_norm = normalise(answer)
    met = [g for g in groups if group_met(answer_norm, g)]
    missing = [g[0] for g in groups if g not in met]

    if len(met) == len(groups):
        outcome = "correct"
    elif met:
        outcome = "partial"
    else:
        outcome = "wrong"

    return {
        "scored": True,
        "outcome": outcome,
        "correct": outcome == "correct",
        "facts_total": len(groups),
        "facts_met": len(met),
        "missing": missing,
    }
