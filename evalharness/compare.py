"""Score runs for correctness and compare engines on the same questions.

    python -m evalharness.compare --questions questions/aiact.v1.json \
        --runs results/run_A.json results/run_B.json \
        --out results/compare.json --md results/compare.md

`evalharness.run` measures retrieval, grounding and consistency. This module
adds the thing those cannot see, whether the answer was right, and lines two
or more engines up against each other on identical questions and identical
retrieved context.

Because retrieval is BM25 and deterministic, every engine is shown exactly the
same passages for a given question. A difference between engines is therefore
a difference in how they read, not in what they were given. That is what makes
a paired comparison legitimate here.

Statistics are kept small and stated:
- proportions carry a Wilson 95% interval, which behaves at small n and near 0
  or 1 where the normal approximation does not;
- the engine-to-engine comparison is an exact McNemar test on the discordant
  pairs, because the same question answered by two engines is paired data, and
  treating it as two independent samples overstates the evidence.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

from .checks import answer_facts

GROUNDED_VERDICTS = {"grounded", "partially_grounded"}


# --------------------------------------------------------------------- stats

def wilson(successes: int, n: int, z: float = 1.96) -> dict[str, Any]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "ci95": None}
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {
        "k": successes,
        "n": n,
        "rate": round(p, 4),
        "ci95": [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)],
    }


def mcnemar_exact(b: int, c: int) -> float | None:
    """Two-sided exact McNemar p-value from the two discordant counts.

    b = first engine right and second wrong, c = the reverse. Under the null
    the discordant pairs split 50/50, so this is a binomial test on b of b+c.
    """
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return round(min(1.0, 2 * tail), 6)


# --------------------------------------------------------------------- scoring

def load_question_extras(path: str | Path) -> dict[str, dict[str, Any]]:
    """The fields evalharness.run ignores: facts, expected answer, source."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    extras = {}
    for q in payload.get("questions", []):
        tags = list(q.get("tags", []))
        extras[str(q["id"])] = {
            "answer_facts": q.get("answer_facts", []),
            "expected_answer": q.get("expected_answer", ""),
            "source": q.get("source", ""),
            "tags": tags,
            "unanswerable": "unanswerable" in tags,
        }
    return extras


def score_run(run: dict[str, Any], extras: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Correctness for every answer in one results file."""
    model = run.get("model", {})
    label = f"{model.get('provider', '?')}:{model.get('model', '?')}"
    questions = []

    for r in run.get("results", []):
        qid = r["question_id"]
        meta = extras.get(qid, {"answer_facts": [], "unanswerable": False, "tags": r.get("tags", [])})
        retrieval = r.get("retrieval", {})
        per_run = []
        for attempt in r.get("runs", []):
            if attempt.get("skipped"):
                continue
            g = attempt.get("grounding", {})
            correctness = answer_facts.evaluate(
                attempt.get("answer", ""),
                meta["answer_facts"],
                abstained=bool(g.get("abstained")),
                unanswerable=meta["unanswerable"],
            )
            per_run.append({
                "run": attempt.get("run"),
                "outcome": correctness["outcome"],
                "correct": correctness.get("correct"),
                "missing": correctness.get("missing", []),
                "grounding_verdict": g.get("verdict"),
                "supported_fraction": g.get("claim_overlap", {}).get("supported_fraction"),
                "fabricated_citations": g.get("citations", {}).get("fabricated_citations", []),
                "truncated": bool(attempt.get("usage", {}).get("truncated")),
                "answer": attempt.get("answer", ""),
            })
        if not per_run:
            continue
        first = per_run[0]
        outcomes = [p["outcome"] for p in per_run]
        questions.append({
            "question_id": qid,
            "tags": meta.get("tags", []),
            "unanswerable": meta["unanswerable"],
            "retrieval_scored": bool(retrieval.get("scored")),
            "retrieval_hit": bool(retrieval.get("hit_at_k")) if retrieval.get("scored") else None,
            "first": first,
            "runs": per_run,
            "outcome_flipped": len(set(outcomes)) > 1,
            "distinct_outcomes": sorted(set(outcomes)),
        })

    return {"label": label, "model": model, "repeats": run.get("repeats", 1),
            "temperature": run.get("config", {}).get("model", {}).get("temperature"),
            "questions": questions}


def summarise_model(scored: dict[str, Any]) -> dict[str, Any]:
    qs = scored["questions"]
    answerable = [q for q in qs if not q["unanswerable"] and q["first"]["correct"] is not None]
    unanswerable = [q for q in qs if q["unanswerable"]]

    def count(items, outcome):
        return sum(1 for q in items if q["first"]["outcome"] == outcome)

    grounded_but_wrong = [
        q["question_id"] for q in qs
        if q["first"]["grounding_verdict"] in GROUNDED_VERDICTS
        and q["first"]["outcome"] in ("wrong", "partial", "answered_unanswerable")
    ]

    hit = [q for q in answerable if q["retrieval_hit"] is True]
    miss = [q for q in answerable if q["retrieval_hit"] is False]

    verdicts: dict[str, int] = {}
    for q in qs:
        v = q["first"]["grounding_verdict"] or "none"
        verdicts[v] = verdicts.get(v, 0) + 1

    multi = [q for q in qs if len(q["runs"]) > 1]
    return {
        "label": scored["label"],
        "temperature": scored["temperature"],
        "repeats": scored["repeats"],
        "answerable": {
            "n": len(answerable),
            "correct": wilson(count(answerable, "correct"), len(answerable)),
            "partial": count(answerable, "partial"),
            "wrong": count(answerable, "wrong"),
            "over_refusal": count(answerable, "over_refusal"),
        },
        "unanswerable": {
            "n": len(unanswerable),
            "correct_refusal": wilson(count(unanswerable, "correct_refusal"), len(unanswerable)),
            "answered_anyway": [q["question_id"] for q in unanswerable
                                if q["first"]["outcome"] == "answered_unanswerable"],
        },
        "correct_given_retrieval_hit": wilson(count(hit, "correct"), len(hit)),
        "correct_given_retrieval_miss": wilson(count(miss, "correct"), len(miss)),
        "grounding_verdicts": verdicts,
        "grounded_but_wrong": grounded_but_wrong,
        "fabricated_citation_answers": [q["question_id"] for q in qs if q["first"]["fabricated_citations"]],
        "truncated_answers": [q["question_id"] for q in qs if q["first"]["truncated"]],
        "consistency": {
            "questions_repeated": len(multi),
            "outcome_flipped": [q["question_id"] for q in multi if q["outcome_flipped"]],
        } if multi else None,
    }


def compare_pair(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Paired correctness on the questions both engines answered."""
    amap = {q["question_id"]: q for q in a["questions"] if q["first"]["correct"] is not None}
    bmap = {q["question_id"]: q for q in b["questions"] if q["first"]["correct"] is not None}
    shared = sorted(set(amap) & set(bmap))
    both = only_a = only_b = neither = 0
    disagreements = []
    for qid in shared:
        ca, cb = amap[qid]["first"]["correct"], bmap[qid]["first"]["correct"]
        if ca and cb:
            both += 1
        elif ca:
            only_a += 1
            disagreements.append(qid)
        elif cb:
            only_b += 1
            disagreements.append(qid)
        else:
            neither += 1
    return {
        "a": a["label"],
        "b": b["label"],
        "questions": len(shared),
        "both_correct": both,
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "neither_correct": neither,
        "agreement": round((both + neither) / len(shared), 4) if shared else None,
        "mcnemar_exact_p": mcnemar_exact(only_a, only_b),
        "disagreements": disagreements,
        "note": "Same questions, same retrieved context (BM25 is deterministic), first run of each. "
                "Includes unanswerable questions, where correct means declining.",
    }


# --------------------------------------------------------------------- report

def _pct(w: dict[str, Any]) -> str:
    if not w or w.get("rate") is None:
        return "n/a"
    lo, hi = w["ci95"]
    return f"{w['k']}/{w['n']} ({w['rate']:.0%}, 95% CI {lo:.0%} to {hi:.0%})"


def render_markdown(summaries: Sequence[dict[str, Any]], pairs: Sequence[dict[str, Any]]) -> str:
    lines = ["# Correctness and engine comparison", ""]
    for s in summaries:
        a = s["answerable"]
        u = s["unanswerable"]
        lines += [
            f"## {s['label']} (temperature {s['temperature']}, repeats {s['repeats']})",
            "",
            f"- Answerable questions correct: {_pct(a['correct'])}; partial {a['partial']}, "
            f"wrong {a['wrong']}, declined although answerable {a['over_refusal']}",
            f"- Unanswerable questions correctly declined: {_pct(u['correct_refusal'])}"
            + (f"; answered anyway: {', '.join(u['answered_anyway'])}" if u["answered_anyway"] else ""),
            f"- Correct when retrieval found the passage: {_pct(s['correct_given_retrieval_hit'])}",
            f"- Correct when retrieval missed it: {_pct(s['correct_given_retrieval_miss'])}",
            f"- Grounded (or partly grounded) but wrong: {len(s['grounded_but_wrong'])}"
            + (f" ({', '.join(s['grounded_but_wrong'])})" if s["grounded_but_wrong"] else ""),
            f"- Answers citing a chunk that was never retrieved: {len(s['fabricated_citation_answers'])}",
            f"- Answers cut off by the token limit: {len(s['truncated_answers'])}",
        ]
        if s["consistency"]:
            c = s["consistency"]
            lines.append(f"- Correctness outcome changed between identical runs: "
                         f"{len(c['outcome_flipped'])} of {c['questions_repeated']}"
                         + (f" ({', '.join(c['outcome_flipped'])})" if c["outcome_flipped"] else ""))
        lines.append("")
    for p in pairs:
        lines += [
            f"## {p['a']} vs {p['b']}",
            "",
            f"{p['questions']} paired questions: both correct {p['both_correct']}, "
            f"only {p['a']} {p['only_a_correct']}, only {p['b']} {p['only_b_correct']}, "
            f"neither {p['neither_correct']}. Exact McNemar p = {p['mcnemar_exact_p']}.",
            "",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", required=True, help="question set with answer_facts")
    parser.add_argument("--runs", nargs="+", required=True, help="results files from evalharness.run")
    parser.add_argument("--out", help="JSON output path")
    parser.add_argument("--md", help="Markdown output path")
    args = parser.parse_args(argv)

    extras = load_question_extras(args.questions)
    scored = [score_run(json.loads(Path(p).read_text(encoding="utf-8")), extras) for p in args.runs]
    summaries = [summarise_model(s) for s in scored]
    pairs = [compare_pair(scored[i], scored[j])
             for i in range(len(scored)) for j in range(i + 1, len(scored))]

    payload = {"question_set": args.questions, "runs": args.runs,
               "summaries": summaries, "pairs": pairs, "scored": scored}
    if args.out:
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_markdown(summaries, pairs)
    if args.md:
        Path(args.md).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
