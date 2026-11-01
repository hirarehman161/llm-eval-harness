"""Turn a results file into something a person will read.

    python -m evalharness.report results/run_20261026T113432Z_stub.json

Markdown, so it renders in a pull request, in a job summary and on a results
page without a build step.

The order is deliberate: what failed comes first, the scoreboard last. A report
that opens with a green average and buries the misses is how a system with real
problems passes review.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    retrieval = summary["retrieval"]
    grounding = summary["grounding"]
    consistency = summary["consistency"]
    model = payload["model"]

    lines: list[str] = []
    lines.append(f"# Evaluation run: {payload['question_set']['name']}")
    lines.append("")
    lines.append(
        f"{model['provider']}:{model['model']} against "
        f"{payload['corpus']['chunk_count']} chunks from "
        f"{len(payload['corpus']['documents'])} document(s). "
        f"{payload['repeats']} run(s) per question. "
        f"Finished {payload['finished_utc']}."
    )
    lines.append("")

    # What went wrong, first.
    problems: list[str] = []

    if grounding.get("fabricated_citation_count"):
        problems.append(
            f"- {grounding['fabricated_citation_count']} answer(s) cited a chunk that was "
            f"never retrieved. This is a hallucinated source."
        )
    if grounding.get("answers_without_any_citation"):
        problems.append(
            f"- {grounding['answers_without_any_citation']} answer(s) cited nothing at all, "
            f"so no sentence can be traced to a passage."
        )
    for miss in retrieval.get("misses", [])[:10]:
        problems.append(
            f"- retrieval miss: wanted {', '.join(miss['gold'])}, got "
            f"{', '.join(miss['retrieved'][:3])}"
        )
    if consistency.get("questions_that_varied"):
        problems.append(
            f"- {consistency['questions_that_varied']} of {consistency['questions']} "
            f"question(s) gave a different answer across identical runs."
        )
    if summary.get("questions_with_broken_key"):
        problems.append(
            f"- {summary['questions_with_broken_key']} question(s) have an answer key that "
            f"no longer resolves against the corpus, so they were not scored."
        )

    lines.append("## Findings")
    lines.append("")
    lines.extend(problems if problems else ["Nothing failed in this run."])
    if not problems:
        lines.append("")
        lines.append(
            "A run where nothing fails is a statement about the question set as much "
            "as about the system. If it stays green, the questions are too easy."
        )
    lines.append("")

    lines.append("## Scores")
    lines.append("")
    lines.append("| Check | Measure | Value |")
    lines.append("| --- | --- | --- |")
    if retrieval.get("scored_questions"):
        lines.append(f"| Retrieval | hit rate at k | {_fmt(retrieval['hit_rate_at_k'])} |")
        lines.append(f"| Retrieval | MRR | {_fmt(retrieval['mrr'])} |")
        lines.append(f"| Retrieval | questions with an answer key | {retrieval['scored_questions']} |")
    lines.append(
        f"| Grounding | mean supported fraction | {_fmt(grounding.get('mean_supported_fraction'))} |"
    )
    lines.append(f"| Grounding | abstentions | {grounding.get('abstentions', 0)} |")
    lines.append(
        f"| Grounding | invented citations | {grounding.get('fabricated_citation_count', 0)} |"
    )
    if consistency.get("runs_per_question", 1) > 1:
        lines.append(
            f"| Consistency | questions that varied | {consistency['questions_that_varied']} |"
        )
        lines.append(
            f"| Consistency | mean pairwise similarity | "
            f"{_fmt(consistency.get('mean_pairwise_similarity'))} |"
        )
        lines.append(
            f"| Consistency | largest score stdev | {_fmt(consistency.get('max_grounding_stdev'), 3)} |"
        )
    lines.append("")

    lines.append("## Per question")
    lines.append("")
    lines.append("| id | gold rank | verdict | support |")
    lines.append("| --- | --- | --- | --- |")
    for result in payload["results"]:
        first_run = next((r for r in result["runs"] if not r.get("skipped")), None)
        verdict = first_run["grounding"]["verdict"] if first_run else "no answer"
        support = (
            first_run["grounding"]["claim_overlap"].get("supported_fraction")
            if first_run
            else None
        )
        rank = result["retrieval"].get("first_gold_rank")
        lines.append(
            f"| {result['question_id']} | {rank if rank else 'not scored'} | "
            f"{verdict} | {_fmt(support)} |"
        )
    lines.append("")

    lines.append("## Reproducing this")
    lines.append("")
    lines.append(f"- harness {payload['harness_version']}, prompt template "
                 f"`{payload['prompt_template_version']}`, Python {payload['python']}")
    lines.append(f"- cache: {payload['cache']['hits']} hits, {payload['cache']['writes']} writes, "
                 f"mode `{payload['cache']['mode']}`")
    lines.append(f"- spend: ${payload['budget']['spent_usd']:.4f} over "
                 f"{payload['budget']['calls']} call(s)")
    for doc in payload["corpus"]["documents"]:
        lines.append(f"- corpus `{doc['doc_id']}`: {doc['chars']:,} chars, sha256 `{doc['sha256'][:16]}...`")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a results file as Markdown.")
    parser.add_argument("results", help="a results JSON file")
    parser.add_argument("--out", help="write here instead of printing")
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.results).read_text(encoding="utf-8"))
    markdown = render(payload)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(markdown, encoding="utf-8")
        print(f"written to {args.out}")
    else:
        print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
