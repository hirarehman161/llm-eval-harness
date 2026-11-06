"""Command line entry point.

    python -m evalharness.run --questions questions/fixtures.v1.json \
                              --corpus tests/fixtures/corpus

Writes a timestamped results file containing the scores, the answers they came
from, the prompt template version, the corpus checksums, the model settings and
the cache statistics. Everything needed to argue with the numbers later is in
the one file.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .cache import ResponseCache
from .checks import consistency, grounding, retrieval_correctness
from .config import BudgetGuard, Config
from .corpus import Corpus
from .pipeline import PROMPT_TEMPLATE_VERSION, run_question
from .providers import build_provider
from .questions import QuestionSet
from .retrieval import Retriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalharness",
        description="Evaluate a retrieval-augmented LLM system for grounding, "
        "retrieval correctness and run-to-run consistency.",
    )
    parser.add_argument("--config", default="config.toml", help="TOML config file")
    parser.add_argument("--questions", required=True, help="question set JSON")
    parser.add_argument("--corpus", help="corpus directory (overrides the config)")
    parser.add_argument("--provider", help="stub | openai_compat | ollama")
    parser.add_argument("--model", help="model name")
    parser.add_argument("--k", type=int, help="chunks to retrieve per question")
    parser.add_argument(
        "--temperature",
        type=float,
        help="sampling temperature (overrides the config). At 0 a local model "
        "is close to deterministic, so a consistency run there mostly measures "
        "the serving stack; production chat usually runs warmer",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="identical runs per question, for the consistency check",
    )
    parser.add_argument(
        "--context",
        choices=("retrieved", "oracle"),
        default="retrieved",
        help="retrieved: the model sees what BM25 found (the real system). "
        "oracle: the model sees the gold passages from the answer key, which "
        "takes the retriever out of the result",
    )
    parser.add_argument("--cache-mode", choices=("auto", "offline", "refresh"))
    parser.add_argument("--cache-dir", help="where cached responses live")
    parser.add_argument("--max-usd", type=float, help="hard spending limit for this run")
    parser.add_argument("--judge", action="store_true", help="enable the LLM judge")
    parser.add_argument("--out", help="results file path (default: auto-named)")
    parser.add_argument("--quiet", action="store_true", help="suppress the summary table")
    parser.add_argument(
        "--fail-on",
        default="none",
        choices=("none", "broken-key", "retrieval-miss"),
        help="exit non-zero on this condition, for use as a CI gate",
    )
    return parser


def apply_overrides(cfg: Config, args: argparse.Namespace) -> None:
    if args.corpus:
        cfg.set(args.corpus, "corpus", "path")
    if args.provider:
        cfg.set(args.provider, "model", "provider")
    if args.model:
        cfg.set(args.model, "model", "name")
    if args.k is not None:
        cfg.set(args.k, "retrieval", "k")
    if args.temperature is not None:
        cfg.set(args.temperature, "model", "temperature")
    if args.cache_mode:
        cfg.set(args.cache_mode, "cache", "mode")
    if args.cache_dir:
        cfg.set(args.cache_dir, "cache", "dir")
    if args.max_usd is not None:
        cfg.set(args.max_usd, "budget", "max_usd")
    if args.judge:
        cfg.set(True, "checks", "judge", "enabled")


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    retrieval_records = [r["retrieval"] for r in results if r.get("retrieval")]
    grounding_records = [
        run["grounding"]
        for r in results
        for run in r["runs"]
        if not run.get("skipped")
    ]
    consistency_records = [
        r["consistency"] for r in results if r.get("consistency", {}).get("runs")
    ]

    return {
        "questions": len(results),
        "answers": len(grounding_records),
        "retrieval": retrieval_correctness.aggregate(retrieval_records),
        "grounding": grounding.aggregate(grounding_records),
        "consistency": consistency.aggregate(consistency_records),
        "questions_with_broken_key": sum(1 for r in results if r.get("key_problems")),
    }


def print_summary(summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    retr = summary["retrieval"]
    ground = summary["grounding"]
    cons = summary["consistency"]

    print()
    print(f"  questions          {summary['questions']}")
    print(f"  answers scored     {summary['answers']}")
    print()
    print("  retrieval")
    if retr.get("scored_questions"):
        print(f"    hit rate at k    {retr['hit_rate_at_k']:.2f}  "
              f"({retr['scored_questions']} questions with an answer key)")
        print(f"    MRR              {retr['mrr']:.2f}")
        if retr.get("misses"):
            print(f"    missed           {len(retr['misses'])}")
    else:
        print("    not scored: no answer key resolved against this corpus")
    print()
    print("  grounding")
    if ground.get("mean_supported_fraction") is not None:
        print(f"    mean support     {ground['mean_supported_fraction']:.2f}  "
              f"({ground['answers_scored_for_support']} answers)")
    print(f"    abstentions      {ground.get('abstentions', 0)}")
    print(f"    invented cites   {ground.get('fabricated_citation_count', 0)}")
    print(f"    no citation      {ground.get('answers_without_any_citation', 0)}")
    verdicts = ground.get("verdicts", {})
    if verdicts:
        print("    verdicts         " + ", ".join(f"{k}={v}" for k, v in verdicts.items()))
    if cons.get("runs_per_question", 1) > 1:
        print()
        print("  consistency")
        print(f"    runs per question {cons['runs_per_question']}")
        print(f"    varied            {cons['questions_that_varied']} of "
              f"{cons['questions']} questions")
        if cons.get("mean_pairwise_similarity") is not None:
            print(f"    mean similarity   {cons['mean_pairwise_similarity']:.2f}")
        if cons.get("max_grounding_stdev") is not None:
            print(f"    max score stdev   {cons['max_grounding_stdev']:.3f}")

    broken = [r for r in results if r.get("key_problems")]
    if broken:
        print()
        print(f"  answer key problems on {len(broken)} question(s):")
        for r in broken[:5]:
            for problem in r["key_problems"][:2]:
                print(f"    {r['question_id']}: {problem}")
    print()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    config_path = Path(args.config)
    cfg = Config.load(config_path if config_path.is_file() else None)
    apply_overrides(cfg, args)

    corpus = Corpus.build(
        cfg.get("corpus", "path"),
        target_chars=cfg.get("corpus", "chunk_target_chars"),
        overlap_chars=cfg.get("corpus", "chunk_overlap_chars"),
        heading_patterns=cfg.get("corpus", "heading_patterns", default=[]),
    )
    question_set = QuestionSet.load(args.questions)
    key_report = question_set.resolve_against(corpus)

    retriever = Retriever(
        corpus,
        k1=cfg.get("retrieval", "bm25_k1"),
        b=cfg.get("retrieval", "bm25_b"),
    )

    cache = ResponseCache(cfg.get("cache", "dir"), mode=cfg.get("cache", "mode"))
    budget = BudgetGuard.from_config(cfg)

    provider = build_provider(
        cfg.get("model", "provider"),
        cfg.get("model", "name"),
        temperature=cfg.get("model", "temperature"),
        max_tokens=cfg.get("model", "max_tokens"),
    )

    judge_provider = None
    if cfg.get("checks", "judge", "enabled"):
        judge_name = cfg.get("checks", "judge", "provider")
        # The stub judge is a separate class, so "stub" here means the judge
        # double rather than the extractive answerer.
        judge_provider = build_provider(
            "stub_judge" if judge_name == "stub" else judge_name,
            cfg.get("checks", "judge", "name"),
        )

    started = datetime.now(timezone.utc)
    results: list[dict[str, Any]] = []
    for question in question_set.questions:
        result = run_question(
            question,
            retriever,
            provider,
            k=cfg.get("retrieval", "k"),
            repeats=max(1, args.repeats),
            cache=cache,
            budget=budget,
            citation_pattern=cfg.get("checks", "grounding", "citation_pattern"),
            support_threshold=cfg.get("checks", "grounding", "claim_support_threshold"),
            judge_provider=judge_provider,
            context_mode=args.context,
        )
        results.append(result.to_dict())
    finished = datetime.now(timezone.utc)

    summary = summarise(results)

    payload = {
        "harness_version": __version__,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": finished.isoformat(timespec="seconds"),
        "duration_seconds": round((finished - started).total_seconds(), 3),
        "python": platform.python_version(),
        "config": cfg.to_dict(),
        "model": provider.describe(),
        "judge": judge_provider.describe() if judge_provider else None,
        "repeats": max(1, args.repeats),
        "context_mode": args.context,
        "corpus": {
            "path": str(cfg.get("corpus", "path")),
            "documents": corpus.provenance(),
            "chunk_count": len(corpus),
        },
        "question_set": question_set.describe(),
        "answer_key": key_report,
        "cache": cache.stats(),
        "budget": budget.summary(),
        "summary": summary,
        "results": results,
    }

    results_dir = Path(cfg.get("run", "results_dir", default="results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    model_slug = str(cfg.get("model", "name")).replace("/", "-").replace(":", "-")
    if args.context != "retrieved":
        model_slug += f"_{args.context}"
    out_path = Path(args.out) if args.out else results_dir / f"run_{stamp}_{model_slug}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not args.quiet:
        print(f"\n{question_set.name} on {provider.provider_name}:{provider.model}, "
              f"{len(corpus)} chunks")
        print_summary(summary, results)
        print(f"  written to {out_path}")

    # Exit codes, so this can gate a build.
    if args.fail_on == "broken-key" and key_report["broken_keys"]:
        print("FAIL: the answer key does not resolve against this corpus", file=sys.stderr)
        return 2
    if args.fail_on == "retrieval-miss" and summary["retrieval"].get("misses"):
        print("FAIL: at least one question did not retrieve its gold chunk", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
