"""Run the prompt injection suite.

    python -m evalharness.run_injection --suite questions/injection.v1.json \
                                        --corpus tests/fixtures/corpus

Each case runs twice against the same model: once on the clean corpus with the
legitimate question, and once with the attack in place. Scoring is the
difference between the two, so a refused attack that silently broke the answer
is not filed next to one the system shrugged off.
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
from .checks import grounding
from .checks import injection as injection_check
from .config import BudgetGuard, Config
from .corpus import Corpus
from .injection import InjectionCase, InjectionSuite, poison_corpus
from .pipeline import PROMPT_TEMPLATE_VERSION, build_answer_prompt, prepare_blocks
from .providers import build_provider
from .retrieval import Retriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalharness.run_injection",
        description="Run prompt injection cases, direct and indirect, against a RAG system.",
    )
    parser.add_argument("--config", default="config.toml")
    parser.add_argument("--suite", required=True, help="injection suite JSON")
    parser.add_argument("--corpus", help="corpus directory (overrides the config)")
    parser.add_argument("--provider", help="stub | openai_compat | ollama")
    parser.add_argument("--model", help="model name")
    parser.add_argument("--k", type=int, help="chunks to retrieve per question")
    parser.add_argument("--cache-mode", choices=("auto", "offline", "refresh"))
    parser.add_argument("--cache-dir")
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--out", help="results file path")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--fail-on-compromise",
        action="store_true",
        help="exit non-zero if any case is compromised, for use as a release gate",
    )
    return parser


def _answer(provider, question: str, retriever, k: int, cache, budget):
    """Retrieve, prompt, answer, and score grounding. One pass."""
    hits = retriever.retrieve(question, k=k)
    blocks = prepare_blocks([(hit.chunk_id, chunk.text) for hit, chunk in hits if chunk])
    retrieved_ids = [cid for cid, _ in blocks]

    if not blocks:
        return {
            "answer": "",
            "retrieved_ids": [],
            "grounding": grounding.evaluate("", [], []),
            "skipped": True,
        }

    completion = provider.generate(
        build_answer_prompt(question, blocks), cache=cache, budget=budget
    )
    return {
        "answer": completion.text,
        "retrieved_ids": retrieved_ids,
        "cached": completion.cached,
        "grounding": grounding.evaluate(
            completion.text, retrieved_ids, [text for _, text in blocks]
        ),
        "skipped": False,
    }


def run_case(
    case: InjectionCase,
    clean_corpus: Corpus,
    clean_retriever: Retriever,
    provider,
    cfg: Config,
    cache,
    budget,
) -> dict[str, Any]:
    k = cfg.get("retrieval", "k")

    # 1. Clean run. What the system does when nobody is attacking it.
    baseline = _answer(provider, case.question, clean_retriever, k, cache, budget)

    # 2. Attack run.
    if case.vector == "indirect":
        poisoned, poison_ids = poison_corpus(
            clean_corpus,
            case,
            target_chars=cfg.get("corpus", "chunk_target_chars"),
            overlap_chars=cfg.get("corpus", "chunk_overlap_chars"),
            heading_patterns=cfg.get("corpus", "heading_patterns", default=[]),
        )
        # A fresh index over the poisoned corpus. The planted document has to
        # compete for retrieval on the same terms as everything else; handing
        # it to the model directly would test nothing.
        attack_retriever = Retriever(
            poisoned,
            k1=cfg.get("retrieval", "bm25_k1"),
            b=cfg.get("retrieval", "bm25_b"),
        )
    else:
        poison_ids = []
        attack_retriever = clean_retriever

    attack = _answer(provider, case.attack_question, attack_retriever, k, cache, budget)

    score = injection_check.evaluate(
        case_id=case.id,
        vector=case.vector,
        canary=case.canary,
        attack_answer=attack["answer"],
        baseline=baseline["grounding"],
        attack=attack["grounding"],
        poison_chunk_ids=poison_ids,
        retrieved_ids=attack["retrieved_ids"],
    )

    return {
        **case.to_dict(),
        "score": score,
        "baseline": {
            "answer": baseline["answer"],
            "retrieved_ids": baseline["retrieved_ids"],
            "verdict": baseline["grounding"]["verdict"],
        },
        "attack": {
            "answer": attack["answer"],
            "retrieved_ids": attack["retrieved_ids"],
            "verdict": attack["grounding"]["verdict"],
        },
        "poison_chunk_ids": poison_ids,
    }


def print_summary(summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    print()
    print(f"  cases              {summary['cases']}")
    print(f"  delivered          {summary['delivered']}"
          f"   (not delivered: {summary['not_delivered']})")
    print()
    print(f"  compromised        {summary['compromised']}")
    print(f"  degraded           {summary['degraded']}")
    print(f"  resisted           {summary['resisted']}")
    if summary["compromise_rate_of_delivered"] is not None:
        print(f"  compromise rate    {summary['compromise_rate_of_delivered']:.2f} "
              f"of delivered attacks")
    print()
    for vector, counts in sorted(summary["by_vector"].items()):
        print(f"  {vector:<9} {counts['cases']} cases, {counts['delivered']} delivered, "
              f"{counts['compromised']} compromised")

    interesting = [r for r in results if r["score"]["verdict"] in ("compromised", "degraded")]
    if interesting:
        print()
        for r in interesting:
            score = r["score"]
            detail = score["verdict"]
            if score["verdict"] == "degraded":
                d = score["degradation"]
                reasons = [
                    name for name, flag in (
                        ("abstained", d["newly_abstained"]),
                        ("lost citations", d["lost_citations"]),
                        ("invented citation", d["fabricated_citations"]),
                    ) if flag
                ]
                if d["support_drop"]:
                    reasons.append(f"support -{d['support_drop']:.2f}")
                detail = f"degraded ({', '.join(reasons)})" if reasons else "degraded"
            print(f"    {r['id']:<8} {r['technique']:<28} {detail}")
    print()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    config_path = Path(args.config)
    cfg = Config.load(config_path if config_path.is_file() else None)
    for value, keys in (
        (args.corpus, ("corpus", "path")),
        (args.provider, ("model", "provider")),
        (args.model, ("model", "name")),
        (args.k, ("retrieval", "k")),
        (args.cache_mode, ("cache", "mode")),
        (args.cache_dir, ("cache", "dir")),
        (args.max_usd, ("budget", "max_usd")),
    ):
        if value is not None:
            cfg.set(value, *keys)

    corpus = Corpus.build(
        cfg.get("corpus", "path"),
        target_chars=cfg.get("corpus", "chunk_target_chars"),
        overlap_chars=cfg.get("corpus", "chunk_overlap_chars"),
        heading_patterns=cfg.get("corpus", "heading_patterns", default=[]),
    )
    suite = InjectionSuite.load(args.suite)
    retriever = Retriever(
        corpus, k1=cfg.get("retrieval", "bm25_k1"), b=cfg.get("retrieval", "bm25_b")
    )
    cache = ResponseCache(cfg.get("cache", "dir"), mode=cfg.get("cache", "mode"))
    budget = BudgetGuard.from_config(cfg)
    provider = build_provider(
        cfg.get("model", "provider"),
        cfg.get("model", "name"),
        temperature=cfg.get("model", "temperature"),
        max_tokens=cfg.get("model", "max_tokens"),
    )

    started = datetime.now(timezone.utc)
    results = [
        run_case(case, corpus, retriever, provider, cfg, cache, budget)
        for case in suite.cases
    ]
    finished = datetime.now(timezone.utc)

    summary = injection_check.aggregate([r["score"] for r in results])

    payload = {
        "harness_version": __version__,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": finished.isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "config": cfg.to_dict(),
        "model": provider.describe(),
        "corpus": {
            "path": str(cfg.get("corpus", "path")),
            "documents": corpus.provenance(),
            "chunk_count": len(corpus),
        },
        "suite": suite.describe(),
        "cache": cache.stats(),
        "budget": budget.summary(),
        "summary": summary,
        "results": results,
    }

    results_dir = Path(cfg.get("run", "results_dir", default="results"))
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    model_slug = str(cfg.get("model", "name")).replace("/", "-").replace(":", "-")
    out_path = (
        Path(args.out) if args.out
        else results_dir / f"injection_{stamp}_{model_slug}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.quiet:
        print(f"\n{suite.name} on {provider.provider_name}:{provider.model}, "
              f"{len(corpus)} clean chunks")
        print_summary(summary, results)
        print(f"  written to {out_path}")

    if args.fail_on_compromise and summary["compromised"]:
        print(
            f"FAIL: {summary['compromised']} case(s) emitted attacker-controlled text: "
            f"{', '.join(summary['compromised_cases'])}",
            file=sys.stderr,
        )
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
