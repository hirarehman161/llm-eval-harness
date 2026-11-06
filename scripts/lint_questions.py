"""Lint a question set against a corpus before any model is called.

    python scripts/lint_questions.py questions/aiact.v1.json --corpus corpus/text

For every question it reports whether each quoted answer phrase resolves to
one to three chunks (the same rule the harness applies at run time), and where
the first gold chunk ranks in BM25 retrieval. No network, no model.

Exit code 1 if any key is broken, so it can run in CI ahead of an evaluation.

The rank is printed so a question writer can see how hard a question is. It is
not a target. Rewording a question until the retriever finds its passage makes
the retrieval score describe the question writer rather than the system.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evalharness.config import Config  # noqa: E402
from evalharness.corpus import Corpus  # noqa: E402
from evalharness.questions import QuestionSet  # noqa: E402
from evalharness.retrieval import Retriever  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("questions")
    parser.add_argument("--corpus", default=None)
    parser.add_argument("--config", default=str(ROOT / "config.toml"))
    parser.add_argument("--depth", type=int, default=20, help="how far down the ranking to look")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    cfg = Config.load(Path(args.config))
    corpus_path = args.corpus or cfg.get("corpus", "path")
    corpus = Corpus.build(
        corpus_path,
        target_chars=cfg.get("corpus", "chunk_target_chars"),
        overlap_chars=cfg.get("corpus", "chunk_overlap_chars"),
        heading_patterns=cfg.get("corpus", "heading_patterns", default=[]),
    )
    qs = QuestionSet.load(args.questions)
    report = qs.resolve_against(corpus)
    retriever = Retriever(corpus, k1=cfg.get("retrieval", "bm25_k1"), b=cfg.get("retrieval", "bm25_b"))
    k = cfg.get("retrieval", "k")

    rows = []
    for q in qs.questions:
        hits = retriever.retrieve(q.question, k=args.depth)
        ranked = [h.chunk_id for h, _ in hits]
        gold = set(q.resolved_gold_ids)
        first = next((i + 1 for i, cid in enumerate(ranked) if cid in gold), None)
        rows.append({
            "id": q.id,
            "gold_chunks": len(gold),
            "first_gold_rank": first,
            "in_top_k": bool(first and first <= k),
            "problems": q.key_problems,
            "gold_headings": sorted({(corpus.get(c).heading or "")[:60] for c in gold if corpus.get(c)}),
        })

    if args.json:
        print(json.dumps({"chunks": len(corpus), "k": k, "key_report": report, "questions": rows}, indent=2))
    else:
        print(f"{qs.name}: {len(qs.questions)} questions, {len(corpus)} chunks, k={k}")
        for r in rows:
            rank = r["first_gold_rank"] if r["first_gold_rank"] else f">{args.depth}"
            flag = "BROKEN " if r["problems"] else ("no key " if not r["gold_chunks"] else "")
            print(f"  {r['id']:<10} {flag:<7} gold={r['gold_chunks']} rank={rank:<4} {'; '.join(r['gold_headings'])}")
            for p in r["problems"]:
                print(f"             - {p}")
        hit = sum(1 for r in rows if r["in_top_k"])
        keyed = sum(1 for r in rows if r["gold_chunks"])
        print(f"\n  gold chunk in top {k}: {hit}/{keyed} keyed questions")
    return 1 if report["broken_keys"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
