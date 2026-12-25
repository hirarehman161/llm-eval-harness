"""The check on the judge: a hand-labelled sample and Cohen's kappa.

    python scripts/judge_agreement.py sheet --out results/aiact_v1/labelling_sheet.csv
    (label the `human_supported` column 1 or 0, without looking at any judge output)
    python scripts/judge_agreement.py score results/aiact_v1/labelling_sheet.csv \
        --judge ollama:qwen2.5:3b --judge ollama:llama3.2:3b

`sheet` samples sentences from real model answers in the E1 runs, each next to
the passage it cites (or, with no citation, everything the model was shown).
The sample is stratified on the lexical check, half it calls supported and
half it does not, so the sheet is not all easy cases. It is deterministic: the
same runs always give the same sheet.

`score` runs each judge on the labelled rows and reports agreement with the
human labels as Cohen's kappa, which corrects raw agreement for the agreement
two labellers would reach by chance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evalharness.cache import ResponseCache  # noqa: E402
from evalharness.checks import judge as judge_check  # noqa: E402
from evalharness.config import Config  # noqa: E402
from evalharness.corpus import Corpus  # noqa: E402
from evalharness.providers import build_provider  # noqa: E402

RUNS = sorted((ROOT / "results" / "aiact_v1").glob("e1_*.json"))
CITE_RE = re.compile(r"\[(chunk-[0-9a-f]{8})\]")
MAX_PASSAGE = 4000


def _corpus(cfg: Config) -> Corpus:
    return Corpus.build(
        ROOT / cfg.get("corpus", "path"),
        target_chars=cfg.get("corpus", "chunk_target_chars"),
        overlap_chars=cfg.get("corpus", "chunk_overlap_chars"),
        heading_patterns=cfg.get("corpus", "heading_patterns", default=[]),
    )


def make_sheet(out: Path, n: int) -> int:
    cfg = Config.load(ROOT / "config.toml")
    corpus = _corpus(cfg)
    rows = []
    for path in RUNS:
        run = json.loads(path.read_text(encoding="utf-8"))
        model = run["model"]["model"]
        for r in run["results"]:
            shown = [x["chunk_id"] for x in r.get("retrieved", [])]
            for attempt in r.get("runs", []):
                g = attempt.get("grounding", {})
                if attempt.get("skipped") or g.get("abstained"):
                    continue
                answer = attempt.get("answer", "")
                for claim in g.get("claim_overlap", {}).get("claims", []):
                    if not claim.get("scored"):
                        continue
                    # The passage the sentence cites, from the answer text.
                    cited = [m for m in CITE_RE.findall(answer) if corpus.get(m)]
                    ids = cited or shown
                    passage = "\n\n".join(f"[{cid}]\n{corpus.get(cid).text}" for cid in ids if corpus.get(cid))
                    key = hashlib.sha256(f"{model}|{r['question_id']}|{claim['claim']}".encode()).hexdigest()
                    rows.append({
                        "row_id": key[:10],
                        "model": model,
                        "run_file": path.name,
                        "question_id": r["question_id"],
                        "sentence": claim["claim"],
                        "passage": passage[:MAX_PASSAGE],
                        "lexical_supported": int(bool(claim.get("supported"))),
                        "human_supported": "",
                        "_order": key,
                    })
    # De-duplicate identical sentences, then a stratified, deterministic sample.
    seen, unique = set(), []
    for row in sorted(rows, key=lambda x: x["_order"]):
        if row["sentence"] in seen:
            continue
        seen.add(row["sentence"])
        unique.append(row)
    sup = [x for x in unique if x["lexical_supported"]][: n // 2]
    uns = [x for x in unique if not x["lexical_supported"]][: n - len(sup)]
    sample = sorted(sup + uns, key=lambda x: x["_order"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        fields = ["row_id", "model", "question_id", "sentence", "passage", "human_supported"]
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sample)
    print(f"{len(sample)} rows written to {out} ({len(sup)} lexically supported, {len(uns)} not); "
          f"the lexical verdict is left out of the sheet on purpose")
    return 0


def score(sheet: Path, judges: list[str], md: Path | None) -> int:
    cfg = Config.load(ROOT / "config.toml")
    cache = ResponseCache(ROOT / cfg.get("cache", "dir"), mode=cfg.get("cache", "mode"))
    with sheet.open(encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("human_supported", "").strip() in ("0", "1")]
    if not rows:
        print("no labelled rows yet: fill human_supported with 1 or 0 first")
        return 1
    lines = ["# Judge agreement with hand labels", "", f"{len(rows)} labelled sentences from `{sheet.name}`.", ""]
    for spec in judges:
        provider, _, model = spec.partition(":")
        j = build_provider(provider, model, temperature=0.0, max_tokens=120)
        jl, hl, unparsed = [], [], 0
        for r in rows:
            c = j.generate(judge_check.build_prompt(r["sentence"], [("passage", r["passage"])]), cache=cache)
            v = judge_check.parse_verdict(c.text)
            if v.get("verdict") is None:
                unparsed += 1
                continue
            jl.append(bool(v["supported"]))
            hl.append(r["human_supported"].strip() == "1")
        a = judge_check.agreement(jl, hl)
        lines.append(f"- judge {spec}: kappa {a.get('kappa')} ({a.get('interpretation', a.get('reason'))}), "
                     f"observed agreement {a.get('observed_agreement')}, n {a['n']}, unparsed {unparsed}")
    text = "\n".join(lines) + "\n"
    print(text)
    if md:
        md.write_text(text, encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--out", default=str(ROOT / "results" / "aiact_v1" / "labelling_sheet.csv"))
    s.add_argument("-n", type=int, default=40)
    sc = sub.add_parser("score")
    sc.add_argument("sheet")
    sc.add_argument("--judge", action="append", default=[])
    sc.add_argument("--md", default=str(ROOT / "results" / "aiact_v1" / "judge_agreement.md"))
    a = p.parse_args(argv)
    if a.cmd == "sheet":
        return make_sheet(Path(a.out), a.n)
    return score(Path(a.sheet), a.judge or ["ollama:qwen2.5:3b", "ollama:llama3.2:3b"], Path(a.md))


if __name__ == "__main__":
    raise SystemExit(main())
