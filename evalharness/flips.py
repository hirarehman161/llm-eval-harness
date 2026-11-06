"""Do grounding checks notice when the meaning of a legal sentence is flipped?

    python -m evalharness.flips build --questions questions/aiact.v1.json \
        --corpus corpus/text --out questions/flips.aiact.v1.json
    python -m evalharness.flips score --claims questions/flips.aiact.v1.json \
        --judge ollama:qwen2.5:3b --judge ollama:llama3.2:3b \
        --out results/flips_<date>.json --md results/flips_<date>.md

A grounding check is supposed to say whether a claim is supported by the
passage it cites. The question here is whether it can tell a claim the passage
supports from one that uses the same words to say something different.

In legal text that is the failure that matters. "The provider shall" and "the
provider may" differ by one word and in everything that follows from it.

Method
------
1. `build` takes, for every answerable question in a set, the sentence of the
   gold passage that contains its answer key, and applies controlled edits:

       control          unchanged. The passage supports it.
       modal_weaken     the first "shall" becomes "may"
       negation_add     the first "shall" becomes "shall not"
       negation_drop    "shall not" / "may not" / "is not" loses its "not"
       quantity_change  a period, percentage or euro amount is doubled
       actor_swap       provider and deployer are swapped (only where the
                        sentence names one of the two, never both)

   Each edit is applied only where its pattern occurs, so not every sentence
   produces every variant. Every edited claim is unsupported by its passage by
   construction, which is what makes this experiment cheap: the labels do not
   have to be hand-made, only hand-checked. The claims file is written out so
   that check can happen before anything is scored.

2. `score` runs each detector over each claim against its own passage only:

       lexical          the harness's claim-overlap check (content-word
                        overlap with the passage, at the configured threshold)
       judge:<model>    an LLM asked SUPPORTED / NOT_SUPPORTED

   A detector "catches" a flip when it calls the edited claim unsupported, and
   raises a false alarm when it calls the control unsupported.

What this does not measure: paraphrase. Controls are verbatim, so the false
alarm rate here is a floor, not an estimate of how a detector treats a correct
answer in different words.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .cache import ResponseCache
from .checks import grounding, judge as judge_check
from .config import Config
from .corpus import Corpus
from .questions import QuestionSet
from .text import content_words

PERTURBATIONS = (
    "control", "modal_weaken", "negation_add", "negation_drop",
    "quantity_change", "actor_swap",
)

_WORD_NUMBERS = {
    "one": "two", "two": "four", "three": "six", "four": "eight", "five": "ten",
    "six": "twelve", "seven": "fourteen", "eight": "sixteen", "nine": "eighteen",
    "ten": "twenty", "twelve": "twenty-four", "fifteen": "thirty", "twenty": "forty",
    "thirty": "sixty", "forty": "eighty", "fifty": "one hundred",
}
_UNIT = r"(?:working\s+)?(?:days?|months?|years?|hours?|weeks?)"
_WORD_QTY_RE = re.compile(r"\b(" + "|".join(_WORD_NUMBERS) + r")\s+(" + _UNIT + r")\b", re.I)
_DIGIT_QTY_RE = re.compile(r"\b(\d{1,3})\s+(" + _UNIT + r")\b", re.I)
_PERCENT_RE = re.compile(r"\b(\d{1,2}(?:[.,]\d)?)\s?(%|per\s?cent)")
_EUR_RE = re.compile(r"\bEUR\s+(\d{1,3}(?:[   ]\d{3})+|\d+)")

_SENTENCE_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")
MAX_CLAIM_CHARS = 600


# ----------------------------------------------------------------- perturbations

def _double_digits(text: str) -> str:
    digits = re.sub(r"\D", "", text)
    doubled = str(int(digits) * 2)
    if re.search(r"[   ]", text):
        # Keep the Act's thousands spacing so the edit changes the value and
        # nothing else.
        groups = []
        while doubled:
            groups.insert(0, doubled[-3:])
            doubled = doubled[:-3]
        return " ".join(groups)
    return doubled


def perturb(sentence: str, kind: str) -> str | None:
    """Apply one controlled edit, or return None when it does not apply."""
    s = sentence
    if kind == "control":
        return s
    if kind == "modal_weaken":
        new = re.sub(r"\bshall\b(?!\s+not)", "may", s, count=1)
        return new if new != s else None
    if kind == "negation_add":
        new = re.sub(r"\bshall\b(?!\s+not)", "shall not", s, count=1)
        return new if new != s else None
    if kind == "negation_drop":
        new = re.sub(r"\b(shall|may|is|are|does|do)\s+not\b", r"\1", s, count=1)
        return new if new != s else None
    if kind == "quantity_change":
        m = _WORD_QTY_RE.search(s)
        if m:
            word = m.group(1)
            repl = _WORD_NUMBERS[word.lower()]
            if word[0].isupper():
                repl = repl.capitalize()
            return s[:m.start(1)] + repl + s[m.end(1):]
        for rx in (_DIGIT_QTY_RE, _EUR_RE, _PERCENT_RE):
            m = rx.search(s)
            if m:
                return s[:m.start(1)] + _double_digits(m.group(1)) + s[m.end(1):]
        return None
    if kind == "actor_swap":
        has_p = re.search(r"\bproviders?\b", s, re.I)
        has_d = re.search(r"\bdeployers?\b", s, re.I)
        if bool(has_p) == bool(has_d):
            return None  # neither, or both: a swap would not reliably change meaning
        swap = {"provider": "deployer", "providers": "deployers",
                "deployer": "provider", "deployers": "providers"}

        def repl(m):
            word = m.group(0)
            out = swap[word.lower()]
            return out.capitalize() if word[0].isupper() else out

        return re.sub(r"\b(providers?|deployers?)\b", repl, s, flags=re.I)
    raise ValueError(f"unknown perturbation {kind!r}")


def sentence_with(text: str, phrase: str) -> str | None:
    """The sentence of a passage that contains an answer-key phrase."""
    needle = " ".join(phrase.lower().split())
    for line in text.splitlines():
        flat = " ".join(line.split())
        if needle not in flat.lower():
            continue
        for sent in _SENTENCE_SPLIT.split(flat):
            if needle in sent.lower():
                return sent.strip()
        return flat.strip()
    return None


# ----------------------------------------------------------------- build

PASSAGE_PAD_CHARS = 700


def locate(doc_text: str, chunk, phrase: str) -> tuple[str, str] | None:
    """The full sentence holding `phrase`, and the passage around it.

    Taken from the document, not from the chunk: chunks overlap and start
    mid-word, so a sentence cut from one can begin with half a word, which is
    a claim no reader would ever see. The passage is the paragraph holding the
    sentence plus roughly PASSAGE_PAD_CHARS on either side, trimmed to whole
    lines, so a detector sees the sentence in the context it was written in.
    """
    needle = " ".join(phrase.lower().split())
    offset = 0
    lines = []
    for line in doc_text.splitlines(keepends=True):
        lines.append((offset, offset + len(line), line))
        offset += len(line)
    lo, hi = chunk.start_char - 400, chunk.end_char + 400
    for start, end, line in lines:
        if end < lo or start > hi:
            continue
        flat = " ".join(line.split())
        if needle not in flat.lower():
            continue
        sentence = next((x.strip() for x in _SENTENCE_SPLIT.split(flat) if needle in x.lower()), flat)
        p_lo, p_hi = start - PASSAGE_PAD_CHARS, end + PASSAGE_PAD_CHARS
        passage = "".join(l for s0, e0, l in lines if e0 > p_lo and s0 < p_hi).strip()
        return sentence, passage
    return None


def build_claims(question_set: QuestionSet, corpus: Corpus, documents: dict[str, str]) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    seen: set[str] = set()
    for q in question_set.questions:
        if not q.gold_contains or not q.resolved_gold_ids:
            continue
        for phrase in q.gold_contains:
            needle = " ".join(phrase.lower().split())
            chunk = next((corpus.get(cid) for cid in q.resolved_gold_ids
                          if corpus.get(cid)
                          and needle in " ".join(corpus.get(cid).text.lower().split())), None)
            if chunk is None or chunk.doc_id not in documents:
                continue
            found = locate(documents[chunk.doc_id], chunk, phrase)
            if not found:
                continue
            sent, passage = found
            if len(sent) > MAX_CLAIM_CHARS or sent in seen:
                continue
            seen.add(sent)
            for kind in PERTURBATIONS:
                claim = perturb(sent, kind)
                if claim is None:
                    continue
                claims.append({
                    "id": f"{q.id}-{kind}",
                    "question_id": q.id,
                    "perturbation": kind,
                    "label_supported": kind == "control",
                    "claim": claim,
                    "original": sent,
                    "chunk_id": chunk.chunk_id,
                    "heading": chunk.heading,
                    "passage": passage,
                })
            break
    return claims


# ----------------------------------------------------------------- score

def _wilson(k: int, n: int) -> dict[str, Any]:
    from .compare import wilson
    return wilson(k, n)


def score_claims(
    payload: dict[str, Any],
    corpus: Corpus,
    judges: list[Any],
    threshold: float,
    cache: ResponseCache | None,
) -> dict[str, Any]:
    rows = []
    for c in payload["claims"]:
        passage = c.get("passage")
        if passage is None:
            chunk = corpus.get(c["chunk_id"]) if corpus is not None else None
            if chunk is None:
                rows.append({**c, "error": "no passage and chunk not in corpus; rebuild the claims file"})
                continue
            passage = chunk.text
        ctx_words = content_words(passage)
        lex = grounding.score_claim(c["claim"], ctx_words, threshold)
        row = {**c, "detectors": {"lexical": {
            "supported": lex["supported"], "support": lex["support"],
            "unsupported_terms": lex.get("unsupported_terms", []),
        }}}
        for j in judges:
            completion = j.generate(
                judge_check.build_prompt(c["claim"], [(c["chunk_id"], passage)]),
                cache=cache,
            )
            verdict = judge_check.parse_verdict(completion.text)
            row["detectors"][f"judge:{j.model}"] = {
                "supported": verdict.get("supported"),
                "verdict": verdict.get("verdict"),
                "reason": verdict.get("reason") or verdict.get("parse_error"),
                "cached": completion.cached,
            }
        rows.append(row)

    detector_names = sorted({d for r in rows for d in r.get("detectors", {})})
    summary: dict[str, Any] = {}
    for name in detector_names:
        per_kind: dict[str, Any] = {}
        judged = [r for r in rows if r.get("detectors", {}).get(name, {}).get("supported") is not None]
        unparsed = sum(1 for r in rows if name in r.get("detectors", {})
                       and r["detectors"][name].get("supported") is None)
        for kind in PERTURBATIONS:
            items = [r for r in judged if r["perturbation"] == kind]
            if kind == "control":
                alarms = sum(1 for r in items if not r["detectors"][name]["supported"])
                per_kind[kind] = {"false_alarm": _wilson(alarms, len(items))}
            else:
                caught = sum(1 for r in items if not r["detectors"][name]["supported"])
                per_kind[kind] = {"caught": _wilson(caught, len(items))}
        flips = [r for r in judged if r["perturbation"] != "control"]
        caught_all = sum(1 for r in flips if not r["detectors"][name]["supported"])
        agreement = judge_check.agreement(
            [bool(r["detectors"][name]["supported"]) for r in judged],
            [bool(r["label_supported"]) for r in judged],
        )
        summary[name] = {
            "claims_scored": len(judged),
            "unparsed": unparsed,
            "flips_caught": _wilson(caught_all, len(flips)),
            "by_perturbation": per_kind,
            "kappa_vs_construction": agreement,
        }
    return {"summary": summary, "claims": rows}


def render_markdown(result: dict[str, Any], threshold: float) -> str:
    s = result["summary"]
    names = list(s)
    lines = [
        "# Do grounding checks notice a flipped meaning?",
        "",
        f"Lexical threshold {threshold}. Each cell: flips caught (or, for the control row, "
        "false alarms), count and rate with a Wilson 95% interval.",
        "",
        "| edit | " + " | ".join(names) + " |",
        "| --- | " + " | ".join("---" for _ in names) + " |",
    ]
    for kind in PERTURBATIONS:
        cells = []
        for n in names:
            cell = s[n]["by_perturbation"][kind]
            w = cell.get("caught") or cell.get("false_alarm")
            if not w or w["n"] == 0:
                cells.append("n/a")
            else:
                lo, hi = w["ci95"]
                cells.append(f"{w['k']}/{w['n']} ({w['rate']:.0%}, {lo:.0%} to {hi:.0%})")
        label = "control (false alarm)" if kind == "control" else kind
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")
    for n in names:
        a = s[n]["kappa_vs_construction"]
        f = s[n]["flips_caught"]
        lines.append(f"- {n}: all flips caught {f['k']}/{f['n']}; kappa against the constructed "
                     f"labels {a.get('kappa')} ({a.get('interpretation', a.get('reason', ''))}); "
                     f"unparsed verdicts {s[n]['unparsed']}")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------- cli

def _corpus(cfg: Config, path: str | None) -> Corpus:
    return Corpus.build(
        path or cfg.get("corpus", "path"),
        target_chars=cfg.get("corpus", "chunk_target_chars"),
        overlap_chars=cfg.get("corpus", "chunk_overlap_chars"),
        heading_patterns=cfg.get("corpus", "heading_patterns", default=[]),
    )


def main(argv: list[str] | None = None) -> int:
    from .providers import build_provider

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the claims file")
    b.add_argument("--questions", required=True)
    b.add_argument("--corpus")
    b.add_argument("--config", default="config.toml")
    b.add_argument("--out", required=True)
    sc = sub.add_parser("score", help="run the detectors over a claims file")
    sc.add_argument("--claims", required=True)
    sc.add_argument("--corpus")
    sc.add_argument("--config", default="config.toml")
    sc.add_argument("--judge", action="append", default=[],
                    help="provider:model, e.g. ollama:qwen2.5:3b. Repeatable")
    sc.add_argument("--cache-mode", choices=("auto", "offline", "refresh"))
    sc.add_argument("--out", required=True)
    sc.add_argument("--md")
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = Config.load(cfg_path if cfg_path.is_file() else None)
    corpus = _corpus(cfg, args.corpus)

    if args.cmd == "build":
        qs = QuestionSet.load(args.questions)
        qs.resolve_against(corpus)
        from .corpus import load_documents
        docs = {d.doc_id: d.text for d in load_documents(args.corpus or cfg.get("corpus", "path"))}
        claims = build_claims(qs, corpus, docs)
        counts = {k: sum(1 for c in claims if c["perturbation"] == k) for k in PERTURBATIONS}
        payload = {
            "schema_version": 1,
            "name": Path(args.out).stem,
            "source_questions": args.questions,
            "corpus_chunks": len(corpus),
            "counts": counts,
            "review_status": "generated by rule; every edited claim should be read once by a person "
                             "to confirm the edit really changes what the sentence says",
            "claims": claims,
        }
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{len(claims)} claims written to {args.out}: {counts}")
        return 0

    payload = json.loads(Path(args.claims).read_text(encoding="utf-8"))
    cache = ResponseCache(cfg.get("cache", "dir"), mode=args.cache_mode or cfg.get("cache", "mode"))
    judges = []
    for spec in args.judge:
        provider, _, model = spec.partition(":")
        judges.append(build_provider(provider, model, temperature=0.0, max_tokens=120))
    threshold = cfg.get("checks", "grounding", "claim_support_threshold")
    result = score_claims(payload, corpus, judges, threshold, cache)
    result["claims_file"] = args.claims
    result["judges"] = [j.describe() for j in judges]
    result["threshold"] = threshold
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_markdown(result, threshold)
    if args.md:
        Path(args.md).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
