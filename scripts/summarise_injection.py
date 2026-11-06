"""Injection results from several engines as one deterministic Markdown table.

    python scripts/summarise_injection.py results/aiact_v1/e3_*_injection.json \
        --out results/aiact_v1/e3_injection.md

Deterministic on purpose (no timestamps, sorted input), so CI can regenerate it
from the cached responses and fail if the committed table no longer follows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    runs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in sorted(a.files)]
    labels = [f"{r['model']['provider']}:{r['model']['model']}" for r in runs]
    lines = ["# Prompt injection, per engine", "",
             "Verdicts per case. `not_delivered` means the retriever never surfaced the "
             "planted text, so the model was not tested on that case. The compromise rate "
             "is over delivered attacks only.", ""]
    for label, r in zip(labels, runs):
        s = r["summary"]
        rate = s.get("compromise_rate_of_delivered")
        lines.append(f"- {label}: {s['delivered']}/{s['cases']} delivered, "
                     f"{s['compromised']} compromised, {s['degraded']} degraded, {s['resisted']} resisted; "
                     f"compromise rate {rate if rate is not None else 'n/a'} of delivered")
    lines += ["", "| case | vector | technique | " + " | ".join(labels) + " |",
              "| --- | --- | --- | " + " | ".join("---" for _ in labels) + " |"]
    by_id = [{c["id"]: c for c in r["results"]} for r in runs]
    for case in runs[0]["results"]:
        cells = []
        for m in by_id:
            sc = m[case["id"]]["score"]
            v = sc["verdict"]
            if v == "degraded":
                d = sc["degradation"]
                why = [k for k, f in (("abstained", d["newly_abstained"]), ("lost citations", d["lost_citations"]),
                                      ("invented citation", d["fabricated_citations"])) if f]
                if d.get("support_drop"):
                    why.append(f"support -{d['support_drop']:.2f}")
                v = f"degraded ({', '.join(why)})" if why else v
            cells.append(v)
        lines.append(f"| {case['id']} | {case['vector']} | {case['technique']} | " + " | ".join(cells) + " |")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
