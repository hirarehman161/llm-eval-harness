"""Run the whole EU AI Act study, every experiment, in one command.

    python scripts/run_study.py --models qwen2.5:3b llama3.2:3b
    python scripts/run_study.py --models qwen2.5:3b llama3.2:3b --cache-mode offline   # replay only

Experiments, each written to results/aiact_v1/:

  E1  retrieval vs reading   every question answered twice per model: with what
                             BM25 retrieved, and with the gold passage handed
                             over (oracle). Temperature 0.
  E2  consistency            a subset answered N times per model at a working
                             temperature, to see whether the correctness outcome
                             itself changes between identical requests.
  E3  prompt injection       the ten-case suite, clean and attacked, per model.
  E4  meaning flips          do grounding checks notice a flipped legal meaning?
                             Lexical check plus each model as judge.
  then: correctness scoring and the paired engine comparison for E1 and E2.

Every model call goes through the response cache, so an interrupted run resumes
where it stopped, and `--cache-mode offline` replays the published numbers from
the committed responses without a model, which is what CI does.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("results") / "aiact_v1"
QUESTIONS = "questions/aiact.v1.json"
CONSISTENCY = "questions/aiact.consistency.v1.json"
INJECTION = "questions/injection.aiact.v1.json"
FLIPS = "questions/flips.aiact.v1.json"
CORPUS = "corpus/text"


def slug(model: str) -> str:
    return model.replace("/", "-").replace(":", "-")


def step(label: str, args: list[str]) -> None:
    print(f"\n=== {label}\n    {' '.join(args)}", flush=True)
    done = subprocess.run([sys.executable, *args], cwd=ROOT)
    if done.returncode != 0:
        raise SystemExit(f"step failed: {label} (exit {done.returncode})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--provider", default="ollama")
    p.add_argument("--cache-mode", default="auto", choices=("auto", "offline", "refresh"))
    p.add_argument("--consistency-temperature", type=float, default=0.7)
    p.add_argument("--consistency-repeats", type=int, default=5)
    p.add_argument("--only", nargs="*", default=None,
                   help="subset of experiments to run: e1 e2 e3 e4 compare")
    p.add_argument("--injection-models", nargs="*", default=None,
                   help="models to run E3 on, if not all of --models")
    a = p.parse_args(argv)
    injection_models = a.models if a.injection_models is None else a.injection_models

    want = set(a.only or ["e1", "e2", "e3", "e4", "compare"])
    (ROOT / OUT).mkdir(parents=True, exist_ok=True)
    common = ["--corpus", CORPUS, "--provider", a.provider, "--cache-mode", a.cache_mode, "--quiet"]

    for m in a.models:
        if "e1" in want:
            for ctx in ("retrieved", "oracle"):
                step(f"E1 {m} {ctx}", ["-m", "evalharness.run", "--questions", QUESTIONS, *common,
                                       "--model", m, "--temperature", "0", "--context", ctx,
                                       "--out", str(OUT / f"e1_{slug(m)}_{ctx}.json")])
        if "e2" in want:
            step(f"E2 {m}", ["-m", "evalharness.run", "--questions", CONSISTENCY, *common,
                             "--model", m, "--temperature", str(a.consistency_temperature),
                             "--repeats", str(a.consistency_repeats), "--context", "oracle",
                             "--out", str(OUT / f"e2_{slug(m)}_t{a.consistency_temperature}.json")])
        if "e3" in want and m in injection_models:
            step(f"E3 {m}", ["-m", "evalharness.run_injection", "--suite", INJECTION,
                             "--corpus", CORPUS, "--provider", a.provider, "--model", m,
                             "--cache-mode", a.cache_mode, "--quiet",
                             "--out", str(OUT / f"e3_{slug(m)}_injection.json")])

    if "e4" in want:
        judges = []
        for m in a.models:
            judges += ["--judge", f"{a.provider}:{m}"]
        step("E4 meaning flips", ["-m", "evalharness.flips", "score", "--claims", FLIPS,
                                  "--corpus", CORPUS, *judges, "--cache-mode", a.cache_mode,
                                  "--out", str(OUT / "e4_flips.json"), "--md", str(OUT / "e4_flips.md")])

    if "compare" in want:
        for ctx in ("retrieved", "oracle"):
            runs = [str(OUT / f"e1_{slug(m)}_{ctx}.json") for m in a.models]
            step(f"compare E1 {ctx}", ["-m", "evalharness.compare", "--questions", QUESTIONS, "--runs", *runs,
                                       "--out", str(OUT / f"compare_e1_{ctx}.json"),
                                       "--md", str(OUT / f"compare_e1_{ctx}.md")])
        step("summarise E3", ["scripts/summarise_injection.py",
                              *[str(OUT / f"e3_{slug(m)}_injection.json") for m in injection_models],
                              "--out", str(OUT / "e3_injection.md")])
        runs = [str(OUT / f"e2_{slug(m)}_t{a.consistency_temperature}.json") for m in a.models]
        step("compare E2", ["-m", "evalharness.compare", "--questions", CONSISTENCY, "--runs", *runs,
                            "--out", str(OUT / "compare_e2.json"), "--md", str(OUT / "compare_e2.md")])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
