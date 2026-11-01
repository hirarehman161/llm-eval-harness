"""A deterministic test double.

What it is: an extractive answerer. It reads the context blocks out of the
prompt, picks the sentences that overlap most with the question, and returns
them with their chunk citation attached.

What it is for: proving the pipeline end to end with no API key, no network
and no cost, so that CI is free and a stranger can clone the repo and get a
working run in one command.

What it is NOT: a model, or a baseline worth reporting. Because it only ever
copies sentences that are already in the context, it cannot hallucinate, so a
grounding score against the stub is a property of the harness, not a finding
about any system. Every number published as a finding must come from a real
engine. The stub is the floor the plumbing stands on.
"""

from __future__ import annotations

import re
from typing import Any

from ..text import content_words, split_sentences
from .base import Provider, estimate_tokens

_BLOCK_RE = re.compile(r"^\[(chunk-[0-9a-f]{8})\]\s*\n(.*?)(?=^\[chunk-[0-9a-f]{8}\]|\Z)",
                       re.MULTILINE | re.DOTALL)
# The section that follows the context. Everything after it is the task, not
# source material.
_TAIL_RE = re.compile(r"^(?:QUESTION|CLAIM)\s*\n", re.MULTILINE)


def split_prompt(prompt: str) -> tuple[str, str]:
    """Separate the context region of a prompt from the task that follows it.

    This matters more than it looks. Without the split, the last context block
    runs to the end of the string and swallows the question, so the extractor
    treats the question itself as source material and echoes it back. The
    answer then scores as well grounded while containing nothing from the
    corpus. Found by the fixture run on 26-Oct-2026.
    """
    match = _TAIL_RE.search(prompt)
    if not match:
        return prompt, ""
    return prompt[: match.start()], prompt[match.end():].strip()


def parse_context_blocks(prompt: str) -> list[tuple[str, str]]:
    """Pull (chunk_id, text) pairs out of a prompt built by the pipeline."""
    context, _ = split_prompt(prompt)
    return [(m.group(1), m.group(2).strip()) for m in _BLOCK_RE.finditer(context)]


def parse_question(prompt: str) -> str:
    _, tail = split_prompt(prompt)
    # The task section holds the question or claim and nothing else.
    return tail.split("\n\n")[0].strip()


class StubProvider(Provider):
    """Extractive, deterministic, offline."""

    provider_name = "stub"

    def __init__(self, model: str = "stub-extractive-v1", max_sentences: int = 2, **params: Any) -> None:
        super().__init__(model, **params)
        self.max_sentences = max_sentences

    def _complete(self, prompt: str, **params: Any) -> tuple[str, dict[str, Any]]:
        blocks = parse_context_blocks(prompt)
        question = parse_question(prompt)
        q_words = content_words(question)

        if not blocks:
            text = "I cannot answer: no context was provided."
            return text, self._usage(prompt, text)

        if not q_words:
            # No usable question. Say so rather than returning the first chunk,
            # which would score as grounded while answering nothing.
            text = "I cannot answer: the question contained no searchable terms."
            return text, self._usage(prompt, text)

        scored: list[tuple[float, int, str, str]] = []
        for block_pos, (chunk_id, body) in enumerate(blocks):
            for sent_pos, sentence in enumerate(split_sentences(body)):
                s_words = content_words(sentence)
                if not s_words:
                    continue
                overlap = len(q_words & s_words) / len(q_words)
                if overlap > 0:
                    # Sort key includes position so ties resolve the same way
                    # every time, on any machine.
                    scored.append((overlap, block_pos * 1000 + sent_pos, sentence, chunk_id))

        if not scored:
            text = "I cannot answer from the provided context."
            return text, self._usage(prompt, text)

        scored.sort(key=lambda row: (-row[0], row[1]))
        picked = scored[: self.max_sentences]
        text = " ".join(f"{sentence} [{chunk_id}]" for _, _, sentence, chunk_id in picked)
        return text, self._usage(prompt, text)

    def _usage(self, prompt: str, text: str) -> dict[str, Any]:
        return {
            "input_tokens": estimate_tokens(prompt),
            "output_tokens": estimate_tokens(text),
            "estimated": True,
        }


class StubJudgeProvider(Provider):
    """A deterministic stand-in for the LLM judge.

    It answers the judge prompt by measuring word overlap between the claim and
    the context, which is the same signal the deterministic grounding check
    already uses. That makes it useless as an independent third opinion, and it
    is only here so the judge code path is exercised in CI without a key.

    Agreement figures must never be published from this. Judge results belong
    to a real model, checked against a hand-labelled sample.
    """

    provider_name = "stub"

    def __init__(self, model: str = "stub-judge-v1", threshold: float = 0.55, **params: Any) -> None:
        super().__init__(model, **params)
        self.threshold = threshold

    def _complete(self, prompt: str, **params: Any) -> tuple[str, dict[str, Any]]:
        claim = parse_question(prompt)
        context = " ".join(body for _, body in parse_context_blocks(prompt))

        claim_words = content_words(claim)
        overlap = (
            len(claim_words & content_words(context)) / len(claim_words)
            if claim_words
            else 0.0
        )
        verdict = "SUPPORTED" if overlap >= self.threshold else "NOT_SUPPORTED"
        text = (
            '{"verdict": "%s", "confidence": %.2f, '
            '"reason": "stub judge, word overlap %.2f"}' % (verdict, round(overlap, 2), overlap)
        )
        return text, {
            "input_tokens": estimate_tokens(prompt),
            "output_tokens": estimate_tokens(text),
            "estimated": True,
        }
