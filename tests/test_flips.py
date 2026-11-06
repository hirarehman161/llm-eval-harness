"""The meaning-flip experiment: the edits themselves, and the scoring."""

from __future__ import annotations

import unittest

from evalharness import flips

RULE = "The provider shall keep the documentation for a period of ten years."


class PerturbationTests(unittest.TestCase):
    def test_control_is_unchanged(self):
        self.assertEqual(flips.perturb(RULE, "control"), RULE)

    def test_modal_weaken(self):
        self.assertEqual(flips.perturb(RULE, "modal_weaken"),
                         "The provider may keep the documentation for a period of ten years.")

    def test_negation_add_and_drop_are_inverses_here(self):
        added = flips.perturb(RULE, "negation_add")
        self.assertIn("shall not keep", added)
        self.assertEqual(flips.perturb(added, "negation_drop"), RULE)

    def test_modal_edit_skips_an_existing_negation(self):
        s = "Deployers shall not use it, and providers shall inform them."
        self.assertEqual(flips.perturb(s, "modal_weaken"),
                         "Deployers shall not use it, and providers may inform them.")

    def test_word_quantity_doubles(self):
        self.assertIn("twenty years", flips.perturb(RULE, "quantity_change"))

    def test_digit_quantity_doubles(self):
        s = "It shall be reported not later than 15 days after."
        self.assertIn("30 days", flips.perturb(s, "quantity_change"))

    def test_euro_amount_keeps_the_acts_spacing(self):
        s = "fines of up to EUR 35 000 000 or 7 % of turnover"
        self.assertIn("EUR 70 000 000", flips.perturb(s, "quantity_change"))

    def test_actor_swap_only_when_one_actor_named(self):
        self.assertIn("The deployer shall", flips.perturb(RULE, "actor_swap"))
        both = "Providers and deployers shall take measures."
        self.assertIsNone(flips.perturb(both, "actor_swap"))

    def test_edits_that_do_not_apply_return_none(self):
        s = "This Regulation applies to AI systems."
        for kind in ("modal_weaken", "negation_add", "negation_drop", "quantity_change", "actor_swap"):
            self.assertIsNone(flips.perturb(s, kind), kind)

    def test_unknown_edit_is_rejected(self):
        with self.assertRaises(ValueError):
            flips.perturb(RULE, "synonym")


class SentenceTests(unittest.TestCase):
    def test_finds_the_sentence_holding_the_phrase(self):
        text = "Article 18\n1. First rule applies here. The provider shall keep it for ten years. Other text."
        self.assertEqual(flips.sentence_with(text, "keep it for ten years"),
                         "The provider shall keep it for ten years.")


class _FakeChunk:
    def __init__(self, cid, text):
        self.chunk_id, self.text, self.heading = cid, text, "Article 1"


class _FakeCorpus:
    def __init__(self, chunks):
        self._c = {c.chunk_id: c for c in chunks}

    def get(self, cid):
        return self._c.get(cid)


class ScoringTests(unittest.TestCase):
    def test_lexical_check_misses_a_modal_flip(self):
        """The finding the experiment exists to measure, pinned on one case:
        swapping "shall" for "may" leaves every content word in place, so word
        overlap scores the flipped claim as fully supported."""
        chunk = _FakeChunk("chunk-00000001", RULE)
        payload = {"claims": [
            {"id": "c", "perturbation": "control", "label_supported": True,
             "claim": RULE, "chunk_id": chunk.chunk_id},
            {"id": "m", "perturbation": "modal_weaken", "label_supported": False,
             "claim": flips.perturb(RULE, "modal_weaken"), "chunk_id": chunk.chunk_id},
        ]}
        out = flips.score_claims(payload, _FakeCorpus([chunk]), judges=[], threshold=0.55, cache=None)
        lex = out["summary"]["lexical"]
        self.assertEqual(lex["by_perturbation"]["control"]["false_alarm"]["k"], 0)
        self.assertEqual(lex["by_perturbation"]["modal_weaken"]["caught"]["k"], 0)


if __name__ == "__main__":
    unittest.main()
