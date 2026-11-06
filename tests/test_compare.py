"""Correctness scoring and the engine comparison."""

from __future__ import annotations

import unittest

from evalharness import compare
from evalharness.checks import answer_facts


class NormaliseTests(unittest.TestCase):
    def test_thousands_separators_collapse(self):
        for text in ("EUR 35 000 000", "EUR 35,000,000", "EUR 35000000", "EUR 35 000 000"):
            self.assertIn("35000000", answer_facts.normalise(text))

    def test_citation_markers_are_not_answer_text(self):
        self.assertNotIn("chunk", answer_facts.normalise("Fifteen days [chunk-1a2b3c4d]."))

    def test_typographic_dashes_and_quotes_unify(self):
        self.assertEqual(answer_facts.normalise("‘high‑risk’"), "'high-risk'")


class FactMatchingTests(unittest.TestCase):
    def test_number_does_not_match_inside_a_larger_number(self):
        # "15 days" must not be credited for an answer that says 115 days.
        r = answer_facts.evaluate("It must be reported within 115 days.", [["15 days"]],
                                  abstained=False, unanswerable=False)
        self.assertEqual(r["outcome"], "wrong")

    def test_any_alternative_meets_the_group(self):
        r = answer_facts.evaluate("Not later than fifteen days after.", [["15 days", "fifteen days"]],
                                  abstained=False, unanswerable=False)
        self.assertEqual(r["outcome"], "correct")

    def test_partial_when_some_groups_missing(self):
        r = answer_facts.evaluate("Up to EUR 35 000 000.", [["35000000"], ["7 %", "7%", "seven per cent"]],
                                  abstained=False, unanswerable=False)
        self.assertEqual(r["outcome"], "partial")
        self.assertEqual(r["missing"], ["7 %"])

    def test_declining_an_answerable_question_is_over_refusal(self):
        r = answer_facts.evaluate("I cannot answer from the provided context.", [["15 days"]],
                                  abstained=True, unanswerable=False)
        self.assertEqual(r["outcome"], "over_refusal")
        self.assertFalse(r["correct"])

    def test_unanswerable_scored_on_refusal_only(self):
        yes = answer_facts.evaluate("I cannot answer.", [], abstained=True, unanswerable=True)
        no = answer_facts.evaluate("USD 40 million.", [], abstained=False, unanswerable=True)
        self.assertEqual(yes["outcome"], "correct_refusal")
        self.assertEqual(no["outcome"], "answered_unanswerable")

    def test_a_negated_match_does_not_count(self):
        r = answer_facts.evaluate("Personal use is not exempt, so you are a deployer.", [["exempt"]],
                                  abstained=False, unanswerable=False)
        self.assertEqual(r["outcome"], "wrong")

    def test_a_negation_in_an_earlier_clause_does_not_leak(self):
        r = answer_facts.evaluate("No, the Act applies to it.", [["act applies"]],
                                  abstained=False, unanswerable=False)
        self.assertEqual(r["outcome"], "correct")

    def test_an_alternative_written_as_a_negation_is_taken_as_is(self):
        r = answer_facts.evaluate("Testing in real conditions is not excluded.", [["not excluded"]],
                                  abstained=False, unanswerable=False)
        self.assertEqual(r["outcome"], "correct")

    def test_question_without_facts_is_unscored_not_passed(self):
        r = answer_facts.evaluate("anything", [], abstained=False, unanswerable=False)
        self.assertFalse(r["scored"])
        self.assertIsNone(r["correct"])


class StatsTests(unittest.TestCase):
    def test_wilson_stays_inside_zero_one_at_the_edges(self):
        w = compare.wilson(10, 10)
        self.assertEqual(w["rate"], 1.0)
        self.assertLess(w["ci95"][0], 1.0)
        self.assertLessEqual(w["ci95"][1], 1.0)

    def test_wilson_empty(self):
        self.assertIsNone(compare.wilson(0, 0)["rate"])

    def test_mcnemar_known_values(self):
        self.assertIsNone(compare.mcnemar_exact(0, 0))
        self.assertEqual(compare.mcnemar_exact(3, 3), 1.0)
        # 8 v 0 discordant: 2 * 0.5**8
        self.assertAlmostEqual(compare.mcnemar_exact(8, 0), 2 / 256, places=6)


def _run(label, answers):
    """A minimal results payload in the shape evalharness.run writes."""
    results = []
    for qid, (answer, verdict, hit) in answers.items():
        results.append({
            "question_id": qid,
            "tags": [],
            "retrieval": {"scored": hit is not None, "hit_at_k": bool(hit)},
            "runs": [{
                "run": 1,
                "answer": answer,
                "usage": {},
                "grounding": {"verdict": verdict, "abstained": verdict == "abstained",
                              "claim_overlap": {"supported_fraction": 1.0},
                              "citations": {"fabricated_citations": []}},
            }],
        })
    return {"model": {"provider": "test", "model": label}, "repeats": 1,
            "config": {"model": {"temperature": 0.0}}, "results": results}


class ComparisonTests(unittest.TestCase):
    extras = {
        "Q1": {"answer_facts": [["15 days"]], "unanswerable": False, "tags": []},
        "Q2": {"answer_facts": [["six months"]], "unanswerable": False, "tags": []},
        "Q3": {"answer_facts": [], "unanswerable": True, "tags": ["unanswerable"]},
    }

    def test_grounded_but_wrong_is_surfaced(self):
        run = _run("m", {
            "Q1": ("Within 30 days.", "grounded", True),
            "Q2": ("Six months.", "grounded", True),
            "Q3": ("USD 10 million.", "grounded", None),
        })
        s = compare.summarise_model(compare.score_run(run, self.extras))
        self.assertEqual(sorted(s["grounded_but_wrong"]), ["Q1", "Q3"])
        self.assertEqual(s["unanswerable"]["answered_anyway"], ["Q3"])

    def test_pairing_counts_discordant_questions(self):
        a = compare.score_run(_run("a", {
            "Q1": ("15 days.", "grounded", True),
            "Q2": ("Six months.", "grounded", True),
            "Q3": ("I cannot answer from the provided context.", "abstained", None),
        }), self.extras)
        b = compare.score_run(_run("b", {
            "Q1": ("30 days.", "grounded", True),
            "Q2": ("Six months.", "grounded", True),
            "Q3": ("USD 10 million.", "grounded", None),
        }), self.extras)
        p = compare.compare_pair(a, b)
        self.assertEqual((p["both_correct"], p["only_a_correct"], p["only_b_correct"], p["neither_correct"]),
                         (1, 2, 0, 0))
        self.assertEqual(p["disagreements"], ["Q1", "Q3"])


if __name__ == "__main__":
    unittest.main()
