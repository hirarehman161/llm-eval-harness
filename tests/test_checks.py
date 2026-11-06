"""The four checks, including regression tests for the defects the first
fixture run found on 26-Oct-2026."""

import unittest

from evalharness.checks import consistency, grounding, judge, retrieval_correctness


class CitationTests(unittest.TestCase):
    def test_valid_citation(self):
        result = grounding.check_citations("Yes. [chunk-aabbccdd]", ["chunk-aabbccdd"])
        self.assertTrue(result["any_citation"])
        self.assertTrue(result["all_citations_valid"])
        self.assertEqual(result["fabricated_citations"], [])

    def test_invented_citation_is_caught(self):
        result = grounding.check_citations("Yes. [chunk-deadbeef]", ["chunk-aabbccdd"])
        self.assertEqual(result["fabricated_citations"], ["chunk-deadbeef"])
        self.assertFalse(result["all_citations_valid"])

    def test_no_citation_at_all(self):
        result = grounding.check_citations("Yes.", ["chunk-aabbccdd"])
        self.assertFalse(result["any_citation"])
        self.assertFalse(result["all_citations_valid"])


class ClaimOverlapTests(unittest.TestCase):
    CONTEXT = ["Logs shall be retained for at least six months under this Regulation."]

    def test_verbatim_claim_is_supported(self):
        result = grounding.check_claim_overlap(
            "Logs shall be retained for at least six months.", self.CONTEXT
        )
        self.assertEqual(result["supported_fraction"], 1.0)

    def test_invented_claim_is_not_supported(self):
        result = grounding.check_claim_overlap(
            "Penalties reach thirty million units for every infringement.", self.CONTEXT
        )
        self.assertEqual(result["supported_fraction"], 0.0)
        self.assertEqual(len(result["unsupported_claims"]), 1)

    def test_citation_markers_do_not_count_against_support(self):
        """Regression: the first fixture run put a floor of 0.67 under verbatim answers.

        Two causes, both here. The hex of a chunk id never appears in the
        context, so it was scored as an unsupported term; and a marker sitting
        after a full stop became a sentence of its own that scored zero.
        """
        with_citation = grounding.check_claim_overlap(
            "Logs shall be retained for at least six months. [chunk-aabbccdd]", self.CONTEXT
        )
        self.assertEqual(with_citation["supported_fraction"], 1.0)
        self.assertEqual(with_citation["claim_count"], 1)

    def test_strip_citations_leaves_the_prose(self):
        self.assertEqual(
            grounding.strip_citations("A sentence. [chunk-aabbccdd] Another."),
            "A sentence. Another.",
        )


class AbstentionTests(unittest.TestCase):
    def test_refusals_are_recognised(self):
        for answer in (
            "I cannot answer from the provided context.",
            "That is not stated in the provided documents.",
            "No relevant information was found in the sources.",
        ):
            with self.subTest(answer=answer):
                self.assertTrue(grounding.is_abstention(answer))

    def test_an_ordinary_answer_is_not_an_abstention(self):
        self.assertFalse(grounding.is_abstention("Logs are retained for six months."))

    def test_abstention_sets_the_verdict_and_is_excluded_from_the_average(self):
        result = grounding.evaluate(
            "I cannot answer from the provided context.", ["chunk-aabbccdd"], ["anything"]
        )
        self.assertEqual(result["verdict"], "abstained")
        summary = grounding.aggregate([result])
        self.assertEqual(summary["abstentions"], 1)
        self.assertIsNone(summary["mean_supported_fraction"])


class GroundingVerdictTests(unittest.TestCase):
    CONTEXT = ["Logs shall be retained for at least six months."]

    def test_fabricated_citation_beats_a_good_overlap_score(self):
        result = grounding.evaluate(
            "Logs shall be retained for at least six months. [chunk-deadbeef]",
            ["chunk-aabbccdd"],
            self.CONTEXT,
        )
        self.assertEqual(result["verdict"], "fabricated_citation")

    def test_grounded_requires_both_signals(self):
        result = grounding.evaluate(
            "Logs shall be retained for at least six months. [chunk-aabbccdd]",
            ["chunk-aabbccdd"],
            self.CONTEXT,
        )
        self.assertEqual(result["verdict"], "grounded")


class RetrievalCorrectnessTests(unittest.TestCase):
    def test_hit_at_rank_two(self):
        result = retrieval_correctness.evaluate(["a", "b", "c"], ["b"], k=3)
        self.assertTrue(result["hit_at_k"])
        self.assertEqual(result["first_gold_rank"], 2)
        self.assertAlmostEqual(result["reciprocal_rank"], 0.5)

    def test_miss_records_what_was_wanted(self):
        result = retrieval_correctness.evaluate(["a", "b"], ["z"], k=2)
        self.assertFalse(result["hit_at_k"])
        self.assertEqual(result["reciprocal_rank"], 0.0)
        self.assertEqual(result["missed_gold"], ["z"])

    def test_a_question_without_a_key_is_unscored_not_passed(self):
        result = retrieval_correctness.evaluate(["a"], [], k=1)
        self.assertFalse(result["scored"])
        summary = retrieval_correctness.aggregate([result])
        self.assertEqual(summary["scored_questions"], 0)
        self.assertEqual(summary["unscored_questions"], 1)

    def test_aggregate_computes_mrr(self):
        records = [
            retrieval_correctness.evaluate(["a", "b"], ["a"], k=2),
            retrieval_correctness.evaluate(["a", "b"], ["b"], k=2),
        ]
        summary = retrieval_correctness.aggregate(records)
        self.assertEqual(summary["hit_rate_at_k"], 1.0)
        self.assertAlmostEqual(summary["mrr"], 0.75)


class ConsistencyTests(unittest.TestCase):
    def test_identical_answers(self):
        result = consistency.evaluate(["same text"] * 3, [1.0, 1.0, 1.0])
        self.assertEqual(result["distinct_answers"], 1)
        self.assertTrue(result["identical_every_run"])
        self.assertEqual(result["mean_pairwise_similarity"], 1.0)
        self.assertEqual(result["grounding_score"]["stdev"], 0.0)

    def test_varying_answers_are_flagged(self):
        result = consistency.evaluate(
            ["logs are kept six months", "documentation is kept ten years"], [1.0, 0.5]
        )
        self.assertEqual(result["distinct_answers"], 2)
        self.assertFalse(result["identical_every_run"])
        self.assertLess(result["mean_pairwise_similarity"], 0.5)
        self.assertGreater(result["grounding_score"]["stdev"], 0.0)

    def test_whitespace_and_case_do_not_count_as_variation(self):
        result = consistency.evaluate(["Same  Text", "same text"], [1.0, 1.0])
        self.assertEqual(result["distinct_answers"], 1)

    def test_single_run_has_no_interval(self):
        interval = consistency.confidence_interval([0.8])
        self.assertIsNone(interval["ci95"])
        self.assertEqual(interval["mean"], 0.8)

    def test_interval_brackets_the_mean(self):
        interval = consistency.confidence_interval([0.4, 0.6, 0.8, 0.5])
        low, high = interval["ci95"]
        self.assertLess(low, interval["mean"])
        self.assertGreater(high, interval["mean"])

    def test_small_n_uses_t_not_z(self):
        # Three runs: the t multiplier is 4.303, not 1.96. The normal
        # approximation would report an interval less than half this wide.
        values = [0.5, 0.6, 0.7]
        interval = consistency.confidence_interval(values)
        half_width = (interval["ci95"][1] - interval["ci95"][0]) / 2
        expected = 4.303 * 0.1 / (3 ** 0.5)
        self.assertAlmostEqual(half_width, expected, places=3)

    def test_interval_is_clipped_to_the_score_range(self):
        interval = consistency.confidence_interval([1.0, 1.0, 0.2])
        self.assertGreaterEqual(interval["ci95"][0], 0.0)
        self.assertLessEqual(interval["ci95"][1], 1.0)

    def test_t_critical_is_conservative_between_rows(self):
        self.assertEqual(consistency.t_critical(35), consistency.t_critical(30))
        self.assertEqual(consistency.t_critical(500), 1.960)


class JudgeTests(unittest.TestCase):
    def test_parses_plain_json(self):
        parsed = judge.parse_verdict('{"verdict": "SUPPORTED", "confidence": 0.9, "reason": "x"}')
        self.assertTrue(parsed["supported"])
        self.assertEqual(parsed["confidence"], 0.9)

    def test_parses_json_wrapped_in_prose_and_fences(self):
        parsed = judge.parse_verdict(
            'Sure, here you go:\n```json\n{"verdict": "NOT_SUPPORTED", "confidence": 0.3}\n```'
        )
        self.assertEqual(parsed["verdict"], "NOT_SUPPORTED")
        self.assertFalse(parsed["supported"])

    def test_unparseable_response_is_recorded_not_defaulted(self):
        parsed = judge.parse_verdict("I think it is probably fine.")
        self.assertIsNone(parsed["verdict"])
        self.assertIn("parse_error", parsed)

    def test_unknown_verdict_string_is_rejected(self):
        parsed = judge.parse_verdict('{"verdict": "MAYBE"}')
        self.assertIsNone(parsed["verdict"])

    def test_kappa_on_perfect_agreement_with_variation(self):
        result = judge.agreement([True, False, True, False], [True, False, True, False])
        self.assertEqual(result["kappa"], 1.0)

    def test_kappa_is_undefined_when_the_sample_has_no_variation(self):
        result = judge.agreement([True, True, True], [True, True, True])
        self.assertIsNone(result["kappa"])
        self.assertIn("no variation", result["reason"])

    def test_kappa_near_zero_when_agreement_is_chance(self):
        result = judge.agreement([True, False, True, False], [True, True, False, False])
        self.assertLess(abs(result["kappa"]), 0.2)

    def test_mismatched_label_lists_are_rejected(self):
        with self.assertRaises(ValueError):
            judge.agreement([True], [True, False])


if __name__ == "__main__":
    unittest.main()
