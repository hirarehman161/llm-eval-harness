"""Chunking and retrieval."""

import unittest
from pathlib import Path

from evalharness.corpus import Corpus, Document, chunk_document, make_chunk_id
from evalharness.retrieval import BM25Index, Retriever

FIXTURE_CORPUS = Path(__file__).parent / "fixtures" / "corpus"
HEADINGS = [r"^Article\s+\d+", r"^ANNEX\s+[IVXLC]+", r"^CHAPTER\s+[IVXLC]+", r"^SECTION\s+\d+"]


class ChunkingTests(unittest.TestCase):
    def test_splits_on_headings(self):
        doc = Document(
            doc_id="d",
            title="t",
            text="Article 1\nFirst body.\n\nArticle 2\nSecond body.\n",
            source_path="x",
        )
        chunks = chunk_document(doc, target_chars=1000, heading_patterns=HEADINGS)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].heading, "Article 1")
        self.assertEqual(chunks[1].heading, "Article 2")
        self.assertIn("First body", chunks[0].text)
        self.assertNotIn("Second body", chunks[0].text)

    def test_long_section_is_windowed(self):
        body = "Article 1\n" + ("Sentence number one is here. " * 200)
        doc = Document(doc_id="d", title="t", text=body, source_path="x")
        chunks = chunk_document(doc, target_chars=500, overlap_chars=80, heading_patterns=HEADINGS)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            # Allow a little slack: cuts are nudged to sentence boundaries.
            self.assertLessEqual(len(chunk.text), 700)

    def test_chunk_ids_are_deterministic_and_content_addressed(self):
        self.assertEqual(make_chunk_id("d", 0, "abc"), make_chunk_id("d", 0, "abc"))
        self.assertNotEqual(make_chunk_id("d", 0, "abc"), make_chunk_id("d", 0, "abd"))
        self.assertNotEqual(make_chunk_id("d", 0, "abc"), make_chunk_id("d", 1, "abc"))
        self.assertTrue(make_chunk_id("d", 0, "abc").startswith("chunk-"))

    def test_fixture_corpus_builds(self):
        corpus = Corpus.build(FIXTURE_CORPUS, heading_patterns=HEADINGS)
        self.assertGreater(len(corpus), 20)
        self.assertEqual(len(corpus.documents), 3)
        for entry in corpus.provenance():
            self.assertEqual(len(entry["sha256"]), 64)


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index(
            ["a", "b", "c"],
            [
                "logs shall be retained for at least six months",
                "technical documentation shall be retained for ten years",
                "the weather in Lisbon is mild in winter",
            ],
        )

    def test_ranks_the_matching_document_first(self):
        hits = self.index.search("how long are logs retained", k=3)
        self.assertEqual(hits[0].chunk_id, "a")
        self.assertEqual(hits[0].rank, 1)

    def test_unrelated_query_returns_nothing(self):
        self.assertEqual(self.index.search("quantum chromodynamics", k=3), [])

    def test_empty_query_returns_nothing(self):
        self.assertEqual(self.index.search("   ", k=3), [])

    def test_scores_are_positive_and_descending(self):
        hits = self.index.search("retained documentation logs", k=3)
        scores = [h.score for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(s > 0 for s in scores))

    def test_search_is_repeatable(self):
        first = self.index.search("retained", k=3)
        second = self.index.search("retained", k=3)
        self.assertEqual([h.chunk_id for h in first], [h.chunk_id for h in second])
        self.assertEqual([h.score for h in first], [h.score for h in second])

    def test_rejects_an_empty_corpus(self):
        with self.assertRaises(ValueError):
            BM25Index([], [])


class RetrieverTests(unittest.TestCase):
    def test_retrieves_chunks_from_the_fixture_corpus(self):
        corpus = Corpus.build(FIXTURE_CORPUS, heading_patterns=HEADINGS)
        retriever = Retriever(corpus)
        hits = retriever.retrieve("How long must logs be retained?", k=5)
        self.assertEqual(len(hits), 5)
        for hit, chunk in hits:
            self.assertIsNotNone(chunk)
            self.assertEqual(hit.chunk_id, chunk.chunk_id)


if __name__ == "__main__":
    unittest.main()
