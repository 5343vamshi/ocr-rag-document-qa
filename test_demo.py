"""Tests: run with  python3 -m unittest test_demo -v"""
import unittest
from pathlib import Path

from ocr_rag import TfidfIndex, answer_question, chunk_text, extract_text

SAMPLE = Path(__file__).parent / "sample" / "sample_document.txt"


class TestOcrRagDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = TfidfIndex(chunk_text(extract_text(SAMPLE)))

    def test_refund_question_is_grounded_and_cited(self):
        result = answer_question(self.index, "Within how many days can I request a refund?")
        self.assertIn("30 days", result["answer"])
        self.assertIn("[1]", result["answer"])
        self.assertTrue(result["sources"])
        self.assertIn("refund", result["sources"][0]["text"].lower())

    def test_warranty_question(self):
        result = answer_question(self.index, "How long is the warranty on electronic products?")
        self.assertIn("1 year", result["answer"])
        self.assertTrue(result["sources"])

    def test_unknown_question_does_not_hallucinate(self):
        result = answer_question(self.index, "What is the CEO's home address?")
        self.assertIn("don't know", result["answer"])
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
