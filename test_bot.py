"""Smoke tests for the FAQ chatbot matching pipeline."""

import unittest

from chatbot import FaqBot

BOT = FaqBot()


class TestFaqBot(unittest.TestCase):
    def test_dataset_loaded(self):
        self.assertGreaterEqual(len(BOT.faqs), 30)

    def test_preprocessing_cleans_text(self):
        tokens = BOT.preprocess("How do I TRACK my Order?! 1234")
        self.assertEqual(tokens, ["track", "order"])

    def test_exact_match_high_confidence(self):
        match = BOT.best_match("How do I track my order?")
        self.assertIsNotNone(match)
        self.assertGreater(match["score"], 0.6)
        self.assertIn("track", BOT.faqs[match["index"]]["question"].lower())

    def test_paraphrase_matches(self):
        cases = {
            "where is my package": "track",
            "i want my money back": "refund",
            "how long is delivery": "shipping",
            "my card got declined": "declined",
            "the item arrived broken": "damaged",
            "how do i use a coupon": "promo",
            "i forgot my password": "password",
        }
        for query, expected_topic in cases.items():
            with self.subTest(query=query):
                match = BOT.best_match(query)
                self.assertIsNotNone(match, f"no match for {query!r}")
                idx = match["index"]
                blob = (BOT.faqs[idx]["question"] + " " + " ".join(BOT.faqs[idx].get("tags", []))).lower()
                self.assertTrue(
                    expected_topic in blob,
                    f"{query!r} matched {BOT.faqs[idx]['question']!r} (topic {expected_topic!r} not found)",
                )

    def test_irrelevant_query_falls_back(self):
        match = BOT.best_match("what is the meaning of quantum physics and black holes")
        self.assertIsNone(match)

    def test_answer_shape(self):
        result = BOT.answer("How do I track my order?")
        self.assertFalse(result["fallback"])
        self.assertEqual(result["type"], "faq")
        self.assertGreater(result["confidence"], 0.5)
        self.assertIn("track", result["answer"].lower())
        self.assertIsNotNone(result["matched_question"])

    def test_fallback_shape(self):
        result = BOT.answer("quantum physics explained simply")
        self.assertTrue(result["fallback"])
        self.assertEqual(result["type"], "fallback")
        self.assertGreaterEqual(len(result["suggestions"]), 1)

    def test_greetings(self):
        for greeting in ["hi", "Hello", "good morning", "hey"]:
            with self.subTest(greeting=greeting):
                result = BOT.answer(greeting)
                self.assertEqual(result["type"], "greeting")

    def test_suggestions(self):
        self.assertEqual(len(BOT.suggestions(4)), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
