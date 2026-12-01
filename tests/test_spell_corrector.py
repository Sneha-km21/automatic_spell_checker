"""Focused tests for correction examples and preservation of valid words."""

import unittest

from spell_corrector import SpellCorrector


class SpellCorrectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corrector = SpellCorrector.from_project()

    def test_requested_spelling_examples(self):
        examples = {
            "machne": "machine",
            "lernning": "learning",
            "artifcial": "artificial",
            "recieve": "receive",
            "beautifull": "beautiful",
            "enviroment": "environment",
            "studing": "studying",
        }
        for misspelling, expected in examples.items():
            with self.subTest(misspelling=misspelling):
                corrected, _ = self.corrector.correct_word(misspelling)
                self.assertEqual(corrected.lower(), expected)

    def test_correct_words_are_preserved(self):
        for word in (
            "machine",
            "learning",
            "artificial",
            "receive",
            "beautiful",
            "environment",
            "studying",
        ):
            with self.subTest(word=word):
                corrected, suggestions = self.corrector.correct_word(word)
                self.assertEqual(corrected, word)
                self.assertEqual(suggestions, [])
        self.assertEqual(self.corrector.correct_word("I")[0], "I")

    def test_sentence_preserves_punctuation_and_spacing(self):
        corrected, _ = self.corrector.correct_text("Machne,  lernning!")
        self.assertEqual(corrected, "Machine,  learning!")
        corrected, _ = self.corrector.correct_text(
            "I am studing machne lernning"
        )
        self.assertEqual(corrected, "I am studying machine learning")

    def test_empty_and_unknown_text_are_safe(self):
        self.assertEqual(self.corrector.correct_text("")[0], "")
        unknown = "qzxwv"
        self.assertEqual(self.corrector.correct_word(unknown)[0], unknown)


if __name__ == "__main__":
    unittest.main()
