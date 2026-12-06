"""Unit tests for spell_checker.py."""

from __future__ import annotations

import unittest
from pathlib import Path

from spell_checker import SpellChecker, levenshtein_distance, load_dictionary


class TestLevenshteinDistance(unittest.TestCase):
    def test_identical_strings(self) -> None:
        self.assertEqual(levenshtein_distance("", ""), 0)
        self.assertEqual(levenshtein_distance("привет", "привет"), 0)

    def test_empty_string(self) -> None:
        self.assertEqual(levenshtein_distance("", "дом"), 3)
        self.assertEqual(levenshtein_distance("книга", ""), 5)

    def test_single_operations(self) -> None:
        # Deletion / insertion
        self.assertEqual(levenshtein_distance("компьютр", "компьютер"), 1)
        self.assertEqual(levenshtein_distance("телеффон", "телефон"), 1)
        # Substitution
        self.assertEqual(levenshtein_distance("гарод", "город"), 1)
        self.assertEqual(levenshtein_distance("отчет", "отчёт"), 1)

    def test_transposition_costs_two_in_standard_levenshtein(self) -> None:
        self.assertEqual(levenshtein_distance("доргоа", "дорога"), 2)
        self.assertEqual(levenshtein_distance("фукнция", "функция"), 2)

    def test_symmetry(self) -> None:
        pairs = [("июл", "июнь"), ("июл", "июль"), ("задоcha", "задача"), ("кот", "кит")]
        for a, b in pairs:
            self.assertEqual(levenshtein_distance(a, b), levenshtein_distance(b, a))


class TestSpellChecker(unittest.TestCase):
    def test_load_provided_dictionary(self) -> None:
        dict_path = Path(__file__).parent / "dictionary.csv"
        words, _ = load_dictionary(dict_path)
        self.assertGreaterEqual(len(words), 1000)
        self.assertIn("компьютер", words)

    def test_unknown_word_detection_and_max_three_suggestions(self) -> None:
        checker = SpellChecker(["дом", "дым", "том", "сом", "ком", "робот"])
        self.assertTrue(checker.is_known("Дом"))
        self.assertFalse(checker.is_known("дам"))

        missing = checker.check_words(["дом", "дам", "робот", "рабат"])
        self.assertEqual(len(missing), 2)
        self.assertEqual(missing[0]["word"], "дам")
        self.assertEqual(len(missing[0]["suggestions"]), 3)
        self.assertEqual(missing[1]["word"], "рабат")
        self.assertEqual(missing[1]["suggestions"][0], "робот")

    def test_frequency_tie_breaking(self) -> None:
        words = ["ответ", "отчёт", "омлет"]
        # Without frequencies: 'ответ' < 'отчёт' alphabetically (both d=1 from 'отчет')
        checker_no_freq = SpellChecker(words)
        sugg_no_freq = checker_no_freq.suggest("отчет", max_suggestions=3, use_frequency=False)
        self.assertEqual(sugg_no_freq[0], ("ответ", 1))
        self.assertEqual(sugg_no_freq[1], ("отчёт", 1))

        # With frequencies: higher frequency word breaks the d=1 tie
        checker_freq = SpellChecker(words, frequencies={"ответ": 50, "отчёт": 500, "омлет": 1000})
        sugg_freq = checker_freq.suggest("отчет", max_suggestions=3, use_frequency=True)
        self.assertEqual(sugg_freq[0], ("отчёт", 1))
        self.assertEqual(sugg_freq[1], ("ответ", 1))
        # Distance still takes priority over frequency ('омлет' has d=2 despite highest frequency)
        self.assertEqual(sugg_freq[2], ("омлет", 2))

    def test_check_text(self) -> None:
        checker = SpellChecker(["привет", "компьютер", "программа"])
        results = checker.check_text("Привет, компьютр! Програма работает?")
        unknown_words = [r["word"] for r in results]
        self.assertEqual(unknown_words, ["компьютр", "Програма", "работает"])
        self.assertEqual(results[0]["suggestions"][0], "компьютер")
        self.assertEqual(results[1]["suggestions"][0], "программа")


if __name__ == "__main__":
    unittest.main()
