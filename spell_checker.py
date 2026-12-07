"""Spell checker with from-scratch Levenshtein distance and frequency tie-breaking."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Iterable, Mapping


def levenshtein_distance(source: str, target: str) -> int:
    """Compute the Levenshtein edit distance between two strings from scratch.

    Uses the Wagner-Fischer dynamic programming algorithm with O(min(m, n)) space.
    Allowed edit operations (each with cost 1):
    - insertion
    - deletion
    - substitution
    """
    if source == target:
        return 0
    if not source:
        return len(target)
    if not target:
        return len(source)

    # Ensure target is the shorter string to minimize memory usage.
    if len(source) < len(target):
        source, target = target, source

    previous_row = list(range(len(target) + 1))
    for i, src_char in enumerate(source, start=1):
        current_row = [i]
        for j, tgt_char in enumerate(target, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            substitute_cost = previous_row[j - 1] + (0 if src_char == tgt_char else 1)
            current_row.append(min(insert_cost, delete_cost, substitute_cost))
        previous_row = current_row

    return previous_row[-1]


def load_dictionary(path: str | Path) -> tuple[set[str], dict[str, float]]:
    """Load words (and optional frequencies) from a CSV dictionary file.

    Expected columns:
    - 'word' (required)
    - 'frequency' (optional numeric column)
    """
    words: set[str] = set()
    frequencies: dict[str, float] = {}

    with open(path, mode="r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or "word" not in reader.fieldnames:
            raise ValueError(f"Файл словаря CSV должен содержать столбец 'word': {path}")

        has_frequency = "frequency" in reader.fieldnames
        for row in reader:
            word = (row.get("word") or "").strip().lower()
            if not word:
                continue
            words.add(word)
            if has_frequency:
                raw_freq = (row.get("frequency") or "").strip()
                if raw_freq:
                    frequencies[word] = float(raw_freq)

    return words, frequencies


class SpellChecker:
    """Finds words missing from a dictionary and suggests up to N corrections."""

    def __init__(
        self,
        words: Iterable[str],
        frequencies: Mapping[str, float] | None = None,
    ) -> None:
        self.dictionary: set[str] = {w.strip().lower() for w in words if w and w.strip()}
        self._sorted_words: list[str] = sorted(self.dictionary)
        self.frequencies: dict[str, float] = {}
        if frequencies:
            for word, freq in frequencies.items():
                norm = word.strip().lower()
                if norm in self.dictionary:
                    self.frequencies[norm] = float(freq)

    @classmethod
    def from_csv(
        cls,
        dictionary_path: str | Path,
        frequencies: Mapping[str, float] | None = None,
    ) -> "SpellChecker":
        words, csv_frequencies = load_dictionary(dictionary_path)
        merged_frequencies = dict(csv_frequencies)
        if frequencies:
            merged_frequencies.update(frequencies)
        return cls(words, merged_frequencies)

    def is_known(self, word: str) -> bool:
        """Return True if the normalized word is present in the dictionary."""
        return word.strip().lower() in self.dictionary

    def suggest(
        self,
        word: str,
        max_suggestions: int = 3,
        use_frequency: bool = True,
    ) -> list[tuple[str, int]]:
        """Suggest up to `max_suggestions` closest dictionary words.

        Candidates are ordered by:
        1. Ascending Levenshtein distance
        2. Descending word frequency (when `use_frequency` is True)
        3. Alphabetical order (deterministic tie-breaker)
        """
        query = word.strip().lower()
        if not query or max_suggestions <= 0:
            return []

        scored: list[tuple[int, float, str]] = []
        for candidate in self._sorted_words:
            dist = levenshtein_distance(query, candidate)
            freq_key = -self.frequencies.get(candidate, 0.0) if use_frequency else 0.0
            scored.append((dist, freq_key, candidate))

        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        return [(candidate, dist) for dist, _, candidate in scored[:max_suggestions]]

    def check_words(
        self,
        words: Iterable[str],
        max_suggestions: int = 3,
        use_frequency: bool = True,
    ) -> list[dict[str, object]]:
        """Find words missing from the dictionary and return suggestions for each."""
        missing: list[dict[str, object]] = []
        for original in words:
            cleaned = original.strip()
            if not cleaned:
                continue
            if not self.is_known(cleaned):
                suggestions = self.suggest(
                    cleaned,
                    max_suggestions=max_suggestions,
                    use_frequency=use_frequency,
                )
                missing.append(
                    {
                        "word": cleaned,
                        "suggestions": [cand for cand, _ in suggestions],
                        "distances": {cand: dist for cand, dist in suggestions},
                    }
                )
        return missing

    def check_text(
        self,
        text: str,
        max_suggestions: int = 3,
        use_frequency: bool = True,
    ) -> list[dict[str, object]]:
        """Tokenize text into words, find unknown ones, and suggest corrections."""
        tokens = re.findall(r"[A-Za-zА-Яа-яЁё]+(?:-[A-Za-zА-Яа-яЁё]+)*", text)
        return self.check_words(
            tokens,
            max_suggestions=max_suggestions,
            use_frequency=use_frequency,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Поиск слов, отсутствующих в словаре, и предложение до 3 вариантов исправления."
    )
    parser.add_argument(
        "--dictionary",
        default="dictionary.csv",
        help="Путь к CSV-файлу словаря (по умолчанию: dictionary.csv).",
    )
    parser.add_argument(
        "--word",
        nargs="+",
        help="Одно или несколько слов для проверки.",
    )
    parser.add_argument(
        "--text",
        help="Произвольный текст для проверки на неизвестные слова.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=3,
        help="Максимальное количество вариантов исправления для каждого слова (по умолчанию: 3).",
    )
    parser.add_argument(
        "--no-frequency",
        action="store_true",
        help="Отключить сортировку по частоте слова при равенстве расстояний.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    checker = SpellChecker.from_csv(args.dictionary)
    use_freq = not args.no_frequency

    if args.word:
        results = checker.check_words(args.word, max_suggestions=args.top, use_frequency=use_freq)
    elif args.text:
        results = checker.check_text(args.text, max_suggestions=args.top, use_frequency=use_freq)
    else:
        parser.print_help()
        return

    if not results:
        print("Все слова найдены в словаре.")
        return

    for item in results:
        word = item["word"]
        distances: dict[str, int] = item["distances"]  # type: ignore[assignment]
        formatted = ", ".join(f"{cand} (d={dist})" for cand, dist in distances.items())
        print(f"Неизвестное слово: '{word}' -> варианты: {formatted}")


if __name__ == "__main__":
    main()
