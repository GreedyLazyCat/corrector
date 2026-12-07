"""Оценка работы алгоритма исправления опечаток на dictionary.csv и test_dataset.csv."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

from spell_checker import SpellChecker, levenshtein_distance

ERROR_TYPE_LABELS: dict[str, str] = {
    "omission": "пропуск буквы",
    "vowel_swap": "замена гласной",
    "substitution": "замена буквы",
    "transposition": "перестановка букв",
    "double_extra": "лишняя двойная",
    "double_missing": "пропуск двойной",
    "insertion": "лишняя буква",
    "phonetic": "фонетическая",
    "keyboard_adjacent": "соседняя клавиша",
}


def load_test_dataset(path: str | Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with open(path, mode="r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            rows.append(
                {
                    "word_with_typo": row["word_with_typo"].strip().lower(),
                    "correct_word": row["correct_word"].strip().lower(),
                    "error_type": row["error_type"].strip().lower(),
                }
            )
    return rows


def evaluate(
    dictionary_path: str | Path = "dictionary.csv",
    dataset_path: str | Path = "test_dataset.csv",
) -> None:
    checker = SpellChecker.from_csv(dictionary_path)
    rows = load_test_dataset(dataset_path)

    valid_rows = [r for r in rows if r["error_type"] == "correct"]
    typo_rows = [r for r in rows if r["error_type"] != "correct"]

    print("=" * 84)
    print("ОТЧЁТ ПО ОЦЕНКЕ АЛГОРИТМА ИСПРАВЛЕНИЯ ОПЕЧАТОК")
    print("=" * 84)
    print(f"Размер словаря:                {len(checker.dictionary)} уникальных слов")
    print(f"Всего строк в тестовом наборе: {len(rows)}")
    print(
        f"  - Корректные слова:          {len(valid_rows)} "
        f"({len({r['word_with_typo'] for r in valid_rows})} уникальных)"
    )
    print(
        f"  - Слова с опечатками:        {len(typo_rows)} "
        f"({len({r['word_with_typo'] for r in typo_rows})} уникальных)"
    )
    print()

    # 1. Оценка на корректных словах (ложные срабатывания)
    falsely_flagged_rows = [r for r in valid_rows if not checker.is_known(r["word_with_typo"])]
    falsely_flagged_counts = Counter(r["word_with_typo"] for r in falsely_flagged_rows)
    valid_correct_count = len(valid_rows) - len(falsely_flagged_rows)
    fpr = len(falsely_flagged_rows) / len(valid_rows) * 100 if valid_rows else 0.0

    print("1. ОЦЕНКА НА КОРРЕКТНЫХ СЛОВАХ (ложные срабатывания)")
    print("-" * 84)
    print(
        f"Распознаны как корректные:     {valid_correct_count}/{len(valid_rows)} "
        f"({100 - fpr:.1f}%)"
    )
    print(
        f"Ложно помечены неизвестными:   {len(falsely_flagged_rows)}/{len(valid_rows)} строк "
        f"({fpr:.1f}%), {len(falsely_flagged_counts)} уникальных слов"
    )
    print("Корректные слова, ложно помеченные как неизвестные (отсутствуют в dictionary.csv):")
    for word, count in sorted(falsely_flagged_counts.items()):
        top3 = checker.suggest(word, max_suggestions=3)
        sugg_str = ", ".join(f"{w} (d={d})" for w, d in top3)
        suffix = f" [x{count}]" if count > 1 else ""
        print(f"  - {word}{suffix} -> предложено: {sugg_str}")
    print()

    # 2. Оценка исправления опечаток (общая и по типам)
    stats_all: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "flagged": 0, "top1": 0, "top3": 0}
    )
    stats_in_dict: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "flagged": 0, "top1": 0, "top3": 0}
    )

    wrong_closest_in_dict: list[dict[str, object]] = []
    wrong_closest_oov: list[dict[str, object]] = []
    unflagged_typos: list[dict[str, str]] = []
    tie_cases_in_dict: list[dict[str, object]] = []

    for row in typo_rows:
        typo = row["word_with_typo"]
        expected = row["correct_word"]
        err_type = row["error_type"]
        target_in_dict = checker.is_known(expected)

        stats_all[err_type]["total"] += 1
        if target_in_dict:
            stats_in_dict[err_type]["total"] += 1

        is_unknown = not checker.is_known(typo)
        if not is_unknown:
            unflagged_typos.append(row)
            continue

        stats_all[err_type]["flagged"] += 1
        if target_in_dict:
            stats_in_dict[err_type]["flagged"] += 1

        suggestions = checker.suggest(typo, max_suggestions=3)
        sugg_words = [w for w, _ in suggestions]
        top1_word, top1_dist = suggestions[0]

        if top1_word == expected:
            stats_all[err_type]["top1"] += 1
            if target_in_dict:
                stats_in_dict[err_type]["top1"] += 1
        else:
            expected_dist = levenshtein_distance(typo, expected)
            entry = {
                "typo": typo,
                "expected": expected,
                "error_type": err_type,
                "expected_dist": expected_dist,
                "suggestions": suggestions,
            }
            if target_in_dict:
                wrong_closest_in_dict.append(entry)
                if expected_dist == top1_dist:
                    tie_cases_in_dict.append(entry)
            else:
                wrong_closest_oov.append(entry)

        if expected in sugg_words:
            stats_all[err_type]["top3"] += 1
            if target_in_dict:
                stats_in_dict[err_type]["top3"] += 1

    total_typos = len(typo_rows)
    total_flagged = sum(s["flagged"] for s in stats_all.values())
    total_top1 = sum(s["top1"] for s in stats_all.values())
    total_top3 = sum(s["top3"] for s in stats_all.values())

    in_dict_total = sum(s["total"] for s in stats_in_dict.values())
    in_dict_flagged = sum(s["flagged"] for s in stats_in_dict.values())
    in_dict_top1 = sum(s["top1"] for s in stats_in_dict.values())
    in_dict_top3 = sum(s["top3"] for s in stats_in_dict.values())

    print("2. КАЧЕСТВО ИСПРАВЛЕНИЯ ОПЕЧАТОК")
    print("-" * 84)
    print(f"Все строки с опечатками (всего {total_typos}):")
    print(f"  - Обнаружены как неизвестные: {total_flagged}/{total_typos} ({total_flagged / total_typos * 100:.1f}%)")
    print(f"  - Точность Топ-1:             {total_top1}/{total_typos} ({total_top1 / total_typos * 100:.1f}%)")
    print(f"  - Точность Топ-3:             {total_top3}/{total_typos} ({total_top3 / total_typos * 100:.1f}%)")
    print()
    print(f"Строки с опечатками, где правильное слово ЕСТЬ в словаре (всего {in_dict_total}):")
    print(f"  - Обнаружены как неизвестные: {in_dict_flagged}/{in_dict_total} ({in_dict_flagged / in_dict_total * 100:.1f}%)")
    print(f"  - Точность Топ-1:             {in_dict_top1}/{in_dict_total} ({in_dict_top1 / in_dict_total * 100:.1f}%)")
    print(f"  - Точность Топ-3:             {in_dict_top3}/{in_dict_total} ({in_dict_top3 / in_dict_total * 100:.1f}%)")
    print()

    print("3. ТОЧНОСТЬ ПО ТИПАМ ОПЕЧАТОК (все строки | целевое слово есть в словаре)")
    print("-" * 84)
    header = (
        f"{'Тип опечатки':<20} {'Всего':>5} {'Топ-1':>12} {'Топ-3':>12} | "
        f"{'В слов.':>7} {'Топ-1':>12} {'Топ-3':>12}"
    )
    print(header)
    print("-" * len(header))
    for err_type in sorted(
        stats_all.keys(),
        key=lambda k: (
            -(stats_in_dict[k]["top1"] / stats_in_dict[k]["total"] if stats_in_dict[k]["total"] else -1),
            -stats_all[k]["total"],
        ),
    ):
        s_all = stats_all[err_type]
        s_in = stats_in_dict[err_type]
        label = ERROR_TYPE_LABELS.get(err_type, err_type)
        all_t1 = f"{s_all['top1']}/{s_all['total']} ({s_all['top1']/s_all['total']*100:4.0f}%)"
        all_t3 = f"{s_all['top3']}/{s_all['total']} ({s_all['top3']/s_all['total']*100:4.0f}%)"
        if s_in["total"] > 0:
            in_t1 = f"{s_in['top1']}/{s_in['total']} ({s_in['top1']/s_in['total']*100:4.0f}%)"
            in_t3 = f"{s_in['top3']}/{s_in['total']} ({s_in['top3']/s_in['total']*100:4.0f}%)"
        else:
            in_t1 = "н/д"
            in_t3 = "н/д"
        print(
            f"{label:<20} {s_all['total']:>5} {all_t1:>12} {all_t3:>12} | "
            f"{s_in['total']:>7} {in_t1:>12} {in_t3:>12}"
        )
    print()

    if unflagged_typos:
        print("Примечание — строки с опечатками, уже присутствующие в словаре (аномалии датасета):")
        for r in unflagged_typos:
            label = ERROR_TYPE_LABELS.get(r["error_type"], r["error_type"])
            print(f"  - '{r['word_with_typo']}' (ожидалось '{r['correct_word']}', тип: {label})")
        print()

    print("4. ПРИМЕРЫ, ГДЕ БЛИЖАЙШЕЕ ПО РАССТОЯНИЮ СЛОВО ОКАЗАЛОСЬ НЕВЕРНЫМ")
    print("-" * 84)
    print(f"А) Правильное слово ЕСТЬ в словаре ({len(wrong_closest_in_dict)} случая):")
    for item in wrong_closest_in_dict:
        suggs = ", ".join(f"{w} (d={d})" for w, d in item["suggestions"])  # type: ignore[arg-type]
        label = ERROR_TYPE_LABELS.get(str(item["error_type"]), str(item["error_type"]))
        reason = (
            "равенство расстояний"
            if item["expected_dist"] == item["suggestions"][0][1]  # type: ignore[index]
            else "другое слово строго ближе"
        )
        print(
            f"  - '{item['typo']}' [{label}] -> ожидалось '{item['expected']}' "
            f"(d={item['expected_dist']}), получено [{suggs}] ({reason})"
        )
    print()
    print(f"Б) Правильного слова НЕТ в словаре ({len(wrong_closest_oov)} случай):")
    for item in wrong_closest_oov[:10]:
        suggs = ", ".join(f"{w} (d={d})" for w, d in item["suggestions"])  # type: ignore[arg-type]
        label = ERROR_TYPE_LABELS.get(str(item["error_type"]), str(item["error_type"]))
        print(
            f"  - '{item['typo']}' [{label}] -> ожидалось '{item['expected']}' "
            f"(нет в словаре), получено [{suggs}]"
        )
    if len(wrong_closest_oov) > 10:
        print(f"  ... и ещё {len(wrong_closest_oov) - 10} слов, отсутствующих в словаре.")
    print()

    # 5. Демонстрация разрешения ничьей по частоте слова
    print("5. ДЕМОНСТРАЦИЯ СОРТИРОВКИ ПО ЧАСТОТЕ ПРИ РАВЕНСТВЕ РАССТОЯНИЙ")
    print("-" * 84)
    if tie_cases_in_dict:
        demo_freqs = {str(item["expected"]): 1000.0 for item in tie_cases_in_dict}
        freq_checker = SpellChecker.from_csv(dictionary_path, frequencies=demo_freqs)
        print(
            f"Найдено {len(tie_cases_in_dict)} случая равенства минимального расстояния "
            "среди слов из словаря:"
        )
        for item in tie_cases_in_dict:
            typo = str(item["typo"])
            expected = str(item["expected"])
            before = checker.suggest(typo, max_suggestions=3, use_frequency=False)
            after = freq_checker.suggest(typo, max_suggestions=3, use_frequency=True)
            before_str = ", ".join(f"{w} (d={d})" for w, d in before)
            after_str = ", ".join(f"{w} (d={d})" for w, d in after)
            print(f"  - '{typo}' (ожидалось '{expected}'):")
            print(f"      без учёта частоты: [{before_str}]")
            print(f"      с учётом частоты:  [{after_str}]")
    else:
        print("Случаев равенства минимального расстояния среди слов словаря не найдено.")


if __name__ == "__main__":
    evaluate()
