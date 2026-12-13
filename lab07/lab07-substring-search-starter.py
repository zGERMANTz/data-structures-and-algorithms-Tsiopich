#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура.

Реализованы четыре алгоритма поиска всех вхождений подстроки (включая
перекрывающиеся) со счётчиком сравнений символов:
- naive_search (эталон корректности, O((n - m + 1) * m));
- kmp_search с отдельной prefix_function (гарантия Theta(n + m));
- rabin_karp_search со скользящим полиномиальным хешем и обязательной
  посимвольной проверкой при равенстве хешей (защита от коллизий);
- boyer_moore_search с обеими эвристиками: плохого символа (словарь для
  поддержки Юникода) и хорошего суффикса (уровень «10» рубрики).

Соглашения:
- каждая функция возвращает (occurrences, comparisons);
- пустой шаблон считается не встречающимся: возвращается ([], 0).

Запуск:
    python lab07-substring-search-starter.py --variant 20
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import statistics
import sys
import time
import traceback
from typing import Callable


# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска подстрок (реализуются вручную, без re и str.find
#    в основной части; str.find используется только в эталоне для сверки)
# ---------------------------------------------------------------------------


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск со сдвигом на одну позицию.

    Сложность:
    - худший случай (например, a^n и a^(m-1)b): Theta((n - m + 1) * m);
    - типичный случай над алфавитом размера sigma: ~n * sigma / (sigma - 1);
    - дополнительная память: O(1) (не считая списка ответов).
    """
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0

    occurrences: list[int] = []
    comparisons = 0
    for s in range(n - m + 1):
        j = 0
        while j < m:
            comparisons += 1
            if text[s + j] != pattern[j]:
                break
            j += 1
        if j == m:
            occurrences.append(s)
    return occurrences, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Префикс-функция шаблона: pi[i] — длина наибольшего собственного
    префикса подстроки pattern[:i+1], совпадающего с её суффиксом.

    Сложность построения: Theta(m) по времени (амортизированно <= 2m - 3
    сравнений, т. к. k растёт не более m - 1 раз на 1) и Theta(m) по памяти.
    """
    m = len(pattern)
    pi = [0] * m
    k = 0
    for i in range(1, m):
        while k > 0 and pattern[i] != pattern[k]:
            k = pi[k - 1]
        if pattern[i] == pattern[k]:
            k += 1
        pi[i] = k
    return pi


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Кнута–Морриса–Пратта (КМП).

    Сложность:
    - подготовка prefix_function: Theta(m);
    - поиск: гарантированно Theta(n) (не более 2n сравнений символов текста),
      итого Theta(n + m) в худшем и среднем случаях;
    - дополнительная память: Theta(m).
    После каждого вхождения выполняется k = pi[m - 1], поэтому перекрывающиеся
    вхождения находятся полностью.
    """
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0

    pi = prefix_function(pattern)
    occurrences: list[int] = []
    comparisons = 0
    k = 0
    for i in range(n):
        while k > 0:
            comparisons += 1
            if text[i] == pattern[k]:
                k += 1
                break
            k = pi[k - 1]
        else:
            comparisons += 1
            if text[i] == pattern[0]:
                k = 1
        if k == m:
            occurrences.append(i - m + 1)
            k = pi[m - 1]
    return occurrences, comparisons


def rabin_karp_search(
    text: str,
    pattern: str,
    base: int = 256,
    mod: int = 1_000_000_007,
) -> tuple[list[int], int]:
    """Поиск Рабина–Карпа с полиномиальным скользящим хешем по модулю mod.

    При совпадении хешей ОБЯЗАТЕЛЬНО выполняется посимвольная проверка окна
    (защита от ложных срабатываний на коллизиях).
    Сложность:
    - средний случай (большой простой mod): O(n + m) по времени, O(1) памяти;
    - худший случай (множество вхождений или коллизий): Theta(n * m).
    """
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0

    high = pow(base, m - 1, mod)
    hp = 0
    ht = 0
    for j in range(m):
        hp = (hp * base + ord(pattern[j])) % mod
        ht = (ht * base + ord(text[j])) % mod

    occurrences: list[int] = []
    comparisons = 0
    limit = n - m
    for s in range(limit + 1):
        if hp == ht:
            j = 0
            while j < m:
                comparisons += 1
                if text[s + j] != pattern[j]:
                    break
                j += 1
            if j == m:
                occurrences.append(s)
        if s < limit:
            ht = ((ht - ord(text[s]) * high) * base + ord(text[s + m])) % mod
    return occurrences, comparisons


def rabin_karp_false_positives(
    text: str,
    pattern: str,
    base: int = 256,
    mod: int = 1_000_000_007,
) -> tuple[int, int]:
    """Подсчёт (истинные вхождения, ложные совпадения хешей) для анализа коллизий."""
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return 0, 0

    high = pow(base, m - 1, mod)
    hp = 0
    ht = 0
    for j in range(m):
        hp = (hp * base + ord(pattern[j])) % mod
        ht = (ht * base + ord(text[j])) % mod

    true_hits = 0
    false_hits = 0
    limit = n - m
    for s in range(limit + 1):
        if hp == ht:
            if text[s : s + m] == pattern:
                true_hits += 1
            else:
                false_hits += 1
        if s < limit:
            ht = ((ht - ord(text[s]) * high) * base + ord(text[s + m])) % mod
    return true_hits, false_hits


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: для каждого символа шаблона — индекс его
    последнего вхождения в pattern (словарь поддерживает весь Юникод).
    """
    return {ch: idx for idx, ch in enumerate(pattern)}


def good_suffix_table(pattern: str) -> list[int]:
    """Таблица сдвигов эвристики хорошего суффикса (построение за O(m)).

    shift[j + 1] задаёт сдвиг при несовпадении на индексе j шаблона
    (т. е. когда совпал суффикс pattern[j + 1 : m]).
    shift[0] задаёт сдвиг после полного вхождения (период m - pi[m - 1]),
    благодаря чему перекрывающиеся вхождения не теряются.
    """
    m = len(pattern)
    shift = [0] * (m + 1)
    border = [0] * (m + 1)

    # Случай 1: повторное вхождение совпавшего суффикса с другим левым символом.
    i = m
    j = m + 1
    border[i] = j
    while i > 0:
        while j <= m and pattern[i - 1] != pattern[j - 1]:
            if shift[j] == 0:
                shift[j] = j - i
            j = border[j]
        i -= 1
        j -= 1
        border[i] = j

    # Случай 2: совпадение префикса шаблона с суффиксом совпавшей части.
    j = border[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = border[j]
    return shift


def boyer_moore_bad_char(text: str, pattern: str) -> tuple[list[int], int]:
    """Бойер–Мур только с эвристикой плохого символа (для сравнения в отчёте)."""
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0

    last = bad_char_table(pattern)
    occurrences: list[int] = []
    comparisons = 0
    s = 0
    limit = n - m
    while s <= limit:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if text[s + j] != pattern[j]:
                break
            j -= 1
        if j < 0:
            occurrences.append(s)
            s += 1
        else:
            s += max(1, j - last.get(text[s + j], -1))
    return occurrences, comparisons


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Бойера–Мура с обеими эвристиками: плохого символа и хорошего суффикса.

    Символы сравниваются справа налево; при несовпадении берётся максимум из
    сдвига по таблице плохого символа и сдвига по таблице хорошего суффикса.
    Сложность:
    - лучший случай (большой алфавит, длинный шаблон): sublinear ~n / m сравнений;
    - при отсутствии вхождений (Коул, 1991): не более 3n сравнений;
    - худший случай (множество перекрывающихся вхождений a^n и a^m): Theta(nm);
    - подготовка и память: Theta(m).
    """
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0

    last = bad_char_table(pattern)
    gs_shift = good_suffix_table(pattern)
    occurrences: list[int] = []
    comparisons = 0
    s = 0
    limit = n - m
    while s <= limit:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if text[s + j] != pattern[j]:
                break
            j -= 1
        if j < 0:
            occurrences.append(s)
            s += gs_shift[0]
        else:
            bc_step = j - last.get(text[s + j], -1)
            s += max(bc_step, gs_shift[j + 1])
    return occurrences, comparisons


# ---------------------------------------------------------------------------
# 2. Репрезентативные тесты и инварианты (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон из стандартной библиотеки: все вхождения через str.find
    с шагом 1 (перекрывающиеся вхождения учитываются)."""
    if not pattern:
        return []
    result: list[int] = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def check_tables_and_lecture() -> None:
    """Проверка prefix_function, good_suffix_table и контрольных примеров Лекции 7."""
    expect(
        prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0],
        f"prefix_function('abcabcd') = {prefix_function('abcabcd')}",
    )
    expect(
        prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3],
        f"prefix_function('aabaaab') = {prefix_function('aabaaab')}",
    )
    expect(prefix_function("aaaaaa") == [0, 1, 2, 3, 4, 5], "pi('aaaaaa') неверен")
    expect(prefix_function("abcdef") == [0, 0, 0, 0, 0, 0], "pi('abcdef') неверен")

    # Таблица хорошего суффикса для aabaaab из Лекции 7 §10.
    gs = good_suffix_table("aabaaab")
    expect(
        gs == [4, 4, 4, 4, 4, 7, 7, 1],
        f"good_suffix_table('aabaaab') = {gs}, ожидалось [4, 4, 4, 4, 4, 7, 7, 1]",
    )
    expect(good_suffix_table("baaaa")[1] == 5, "good_suffix_table('baaaa')[1] != 5")

    # Сквозной пример Лекции 7: T = 'aabaabaaabaaab', P = 'aabaaab'.
    text_lec = "aabaabaaabaaab"
    pat_lec = "aabaaab"
    expect(naive_search(text_lec, pat_lec) == ([3, 7], 29), "naive на примере Лекции 7")
    expect(kmp_search(text_lec, pat_lec) == ([3, 7], 15), "kmp на примере Лекции 7")
    expect(
        boyer_moore_bad_char(text_lec, pat_lec) == ([3, 7], 20),
        "BM (bad char) на примере Лекции 7",
    )
    expect(
        boyer_moore_search(text_lec, pat_lec) == ([3, 7], 17),
        "BM (обе эвристики) на примере Лекции 7",
    )

    # Разбор 4 Лекции 7: 'in the log: login failed', шаблон 'login' -> 10 сравнений.
    expect(
        boyer_moore_bad_char("in the log: login failed", "login") == ([12], 10),
        "BM на 'in the log: login failed' != ([12], 10)",
    )


def check_boundary_and_unicode() -> None:
    """Граничные случаи, перекрытия и поддержка Юникода (кириллица)."""
    expect(reference_occurrences("aaaa", "aa") == [0, 1, 2], "эталон на перекрытиях")
    expect(reference_occurrences("abc", "abcd") == [], "эталон на длинном шаблоне")

    algorithms = [
        naive_search,
        kmp_search,
        rabin_karp_search,
        boyer_moore_bad_char,
        boyer_moore_search,
    ]
    for search in algorithms:
        name = search.__name__
        occ, _ = search("aaaa", "aa")
        expect(occ == [0, 1, 2], f"{name}: перекрывающиеся вхождения теряются ({occ})")
        occ, _ = search("ababa", "aba")
        expect(occ == [0, 2], f"{name}: перекрытие 'ababa'/'aba' ({occ})")
        occ, _ = search("abc", "abc")
        expect(occ == [0], f"{name}: шаблон равен тексту ({occ})")
        occ, _ = search("abc", "abcd")
        expect(occ == [], f"{name}: шаблон длиннее текста ({occ})")
        occ, cmp_c = search("", "a")
        expect(occ == [] and cmp_c == 0, f"{name}: пустой текст")
        occ, cmp_c = search("abc", "")
        expect(occ == [] and cmp_c == 0, f"{name}: пустой шаблон")
        # Юникод (кириллица + эмодзи/не-ASCII) — проверка словаря bad_char_table.
        uni_text = "абабагаламаабаба"
        uni_pat = "абаба"
        occ, _ = search(uni_text, uni_pat)
        expect(
            occ == reference_occurrences(uni_text, uni_pat),
            f"{name}: ошибка на кириллице ({occ})",
        )


def check_rabin_karp_collisions() -> None:
    """Проверка защиты Рабина–Карпа от коллизий хешей (реальная коллизия и малый mod)."""
    # Реальная пара коллизии при base=256, mod=10^9+7 из Лекции 7 §8:
    # hash('joaxiq') == hash('csyfax') == 608376195.
    occ, cmp_c = rabin_karp_search("log csyfax end", "joaxiq")
    expect(occ == [], f"ложное срабатывание Рабина–Карпа на коллизии: {occ}")
    expect(cmp_c >= 1, "при коллизии должна выполняться посимвольная проверка")

    # Малый модуль mod=13 (Лекция 7 Разбор 3): частые коллизии не дают ошибок.
    occ_small, _ = rabin_karp_search("3141592653", "653", base=10, mod=13)
    expect(occ_small == [7], f"Рабин–Карп mod=13 дал {occ_small}, ожидалось [7]")

    # Малый модуль mod=101 на случайной строке: совпадение с эталоном.
    rng = random.Random(9)
    txt = "".join(rng.choice("ab") for _ in range(500))
    pat = txt[50:66]
    occ_101, _ = rabin_karp_search(txt, pat, base=256, mod=101)
    expect(
        occ_101 == reference_occurrences(txt, pat),
        "Рабин–Карп с mod=101 разошёлся с эталоном",
    )


def check_random_against_reference() -> None:
    """Сверка всех алгоритмов с naive и str.find на 400 случайных строках."""
    algorithms = [
        naive_search,
        kmp_search,
        rabin_karp_search,
        boyer_moore_bad_char,
        boyer_moore_search,
    ]
    rng = random.Random(0)
    for _ in range(400):
        alphabet = "ab" if rng.random() < 0.7 else "abcd"
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 70)))
        pattern = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 8)))
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            occ, comparisons = search(text, pattern)
            expect(
                occ == expected,
                f"{search.__name__}: text={text!r}, pattern={pattern!r}, "
                f"получено {occ}, ожидалось {expected}",
            )
            expect(comparisons >= 0, f"{search.__name__}: отрицательные сравнения")
            if search is kmp_search:
                expect(
                    comparisons <= 2 * len(text),
                    f"КМП превысил 2n сравнений: {comparisons} > {2 * len(text)}",
                )


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = (
        ("таблицы и примеры Лекции 7", check_tables_and_lecture),
        ("граничные случаи, перекрытия и Юникод", check_boundary_and_unicode),
        ("коллизии Рабина–Карпа", check_rabin_karp_collisions),
        ("сверка 400 случайных строк с эталоном", check_random_against_reference),
    )
    failed = 0
    print("self_check:")
    for name, check in checks:
        try:
            check()
        except NotImplementedError as err:
            where = traceback.extract_tb(err.__traceback__)[-1].name
            print(f"  {name}: не реализовано — {where}")
            failed += 1
        except SelfCheckError as err:
            print(f"  {name}: ОШИБКА — {err}")
            failed += 1
        except Exception:  # noqa: BLE001 — падение реализации тоже результат проверки
            print(f"  {name}: ИСКЛЮЧЕНИЕ")
            traceback.print_exc(file=sys.stdout)
            failed += 1
        else:
            print(f"  {name}: OK")

    if failed:
        raise SystemExit(
            f"self_check: не пройдено разделов — {failed}; "
            "замеры выполняются только после всех проверок."
        )
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 3. Данные по варианту и бенчмарк (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

TEXT_SIZE = 100_000
PATTERN_LENGTHS = [4, 16, 64]
REPEATS = 7

LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event", "system",
    "error", "server", "signal", "buffer", "stream", "packet", "record",
]


def _warmup_cpu(seconds: float = 0.8) -> None:
    """Короткий прогрев CPU для стабилизации частоты перед замерами."""
    deadline = time.perf_counter() + seconds
    acc = 0
    while time.perf_counter() < deadline:
        acc = (acc + 1) & 0xFFFF


def make_small_alphabet_text(rng: random.Random, length: int) -> str:
    """Текст над малым алфавитом {a, b} — сложный режим для наивного и плохого символа."""
    return "".join(rng.choice("ab") for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    """Естественно-подобный текст: случайные слова лексикона через пробел."""
    words = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    """Вставить count гарантированных вхождений шаблона в копию текста."""
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos : pos + len(pattern)] = pattern
    return "".join(chars)


def bench(
    search: Callable[[str, str], object],
    text: str,
    pattern: str,
) -> float:
    """Медиана времени выполнения search(text, pattern) по REPEATS запускам."""
    t0 = time.perf_counter()
    search(text, pattern)  # прогрев — не учитывается
    t_warm = time.perf_counter() - t0

    loops = 1
    if t_warm < 0.005:
        loops = max(1, min(50, int(0.015 / max(t_warm, 1e-6))))

    times = []
    for _ in range(REPEATS):
        t_start = time.perf_counter()
        for _ in range(loops):
            search(text, pattern)
        times.append((time.perf_counter() - t_start) / loops)
    return statistics.median(times)


def run_benchmarks(
    seed: int,
) -> tuple[
    dict[str, dict[int, dict[str, tuple[int, int, float]]]],
    dict[str, dict[str, tuple[int, float]]],
    list[dict[str, float]],
]:
    """Основные замеры (2 типа текста × 3 длины шаблона) + крайние случаи и коллизии."""
    rng = random.Random(seed)
    texts = {
        "малый алфавит (ab)": make_small_alphabet_text(rng, TEXT_SIZE),
        "естественно-подобный": make_natural_text(rng, TEXT_SIZE),
    }
    algorithms: list[tuple[str, Callable[[str, str], tuple[list[int], int]]]] = [
        ("наивный", naive_search),
        ("КМП", kmp_search),
        ("Рабин–Карп", rabin_karp_search),
        ("БМ (плохой символ)", boyer_moore_bad_char),
        ("БМ (обе эвристики)", boyer_moore_search),
    ]

    main_res: dict[str, dict[int, dict[str, tuple[int, int, float]]]] = {
        t_name: {m: {} for m in PATTERN_LENGTHS} for t_name in texts
    }

    _warmup_cpu(0.8)
    print(f"\n=== Основные бенчмарки (|T| = {TEXT_SIZE}, медиана по {REPEATS} повторам) ===")
    saved_samples: dict[str, tuple[str, str]] = {}

    for text_name, text in texts.items():
        for m in PATTERN_LENGTHS:
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start : start + m]
            sample = plant_pattern(rng, text, pattern, 5)
            if m == 16:
                saved_samples[text_name] = (sample, pattern)
            ref_occ = reference_occurrences(sample, pattern)
            t_ref = bench(reference_occurrences, sample, pattern)
            main_res[text_name][m]["str.find (эталон)"] = (len(ref_occ), 0, t_ref)

            print(f"\nТекст: {text_name}, |T| = {len(sample)}, |P| = {m}")
            for name, search in algorithms:
                occurrences, comparisons = search(sample, pattern)
                expect(
                    occurrences == ref_occ,
                    f"расхождение вхождений у {name} на {text_name}, m={m}",
                )
                elapsed = bench(search, sample, pattern)
                main_res[text_name][m][name] = (len(occurrences), comparisons, elapsed)
                print(
                    f"  {name:<20} вхождений={len(occurrences):>5}  "
                    f"сравнений={comparisons:>10,}  t={elapsed * 1000:>8.3f} мс"
                )
            print(
                f"  {'str.find (эталон)':<20} вхождений={len(ref_occ):>5}  "
                f"{'—':>21}  t={t_ref * 1000:>8.3f} мс"
            )

    # Эксперимент 2: крайние случаи (n = 100 000, m = 64) из Лекции 7 §10.
    ext_cases = {
        "a^n и a^63b": ("a" * TEXT_SIZE, "a" * 63 + "b"),
        "a^n и ba^63": ("a" * TEXT_SIZE, "b" + "a" * 63),
        "a^n и b^64": ("a" * TEXT_SIZE, "b" * 64),
    }
    ext_res: dict[str, dict[str, tuple[int, float]]] = {}
    print(f"\n=== Крайние случаи (|T| = {TEXT_SIZE}, |P| = 64) ===")
    for case_name, (txt, pat) in ext_cases.items():
        ext_res[case_name] = {}
        print(f"\n  Случай: {case_name}")
        for name, search in algorithms:
            _, cmps = search(txt, pat)
            t_ms = bench(search, txt, pat) * 1000
            ext_res[case_name][name] = (cmps, t_ms)
            print(f"    {name:<20} сравнений={cmps:>10,}  t={t_ms:>8.3f} мс")

    # Эксперимент 3: коллизии Рабина–Карпа при разных модулях mod (m = 16).
    mods = [101, 1_009, 10_007, 1_000_000_007]
    col_rows: list[dict[str, float]] = []
    print("\n=== Коллизии Рабина–Карпа при разных модулях mod (|T| = 100 000, |P| = 16) ===")
    for mod in mods:
        txt_ab, pat_ab = saved_samples["малый алфавит (ab)"]
        txt_nat, pat_nat = saved_samples["естественно-подобный"]
        _, fp_ab = rabin_karp_false_positives(txt_ab, pat_ab, mod=mod)
        _, fp_nat = rabin_karp_false_positives(txt_nat, pat_nat, mod=mod)
        expected_fp = (TEXT_SIZE - 16 + 1) / mod
        col_rows.append(
            {
                "mod": float(mod),
                "expected": expected_fp,
                "fp_ab": float(fp_ab),
                "fp_nat": float(fp_nat),
            }
        )
        print(
            f"  mod={mod:>13,} | теория≈{expected_fp:>7.1f} | "
            f"ложных (ab)={fp_ab:>5} | ложных (естеств.)={fp_nat:>5}"
        )

    return main_res, ext_res, col_rows


# ---------------------------------------------------------------------------
# 4. Графики (сравнения и время по типам текстов + крайние случаи и коллизии)
# ---------------------------------------------------------------------------


def plot_results(
    main_res: dict[str, dict[int, dict[str, tuple[int, int, float]]]],
    ext_res: dict[str, dict[str, tuple[int, float]]],
    col_rows: list[dict[str, float]],
    out_dir: Path,
    variant: int,
) -> None:
    """Построить и сохранить графики сравнений, времени, крайних случаев и коллизий."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "\nmatplotlib не установлен — графики пропущены "
            "(pip install -r requirements.txt)"
        )
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    algos_cmp = [
        ("наивный", "#d62728"),
        ("КМП", "#1f77b4"),
        ("Рабин–Карп", "#ff7f0e"),
        ("БМ (плохой символ)", "#9467bd"),
        ("БМ (обе эвристики)", "#2ca02c"),
    ]
    algos_time = [*algos_cmp, ("str.find (эталон)", "#17becf")]
    text_names = list(main_res.keys())

    # 1. Сетка 2x2: сравнения символов и время по длинам шаблона и типам текстов.
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6))
    x_pos = list(range(len(PATTERN_LENGTHS)))

    for col, text_name in enumerate(text_names):
        ax_c = axes[0, col]
        ax_t = axes[1, col]

        w_c = 0.15
        for idx, (algo, color) in enumerate(algos_cmp):
            vals = [max(main_res[text_name][m][algo][1], 1) for m in PATTERN_LENGTHS]
            offs = [x + (idx - (len(algos_cmp) - 1) / 2) * w_c for x in x_pos]
            ax_c.bar(offs, vals, width=w_c, color=color, label=algo)

        ax_c.set_yscale("log")
        ax_c.set_ylim(50, 1.5e6)
        ax_c.set_xticks(x_pos)
        ax_c.set_xticklabels([f"m = {m}" for m in PATTERN_LENGTHS])
        ax_c.set_ylabel("сравнений символов (лог. шкала)")
        ax_c.set_title(f"Сравнения символов: {text_name}")
        ax_c.grid(True, axis="y", which="both", linewidth=0.35, alpha=0.7)
        ax_c.legend(fontsize=7.6, loc="upper right", ncol=2)

        w_t = 0.13
        for idx, (algo, color) in enumerate(algos_time):
            vals = [main_res[text_name][m][algo][2] * 1000 for m in PATTERN_LENGTHS]
            offs = [x + (idx - (len(algos_time) - 1) / 2) * w_t for x in x_pos]
            ax_t.bar(offs, vals, width=w_t, color=color, label=algo)

        ax_t.set_yscale("log")
        ax_t.set_ylim(0.01, 200)
        ax_t.set_xticks(x_pos)
        ax_t.set_xticklabels([f"m = {m}" for m in PATTERN_LENGTHS])
        ax_t.set_ylabel("время поиска, мс (лог. шкала)")
        ax_t.set_title(f"Время поиска (|T| = 100 000): {text_name}")
        ax_t.grid(True, axis="y", which="both", linewidth=0.35, alpha=0.7)
        ax_t.legend(fontsize=7.5, loc="upper right", ncol=2)

    fig.suptitle(
        f"ЛР 7 (вариант {variant}): сравнение КМП, Рабина–Карпа и Бойера–Мура",
        fontsize=12.5,
    )
    fig.tight_layout()
    main_path = out_dir / "lab07_comparisons_and_time.png"
    fig.savefig(main_path, dpi=150)
    plt.close(fig)

    # 2. Крайние случаи (слева) и коллизии Рабина–Карпа (справа).
    fig2, (ax_ext, ax_col) = plt.subplots(1, 2, figsize=(14.5, 5.2))

    case_names = list(ext_res.keys())
    x_ext = list(range(len(case_names)))
    ext_algos = [
        ("наивный", "#d62728"),
        ("КМП", "#1f77b4"),
        ("БМ (плохой символ)", "#9467bd"),
        ("БМ (обе эвристики)", "#2ca02c"),
    ]
    w_e = 0.18
    for idx, (algo, color) in enumerate(ext_algos):
        vals = [max(ext_res[c][algo][0], 1) for c in case_names]
        offs = [x + (idx - (len(ext_algos) - 1) / 2) * w_e for x in x_ext]
        ax_ext.bar(offs, vals, width=w_e, color=color, label=algo)

    ax_ext.set_yscale("log")
    ax_ext.set_ylim(500, 4e7)
    ax_ext.set_xticks(x_ext)
    ax_ext.set_xticklabels(case_names, fontsize=9)
    ax_ext.set_ylabel("число сравнений символов (лог. шкала)")
    ax_ext.set_title("Крайние случаи (|T| = 100 000, |P| = 64)")
    ax_ext.grid(True, axis="y", which="both", linewidth=0.35, alpha=0.7)
    ax_ext.legend(fontsize=8, loc="upper right")

    mods = [r["mod"] for r in col_rows]
    ax_col.plot(
        mods,
        [r["expected"] for r in col_rows],
        "--",
        color="black",
        linewidth=1.7,
        label="теория: (n - m + 1) / mod",
    )
    ax_col.plot(
        mods,
        [max(r["fp_ab"], 0.05) for r in col_rows],
        marker="o",
        color="#d62728",
        linewidth=1.8,
        label="факт: малый алфавит (ab)",
    )
    ax_col.plot(
        mods,
        [max(r["fp_nat"], 0.05) for r in col_rows],
        marker="s",
        color="#1f77b4",
        linewidth=1.8,
        label="факт: естественно-подобный",
    )
    ax_col.set_xscale("log")
    ax_col.set_yscale("log")
    ax_col.set_xlabel("модуль хеша mod")
    ax_col.set_ylabel("ложных совпадений хеша (0 показан как 0.05)")
    ax_col.set_title("Рабин–Карп: коллизии от модуля mod (m = 16)")
    ax_col.grid(True, which="both", linewidth=0.35, alpha=0.7)
    ax_col.legend(fontsize=8, loc="upper right")

    fig2.suptitle(
        f"ЛР 7 (вариант {variant}): крайние случаи эвристик и коллизии Рабина–Карпа",
        fontsize=12,
    )
    fig2.tight_layout()
    extra_path = out_dir / "lab07_extremes_and_collisions.png"
    fig2.savefig(extra_path, dpi=150)
    plt.close(fig2)

    print(f"\nГрафики сохранены:\n  {main_path}\n  {extra_path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="каталог для сохранения графиков (по умолчанию папка скрипта)",
    )
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="выполнить только самопроверку без замеров",
    )
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    print(f"ЛР 7 — вариант {args.variant}, seed = {seed}")

    self_check()
    if args.check_only:
        return

    main_res, ext_res, col_rows = run_benchmarks(seed)
    plot_results(main_res, ext_res, col_rows, args.out, args.variant)


if __name__ == "__main__":
    main()
