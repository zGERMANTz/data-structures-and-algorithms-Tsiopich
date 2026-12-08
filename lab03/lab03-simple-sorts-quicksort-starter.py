#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 3. Простые сортировки и QuickSort с рандомизацией опорного элемента.

Реализованы три простые сортировки со счётчиками сравнений и обменов/сдвигов
(bubble_sort, insertion_sort, selection_sort) и рандомизированный QuickSort
(трёхчастное разбиение Дейкстры, выбор опорного через rng.randrange,
хвостовая рекурсия по меньшей части, досортировка малых подмассивов вставками).

Выполняются:
- самопроверка инвариантов, граничных случаев, стабильности, счётчиков и сверка
  с эталоном sorted() (работает и под python -O без assert);
- демонстрация стабильности на парах (ключ, метка);
- сбор таблиц счётчиков сравнений и обменов/сдвигов;
- бенчмаркинг на трёх классах входов по методике docs/reproducibility.md;
- эксперимент по деградации детерминированного QuickSort и роли рандомизации;
- построение log-log графиков и графиков счётчиков/рандомизации.

Запуск:
    python lab03-simple-sorts-quicksort-starter.py --variant 20
"""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
import random
import statistics
import sys
import time
import traceback
from typing import Any, Callable


QUICK_SORT_CUTOFF = 16


class _KeyItem:
    """Обёртка элемента для сравнения строго по ключу (без tie-break по метке)."""

    __slots__ = ("key", "value")

    def __init__(self, key: Any, value: Any) -> None:
        self.key = key
        self.value = value

    def __lt__(self, other: _KeyItem) -> bool:
        return self.key < other.key

    def __le__(self, other: _KeyItem) -> bool:
        return self.key <= other.key

    def __gt__(self, other: _KeyItem) -> bool:
        return self.key > other.key

    def __ge__(self, other: _KeyItem) -> bool:
        return self.key >= other.key

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _KeyItem):
            return self.key == other.key
        return NotImplemented


# ---------------------------------------------------------------------------
# 1. Простые сортировки со счётчиками (сортируют КОПИЮ входа, вход не меняют)
#    Каждая функция возвращает кортеж: (отсортированный список,
#    число сравнений ключей, число обменов/перемещений элементов).
# ---------------------------------------------------------------------------


def bubble_sort(
    a: list,
    key: Callable[[Any], Any] | None = None,
) -> tuple[list, int, int]:
    """Сортировка пузырьком с флагом досрочного выхода.

    Сложность:
    - лучший случай (упорядоченный вход): Theta(n) — ровно n - 1 сравнений,
      0 обменов благодаря флагу swapped;
    - средний случай: Theta(n^2) сравнений и ~n(n - 1)/4 обменов;
    - худший случай (обратный порядок): Theta(n^2) — n(n - 1)/2 сравнений
      и обменов;
    - дополнительная память: O(1) (не считая копии входного списка);
    - стабильна (строгое неравенство '>' не меняет равные элементы местами).
    """
    if key is not None:
        wrapped = [_KeyItem(key(x), x) for x in a]
        sorted_wrapped, comparisons, swaps = bubble_sort(wrapped)
        return [item.value for item in sorted_wrapped], comparisons, swaps

    arr = list(a)
    n = len(arr)
    comparisons = 0
    swaps = 0
    for i in range(n - 1):
        swapped = False
        for j in range(n - 1 - i):
            comparisons += 1
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                swaps += 1
                swapped = True
        if not swapped:
            break
    return arr, comparisons, swaps


def insertion_sort(
    a: list,
    key: Callable[[Any], Any] | None = None,
) -> tuple[list, int, int]:
    """Сортировка вставками со счётчиком сравнений и сдвигов.

    Сложность:
    - лучший случай (упорядоченный вход): Theta(n) — n - 1 сравнений, 0 сдвигов;
    - средний случай: Theta(n^2) — ~n(n - 1)/4 сдвигов и сравнений;
    - худший случай (обратный порядок): Theta(n^2) — n(n - 1)/2 сравнений
      и сдвигов;
    - в общем случае время Theta(n + число инверсий);
    - дополнительная память: O(1) (не считая копии входа);
    - стабильна (сдвиг выполняется только при строгом arr[j] > x).
    """
    if key is not None:
        wrapped = [_KeyItem(key(x), x) for x in a]
        sorted_wrapped, comparisons, shifts = insertion_sort(wrapped)
        return [item.value for item in sorted_wrapped], comparisons, shifts

    arr = list(a)
    n = len(arr)
    comparisons = 0
    shifts = 0
    for i in range(1, n):
        x = arr[i]
        j = i - 1
        while j >= 0:
            comparisons += 1
            if arr[j] > x:
                arr[j + 1] = arr[j]
                shifts += 1
                j -= 1
            else:
                break
        arr[j + 1] = x
    return arr, comparisons, shifts


def selection_sort(
    a: list,
    key: Callable[[Any], Any] | None = None,
) -> tuple[list, int, int]:
    """Сортировка выбором со счётчиком сравнений и обменов.

    Сложность:
    - лучший, средний и худший случаи: всегда Theta(n^2) — внутренний цикл
      просматривает весь неотсортированный хвост независимо от порядка данных,
      выполняя ровно n(n - 1)/2 сравнений;
    - обменов не более n - 1 (обмен элемента с самим собой не выполняется);
    - дополнительная память: O(1) (не считая копии входа);
    - нестабильна (дальний обмен минимума с arr[i] нарушает порядок равных
      ключей).
    """
    if key is not None:
        wrapped = [_KeyItem(key(x), x) for x in a]
        sorted_wrapped, comparisons, swaps = selection_sort(wrapped)
        return [item.value for item in sorted_wrapped], comparisons, swaps

    arr = list(a)
    n = len(arr)
    comparisons = 0
    swaps = 0
    for i in range(n - 1):
        min_idx = i
        for j in range(i + 1, n):
            comparisons += 1
            if arr[j] < arr[min_idx]:
                min_idx = j
        if min_idx != i:
            arr[i], arr[min_idx] = arr[min_idx], arr[i]
            swaps += 1
    return arr, comparisons, swaps


# ---------------------------------------------------------------------------
# 2. QuickSort с рандомизированным опорным элементом
# ---------------------------------------------------------------------------


def _insertion_sort_range(arr: list, lo: int, hi: int) -> None:
    """Досортировка малого подмассива arr[lo..hi] вставками на месте."""
    for i in range(lo + 1, hi + 1):
        x = arr[i]
        j = i - 1
        while j >= lo and arr[j] > x:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = x


def _quicksort_3way(
    arr: list,
    lo: int,
    hi: int,
    rng: random.Random,
    cutoff: int,
) -> None:
    """In-place QuickSort: случайный пивот, 3-way разбиение, хвостовая рекурсия."""
    while hi - lo + 1 > cutoff:
        pivot = arr[rng.randrange(lo, hi + 1)]
        lt = lo
        i = lo
        gt = hi
        while i <= gt:
            if arr[i] < pivot:
                arr[lt], arr[i] = arr[i], arr[lt]
                lt += 1
                i += 1
            elif arr[i] > pivot:
                arr[i], arr[gt] = arr[gt], arr[i]
                gt -= 1
            else:
                i += 1
        # Рекурсия только по меньшей части, большая — в цикле: стек O(log n).
        if lt - lo < hi - gt:
            if lo < lt - 1:
                _quicksort_3way(arr, lo, lt - 1, rng, cutoff)
            lo = gt + 1
        else:
            if gt + 1 < hi:
                _quicksort_3way(arr, gt + 1, hi, rng, cutoff)
            hi = lt - 1

    if lo < hi:
        _insertion_sort_range(arr, lo, hi)


def quick_sort(
    a: list,
    rng: random.Random | None = None,
    key: Callable[[Any], Any] | None = None,
    cutoff: int = QUICK_SORT_CUTOFF,
) -> list:
    """QuickSort с выбором опорного через rng.randrange. Возвращает новый список.

    Сложность:
    - ожидаемая на любом входе (включая упорядоченный и обратный): Theta(n log n);
    - на массивах из равных ключей за счёт 3-way разбиения: Theta(n);
    - теоретический худший случай (крайне маловероятен при рандомизации): O(n^2);
    - глубина стека рекурсии: O(log n) даже в худшем случае благодаря рекурсии
      только по меньшей части;
    - нестабильна (дальние обмены при разбиении нарушают порядок равных ключей).

    rng передаётся снаружи, чтобы запуск был воспроизводим по seed варианта.
    """
    if rng is None:
        rng = random.Random()
    if key is not None:
        wrapped = [_KeyItem(key(x), x) for x in a]
        sorted_wrapped = quick_sort(wrapped, rng=rng, cutoff=cutoff)
        return [item.value for item in sorted_wrapped]

    arr = list(a)
    if len(arr) <= 1:
        return arr
    _quicksort_3way(arr, 0, len(arr) - 1, rng, max(1, cutoff))
    return arr


def quick_sort_counted(
    a: list,
    rng: random.Random | None = None,
    cutoff: int = QUICK_SORT_CUTOFF,
) -> tuple[list, int, int]:
    """QuickSort со счётчиками сравнений и обменов/сдвигов (для анализа)."""
    if rng is None:
        rng = random.Random()
    arr = list(a)
    if len(arr) <= 1:
        return arr, 0, 0

    comparisons = 0
    moves = 0

    def sort_range(lo: int, hi: int) -> None:
        nonlocal comparisons, moves
        while hi - lo + 1 > cutoff:
            pivot = arr[rng.randrange(lo, hi + 1)]
            lt = lo
            i = lo
            gt = hi
            while i <= gt:
                comparisons += 1
                if arr[i] < pivot:
                    if lt != i:
                        arr[lt], arr[i] = arr[i], arr[lt]
                        moves += 1
                    lt += 1
                    i += 1
                else:
                    comparisons += 1
                    if arr[i] > pivot:
                        if i != gt:
                            arr[i], arr[gt] = arr[gt], arr[i]
                            moves += 1
                        gt -= 1
                    else:
                        i += 1
            if lt - lo < hi - gt:
                if lo < lt - 1:
                    sort_range(lo, lt - 1)
                lo = gt + 1
            else:
                if gt + 1 < hi:
                    sort_range(gt + 1, hi)
                hi = lt - 1

        if lo < hi:
            for idx in range(lo + 1, hi + 1):
                x = arr[idx]
                j = idx - 1
                while j >= lo:
                    comparisons += 1
                    if arr[j] > x:
                        arr[j + 1] = arr[j]
                        moves += 1
                        j -= 1
                    else:
                        break
                arr[j + 1] = x

    sort_range(0, len(arr) - 1)
    return arr, comparisons, moves


def quick_sort_deterministic_lomuto(a: list) -> list:
    """Детерминированный QuickSort (Ломуто, опорный a[hi], явный стек).

    Используется исключительно в эксперименте для демонстрации деградации
    до O(n^2) на упорядоченных, обратных и состоящих из равных элементов входах.
    """
    arr = list(a)
    if len(arr) <= 1:
        return arr
    stack = [(0, len(arr) - 1)]
    while stack:
        lo, hi = stack.pop()
        while lo < hi:
            pivot = arr[hi]
            i = lo
            for j in range(lo, hi):
                if arr[j] < pivot:
                    arr[i], arr[j] = arr[j], arr[i]
                    i += 1
            arr[i], arr[hi] = arr[hi], arr[i]
            # Кладём большую часть в стек, меньшую продолжаем в цикле.
            if i - lo < hi - i:
                if i + 1 < hi:
                    stack.append((i + 1, hi))
                hi = i - 1
            else:
                if lo < i - 1:
                    stack.append((lo, i - 1))
                lo = i + 1
    return arr


# ---------------------------------------------------------------------------
# 3. Демонстрация стабильности на парах (ключ, метка)
# ---------------------------------------------------------------------------


def _labels_by_key(pairs: list[tuple[int, str]]) -> dict[int, list[str]]:
    """Группировка меток по ключу в порядке их следования в списке."""
    grouped: dict[int, list[str]] = {}
    for k, label in pairs:
        grouped.setdefault(k, []).append(label)
    return grouped


def _is_stable_result(
    original: list[tuple[int, str]],
    sorted_pairs: list[tuple[int, str]],
) -> bool:
    """Проверка: совпадает ли порядок меток для каждого ключа с исходным."""
    return _labels_by_key(original) == _labels_by_key(sorted_pairs)


def stability_demo(seed: int = 50) -> None:
    """Показать, какие из четырёх сортировок стабильны на парах (ключ, метка).

    Проверяются два набора:
    1) классический малый пример из задания [(2, 'a'), (1, 'b'), (2, 'c'), (1, 'd')];
    2) расширенный набор из 24 пар (больше порога вставок QuickSort = 16),
       чтобы сработало разбиение QuickSort и проявилась его нестабильность.
    """
    print("\n=== Демонстрация стабильности на парах (ключ, метка) ===")

    small_pairs: list[tuple[int, str]] = [(2, "a"), (1, "b"), (2, "c"), (1, "d")]
    print(f"\nНабор 1 (классический, n={len(small_pairs)}): {small_pairs}")
    print(f"Исходный порядок меток по ключам: {_labels_by_key(small_pairs)}")

    sorters = [
        ("bubble_sort", lambda p: bubble_sort(p, key=lambda x: x[0])[0]),
        ("insertion_sort", lambda p: insertion_sort(p, key=lambda x: x[0])[0]),
        ("selection_sort", lambda p: selection_sort(p, key=lambda x: x[0])[0]),
        (
            "quick_sort",
            lambda p: quick_sort(p, rng=random.Random(seed), key=lambda x: x[0]),
        ),
    ]
    for name, fn in sorters:
        res = fn(list(small_pairs))
        stable = _is_stable_result(small_pairs, res)
        status = "порядок сохранён" if stable else "ПОРЯДОК НАРУШЕН (нестабильна)"
        note = " (n<=16 -> ветка вставок)" if name == "quick_sort" and stable else ""
        print(f"  {name:<15} -> {res}  [{status}{note}]")

    keys_pattern = [3, 1, 2, 1, 3, 2, 2, 1, 3, 1, 2, 3] * 2
    large_pairs = [(k, f"m{idx:02d}") for idx, k in enumerate(keys_pattern)]
    orig_groups = _labels_by_key(large_pairs)
    print(
        f"\nНабор 2 (расширенный, n={len(large_pairs)} > порога {QUICK_SORT_CUTOFF}, "
        "ключи {1, 2, 3}):"
    )
    print(f"Исходные метки ключа 1: {orig_groups[1]}")
    print(f"Исходные метки ключа 2: {orig_groups[2]}")
    print(f"Исходные метки ключа 3: {orig_groups[3]}")
    for name, fn in sorters:
        res = fn(list(large_pairs))
        groups = _labels_by_key(res)
        stable = orig_groups == groups
        verdict = "СТАБИЛЬНА" if stable else "НЕСТАБИЛЬНА"
        print(f"  {name:<15} -> {verdict}")
        if not stable:
            for k in sorted(orig_groups):
                if groups[k] != orig_groups[k]:
                    print(f"    ключ {k}: было {orig_groups[k]}")
                    print(f"            стало {groups[k]}")
                    break


# ---------------------------------------------------------------------------
# 4. Классы входов (данные по варианту, детерминированно по seed)
# ---------------------------------------------------------------------------


def make_inputs(n: int, seed: int) -> dict[str, list[int]]:
    """Три класса входов размера n: упорядоченный, случайный, обратный."""
    rng = random.Random(seed + n)  # свой поток для каждого размера
    data = [rng.randint(-1_000_000, 1_000_000) for _ in range(n)]
    return {
        "упорядоченный": sorted(data),
        "случайный": data,
        "обратный": sorted(data, reverse=True),
    }


# ---------------------------------------------------------------------------
# 5. Верификация (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------

ALGORITHMS = {
    "bubble_sort": lambda a: bubble_sort(a)[0],
    "insertion_sort": lambda a: insertion_sort(a)[0],
    "selection_sort": lambda a: selection_sort(a)[0],
    "quick_sort": lambda a: quick_sort(a, random.Random(0)),
}


def is_sorted(a: list) -> bool:
    """Инвариант 1: неубывающий порядок элементов."""
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


def count_inversions(a: list) -> int:
    """Точное число инверсий (i < j, a[i] > a[j]) для проверки счётчиков."""
    inversions = 0
    n = len(a)
    for i in range(n):
        for j in range(i + 1, n):
            if a[i] > a[j]:
                inversions += 1
    return inversions


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def check_algorithm(fn: Callable[[list], list]) -> None:
    """Граничные случаи, инварианты сортировки и сверка с эталоном sorted()."""
    boundary = [
        [],                              # пустой массив
        [7],                             # один элемент
        [2, 1],                          # два элемента (обратный порядок)
        [1, 2],                          # два элемента (упорядоченный)
        [5, 5, 5, 5],                    # все элементы равны
        [1, 2, 3, 4, 5],                 # уже отсортирован
        [5, 4, 3, 2, 1],                 # обратный порядок
        [-10, 0, -10, 5, -3, 5, 0, -1],  # отрицательные числа и дубликаты
    ]
    for a in boundary:
        original = list(a)
        res = fn(original)
        expect(original == a, f"функция изменила входной список {a}")
        expect(
            isinstance(res, list),
            f"на {a} возвращён {type(res).__name__}, а не список",
        )
        expect(is_sorted(res), f"нарушен порядок на {a}: получено {res}")
        expect(
            Counter(res) == Counter(a),
            f"не перестановка входа {a}: получено {res}",
        )

    # Сверка с эталоном из стандартной библиотеки на сотнях случайных входов.
    rng = random.Random(0)
    for _ in range(300):
        a = [rng.randint(-100, 100) for _ in range(rng.randint(0, 80))]
        original = list(a)
        res = fn(original)
        expect(original == a, "функция мутировала случайный входной список")
        expect(res == sorted(a), f"расходится с sorted() на {a}: получено {res}")


def check_counters() -> None:
    """Сверка счётчиков простых сортировок с теоретическими формулами."""
    # Проверка из заготовки: выбор на 5 элементах -> ровно 5*4/2 = 10 сравнений.
    _, comparisons, swaps = selection_sort([3, 1, 2, 5, 4])
    expect(
        comparisons == 10,
        f"selection_sort: неверный счётчик сравнений — {comparisons}, ожидалось 10",
    )
    expect(swaps <= 4, f"selection_sort: обменов {swaps} > n - 1")

    # Контрольный массив из Лекции 3 (Разбор 1): [5, 2, 4, 6, 1, 3], 9 инверсий.
    sample = [5, 2, 4, 6, 1, 3]
    _, b_cmp, b_swp = bubble_sort(sample)
    expect(
        (b_cmp, b_swp) == (15, 9),
        f"bubble_sort на {sample}: получено ({b_cmp}, {b_swp}), ожидалось (15, 9)",
    )
    _, i_cmp, i_shf = insertion_sort(sample)
    expect(
        (i_cmp, i_shf) == (12, 9),
        f"insertion_sort на {sample}: получено ({i_cmp}, {i_shf}), ожидалось (12, 9)",
    )
    _, s_cmp, s_swp = selection_sort(sample)
    expect(
        (s_cmp, s_swp) == (15, 3),
        f"selection_sort на {sample}: получено ({s_cmp}, {s_swp}), ожидалось (15, 3)",
    )

    # Краевые классы: упорядоченный и обратный входы размера n = 20.
    n = 20
    asc = list(range(n))
    desc = list(range(n, 0, -1))
    pair_count = n * (n - 1) // 2

    _, b_cmp, b_swp = bubble_sort(asc)
    expect(
        (b_cmp, b_swp) == (n - 1, 0),
        f"bubble_sort(asc): ({b_cmp}, {b_swp}) != ({n - 1}, 0)",
    )
    _, b_cmp, b_swp = bubble_sort(desc)
    expect(
        (b_cmp, b_swp) == (pair_count, pair_count),
        f"bubble_sort(desc): ({b_cmp}, {b_swp}) != ({pair_count}, {pair_count})",
    )

    _, i_cmp, i_shf = insertion_sort(asc)
    expect(
        (i_cmp, i_shf) == (n - 1, 0),
        f"insertion_sort(asc): ({i_cmp}, {i_shf}) != ({n - 1}, 0)",
    )
    _, i_cmp, i_shf = insertion_sort(desc)
    expect(
        (i_cmp, i_shf) == (pair_count, pair_count),
        f"insertion_sort(desc): ({i_cmp}, {i_shf}) != ({pair_count}, {pair_count})",
    )

    _, s_cmp, s_swp = selection_sort(asc)
    expect(
        (s_cmp, s_swp) == (pair_count, 0),
        f"selection_sort(asc): ({s_cmp}, {s_swp}) != ({pair_count}, 0)",
    )
    _, s_cmp, s_swp = selection_sort(desc)
    expect(
        (s_cmp, s_swp) == (pair_count, n // 2),
        f"selection_sort(desc): ({s_cmp}, {s_swp}) != ({pair_count}, {n // 2})",
    )

    # Инвариант числа обменов/сдвигов == число инверсий на случайных массивах.
    rng = random.Random(42)
    for _ in range(30):
        arr = [rng.randint(-50, 50) for _ in range(rng.randint(0, 35))]
        inv = count_inversions(arr)
        _, _, b_swp = bubble_sort(arr)
        _, _, i_shf = insertion_sort(arr)
        _, s_cmp, s_swp = selection_sort(arr)
        expect(b_swp == inv, f"bubble_sort: обменов {b_swp} != инверсий {inv}")
        expect(i_shf == inv, f"insertion_sort: сдвигов {i_shf} != инверсий {inv}")
        expect(
            s_cmp == len(arr) * (len(arr) - 1) // 2,
            f"selection_sort: сравнений {s_cmp} != n(n-1)/2",
        )
        expect(s_swp <= max(0, len(arr) - 1), "selection_sort: обменов > n - 1")


def check_stability() -> None:
    """Проверка стабильности пузырька/вставок и нестабильности выбора/QuickSort."""
    rng = random.Random(123)
    for _ in range(100):
        size = rng.randint(0, 40)
        pairs = [(rng.randint(0, 5), f"t{i}") for i in range(size)]
        b_res, _, _ = bubble_sort(pairs, key=lambda p: p[0])
        i_res, _, _ = insertion_sort(pairs, key=lambda p: p[0])
        expect(
            _is_stable_result(pairs, b_res),
            f"bubble_sort нарушила стабильность на {pairs}",
        )
        expect(
            _is_stable_result(pairs, i_res),
            f"insertion_sort нарушила стабильность на {pairs}",
        )

    classic = [(2, "a"), (1, "b"), (2, "c"), (1, "d")]
    sel_res, _, _ = selection_sort(classic, key=lambda p: p[0])
    expect(
        not _is_stable_result(classic, sel_res),
        "selection_sort должна быть нестабильной на классическом контрпримере",
    )

    large_pairs = [
        (k, f"m{i}") for i, k in enumerate([3, 1, 2, 1, 3, 2, 2, 1, 3, 1, 2, 3] * 2)
    ]
    qs_res = quick_sort(large_pairs, rng=random.Random(50), key=lambda p: p[0])
    expect(
        not _is_stable_result(large_pairs, qs_res),
        "quick_sort должна проявить нестабильность на 24 парах с повторами",
    )


def check_quicksort_traps() -> None:
    """Проверка QuickSort на типовых ловушках (упорядоченный вход, равные ключи)."""
    n = 5_000
    traps = {
        "отсортированный": list(range(n)),
        "обратный": list(range(n, 0, -1)),
        "все равны": [42] * n,
        "много дубликатов": [i % 5 for i in range(n)],
    }
    for label, data in traps.items():
        res = quick_sort(data, rng=random.Random(50))
        expect(
            res == sorted(data),
            f"quick_sort ошибся на ловушке '{label}' (n={n})",
        )
    # Проверка воспроизводимости по внешнему rng и корректности counted-версии.
    sample = [random.Random(50).randint(-1000, 1000) for _ in range(300)]
    r1 = quick_sort(sample, rng=random.Random(50))
    r2 = quick_sort(sample, rng=random.Random(50))
    r3, q_cmp, _ = quick_sort_counted(sample, rng=random.Random(50))
    expect(r1 == r2 == r3 == sorted(sample), "quick_sort не воспроизводим")
    expect(q_cmp > 0, "quick_sort_counted не считает сравнения")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = [
        (name, lambda fn=fn: check_algorithm(fn)) for name, fn in ALGORITHMS.items()
    ]
    checks.append(("счётчики", check_counters))
    checks.append(("стабильность", check_stability))
    checks.append(("ловушки QuickSort", check_quicksort_traps))

    failed = 0
    print("self_check:")
    for name, check in checks:
        try:
            check()
        except NotImplementedError as err:
            where = traceback.extract_tb(err.__traceback__)[-1].name
            print(f"  {name}: не реализовано — {where} (TODO)")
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
# 6. Бенчмарк и сбор счётчиков (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES_QUADRATIC = [250, 500, 1_000, 2_000, 4_000]       # 5 размеров, шаг ×2
SIZES_QUICK = [1_000, 3_000, 10_000, 30_000, 100_000]   # для QuickSort
SIZES_COUNTERS = [250, 500, 1_000, 2_000, 4_000]        # для таблиц счётчиков
SIZES_DEGRADATION = [250, 500, 1_000, 2_000, 4_000]     # детерм. vs random QS
INPUT_CLASSES = ("упорядоченный", "случайный", "обратный")
REPEATS = 5


def _warmup_cpu(seconds: float = 1.0) -> None:
    """Короткий прогрев CPU, чтобы стабилизировать частоту до начала замеров."""
    deadline = time.perf_counter() + seconds
    acc = 0
    while time.perf_counter() < deadline:
        acc = (acc + 1) & 0xFFFF


def bench(fn: Callable[[list], Any], data: list) -> float:
    """Медиана времени выполнения fn(копия data) по REPEATS запускам, с прогревом.

    Для очень быстрых вызовов (< 5 мс, например упорядоченный вход или малые n)
    выполняется пакет из нескольких запусков с делением времени на размер пакета,
    чтобы устранить шум системного таймера и планировщика ОС.
    """
    t0 = time.perf_counter()
    fn(list(data))  # прогрев — не учитывается
    t_warm = time.perf_counter() - t0

    loops = 1
    if t_warm < 0.005:
        loops = max(1, min(100, int(0.015 / max(t_warm, 1e-6))))

    times = []
    for _ in range(REPEATS):
        copies = [list(data) for _ in range(loops)]
        t_start = time.perf_counter()
        for arg in copies:
            fn(arg)
        times.append((time.perf_counter() - t_start) / loops)
    return statistics.median(times)


def log_log_slope(points: list[tuple[int, float]]) -> float:
    """Оценка показателя степени k по МНК в координатах (ln n, ln t)."""
    xs = [math.log(n) for n, t in points if t > 0]
    ys = [math.log(t) for _, t in points if t > 0]
    if len(xs) < 2:
        return float("nan")
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else float("nan")


def collect_counters(seed: int) -> dict[str, dict[str, list[tuple[int, int, int]]]]:
    """Сбор таблиц сравнений и обменов/сдвигов для всех сортировок."""
    counted_algos = [
        ("bubble_sort", bubble_sort),
        ("insertion_sort", insertion_sort),
        ("selection_sort", selection_sort),
        ("quick_sort", lambda a: quick_sort_counted(a, random.Random(seed))),
    ]
    data_out: dict[str, dict[str, list[tuple[int, int, int]]]] = {
        name: {cls: [] for cls in INPUT_CLASSES} for name, _ in counted_algos
    }

    print("\n=== Таблицы счётчиков операций (сравнения / обмены или сдвиги) ===")
    for n in SIZES_COUNTERS:
        inputs = make_inputs(n, seed)
        print(f"\nРазмер n = {n}:")
        print(
            f"  {'Алгоритм':<15} {'Класс входа':<14} "
            f"{'Сравнений':>12} {'Обменов/сдвигов':>16}"
        )
        for name, fn in counted_algos:
            for cls in INPUT_CLASSES:
                _, comps, moves = fn(inputs[cls])
                data_out[name][cls].append((n, comps, moves))
                print(f"  {name:<15} {cls:<14} {comps:>12,} {moves:>16,}")
    return data_out


def run_benchmarks(
    seed: int,
) -> tuple[
    dict[str, dict[str, list[tuple[int, float]]]],
    dict[str, list[tuple[int, float]]],
]:
    """Замеры всех алгоритмов на трёх классах входов + эксперимент QuickSort."""
    plans = [
        ("bubble_sort", ALGORITHMS["bubble_sort"], SIZES_QUADRATIC),
        ("insertion_sort", ALGORITHMS["insertion_sort"], SIZES_QUADRATIC),
        ("selection_sort", ALGORITHMS["selection_sort"], SIZES_QUADRATIC),
        ("quick_sort", lambda a: quick_sort(a, random.Random(seed)), SIZES_QUICK),
    ]
    results: dict[str, dict[str, list[tuple[int, float]]]] = {
        name: {cls: [] for cls in INPUT_CLASSES} for name, _, _ in plans
    }

    # Предварительная генерация общих входов (одинаковые данные для честного сравнения).
    all_sizes = sorted(set(SIZES_QUADRATIC) | set(SIZES_QUICK))
    inputs_cache = {n: make_inputs(n, seed) for n in all_sizes}

    _warmup_cpu(1.0)
    print("\n=== Бенчмарки (медиана по 5 повторам с прогревом) ===")
    for name, fn, sizes in plans:
        print(f"\n{name}:")
        for n in sizes:
            for cls in INPUT_CLASSES:
                elapsed = bench(fn, inputs_cache[n][cls])
                results[name][cls].append((n, elapsed))
                print(f"  n={n:>7}  вход={cls:<13} t={elapsed:.6f} c")
        print("  Эмпирические наклоны (log-log):")
        for cls in INPUT_CLASSES:
            slope = log_log_slope(results[name][cls])
            print(f"    {cls:<14}: наклон = {slope:.3f}")

    # Эксперимент: эффект рандомизации пивота и 3-way разбиения QuickSort.
    degrad: dict[str, list[tuple[int, float]]] = {
        "QuickSort дет. Ломуто (упоряд.)": [],
        "QuickSort дет. Ломуто (все равны)": [],
        "QuickSort дет. Ломуто (случ.)": [],
        "QuickSort ранд. 3-way (упоряд.)": [],
        "QuickSort ранд. 3-way (все равны)": [],
        "QuickSort ранд. 3-way (случ.)": [],
    }

    def qs_rand(a: list) -> list:
        return quick_sort(a, random.Random(seed))

    print("\n=== Эксперимент: детерминированный Ломуто vs рандомизированный 3-way ===")
    for n in SIZES_DEGRADATION:
        asc = inputs_cache[n]["упорядоченный"]
        rnd = inputs_cache[n]["случайный"]
        eq = [7] * n

        t_det_asc = bench(quick_sort_deterministic_lomuto, asc)
        t_det_eq = bench(quick_sort_deterministic_lomuto, eq)
        t_det_rnd = bench(quick_sort_deterministic_lomuto, rnd)
        t_rnd_asc = bench(qs_rand, asc)
        t_rnd_eq = bench(qs_rand, eq)
        t_rnd_rnd = bench(qs_rand, rnd)

        degrad["QuickSort дет. Ломуто (упоряд.)"].append((n, t_det_asc))
        degrad["QuickSort дет. Ломуто (все равны)"].append((n, t_det_eq))
        degrad["QuickSort дет. Ломуто (случ.)"].append((n, t_det_rnd))
        degrad["QuickSort ранд. 3-way (упоряд.)"].append((n, t_rnd_asc))
        degrad["QuickSort ранд. 3-way (все равны)"].append((n, t_rnd_eq))
        degrad["QuickSort ранд. 3-way (случ.)"].append((n, t_rnd_rnd))

        print(
            f"  n={n:>5} | дет. упоряд={t_det_asc:.5f}с  дет. равны={t_det_eq:.5f}с  "
            f"дет. случ={t_det_rnd:.5f}с | ранд. упоряд={t_rnd_asc:.5f}с  "
            f"ранд. равны={t_rnd_eq:.5f}с  ранд. случ={t_rnd_rnd:.5f}с"
        )
    print("  Наклоны (log-log) в эксперименте QuickSort:")
    for label, pts in degrad.items():
        print(f"    {label:<36}: наклон = {log_log_slope(pts):.3f}")

    return results, degrad


# ---------------------------------------------------------------------------
# 7. Графики (log-log по классам входов + счётчики и рандомизация QuickSort)
# ---------------------------------------------------------------------------


def plot_results(
    results: dict[str, dict[str, list[tuple[int, float]]]],
    counters: dict[str, dict[str, list[tuple[int, int, int]]]],
    degrad: dict[str, list[tuple[int, float]]],
    out_dir: Path,
    variant: int,
) -> None:
    """Построить и сохранить графики бенчмарков, счётчиков и QuickSort."""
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

    # 1. Log-log графики времени по трём классам входов.
    algo_styles = {
        "bubble_sort": ("o", "#d62728"),
        "insertion_sort": ("s", "#1f77b4"),
        "selection_sort": ("^", "#2ca02c"),
        "quick_sort": ("D", "#9467bd"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    for ax, cls in zip(axes, INPUT_CLASSES):
        for name, (marker, color) in algo_styles.items():
            pts = results[name][cls]
            ns = [p[0] for p in pts]
            ts = [p[1] for p in pts]
            slope = log_log_slope(pts)
            ax.plot(
                ns,
                ts,
                marker=marker,
                color=color,
                linewidth=1.8,
                label=f"{name} (k≈{slope:.2f})",
            )

        # Ориентиры наклонов O(n), O(n log n), O(n^2) для визуальной сверки.
        q_lo, q_hi = SIZES_QUADRATIC[0], SIZES_QUADRATIC[-1]
        qs_lo, qs_hi = SIZES_QUICK[0], SIZES_QUICK[-1]
        sel_t0 = results["selection_sort"][cls][0][1]
        qs_t0 = results["quick_sort"][cls][0][1]

        ref_n2 = [sel_t0 * (x / q_lo) ** 2 for x in [q_lo, q_hi]]
        ref_nlogn = [
            qs_t0 * (x * math.log2(x)) / (qs_lo * math.log2(qs_lo))
            for x in [qs_lo, qs_hi]
        ]
        ref_n1 = [
            results["insertion_sort"]["упорядоченный"][0][1] * (x / q_lo)
            for x in [q_lo, q_hi]
        ]

        ax.plot(
            [q_lo, q_hi],
            ref_n2,
            "--",
            color="grey",
            alpha=0.65,
            label="ориентир O(n²)",
        )
        ax.plot(
            [qs_lo, qs_hi],
            ref_nlogn,
            ":",
            color="black",
            alpha=0.65,
            label="ориентир O(n log n)",
        )
        if cls == "упорядоченный":
            ax.plot(
                [q_lo, q_hi],
                ref_n1,
                "-.",
                color="teal",
                alpha=0.65,
                label="ориентир O(n)",
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"Вход: {cls}")
        ax.set_xlabel("размер массива n")
        ax.grid(True, which="both", linewidth=0.35, alpha=0.7)
        ax.legend(fontsize=8, loc="upper left")

    axes[0].set_ylabel("медианное время, с")
    fig.suptitle(
        f"ЛР 3 (вариант {variant}): сравнение сортировок в log-log осях по классам входов",
        fontsize=12,
    )
    fig.tight_layout()
    loglog_path = out_dir / "lab03_loglog_by_class.png"
    fig.savefig(loglog_path, dpi=150)
    plt.close(fig)

    # 2. График счётчиков операций (при n=4000) и эксперимента QuickSort.
    fig2, (ax_cnt, ax_qs) = plt.subplots(1, 2, figsize=(14.5, 5.2))

    target_n = SIZES_COUNTERS[-1]
    algos_simple = ["bubble_sort", "insertion_sort", "selection_sort"]
    short_cls_map = {
        "упорядоченный": "упор.",
        "случайный": "случ.",
        "обратный": "обр.",
    }
    short_algo_map = {
        "bubble_sort": "bub",
        "insertion_sort": "ins",
        "selection_sort": "sel",
    }

    def _fmt_count(val: int) -> str:
        if val == 0:
            return "0"
        if val >= 1_000_000:
            return f"{val / 1e6:.1f}M"
        if val >= 1_000:
            return f"{val / 1e3:.1f}K"
        return str(val)

    x_labels = []
    comp_vals = []
    move_vals = []
    for cls in INPUT_CLASSES:
        for algo in algos_simple:
            _, comps, moves = counters[algo][cls][-1]
            x_labels.append(f"{short_algo_map[algo]}\n({short_cls_map[cls]})")
            comp_vals.append(comps)
            move_vals.append(moves)

    xs = list(range(len(x_labels)))
    width = 0.38
    bars_cmp = ax_cnt.bar(
        [x - width / 2 for x in xs],
        [max(v, 1) for v in comp_vals],
        width=width,
        color="#1f77b4",
        label="Сравнения",
    )
    bars_mov = ax_cnt.bar(
        [x + width / 2 for x in xs],
        [max(v, 1) for v in move_vals],
        width=width,
        color="#ff7f0e",
        label="Обмены / сдвиги",
    )
    for bar, raw in zip(bars_cmp, comp_vals):
        ax_cnt.text(
            bar.get_x() + bar.get_width() / 2,
            max(raw, 1) * 1.18,
            _fmt_count(raw),
            ha="center",
            va="bottom",
            fontsize=6.5,
            rotation=0,
        )
    for bar, raw in zip(bars_mov, move_vals):
        ax_cnt.text(
            bar.get_x() + bar.get_width() / 2,
            max(raw, 1) * 1.18,
            _fmt_count(raw),
            ha="center",
            va="bottom",
            fontsize=6.5,
            rotation=0,
        )
    ax_cnt.set_yscale("log")
    ax_cnt.set_ylim(1, max(comp_vals) * 4.5)
    ax_cnt.set_xticks(xs)
    ax_cnt.set_xticklabels(x_labels, fontsize=8)
    ax_cnt.set_ylabel("число операций (лог. шкала)")
    ax_cnt.set_title(f"Счётчики простых сортировок (n = {target_n})")
    ax_cnt.grid(True, axis="y", which="both", linewidth=0.35, alpha=0.7)
    ax_cnt.legend(fontsize=8, loc="upper left")

    qs_styles = {
        "QuickSort дет. Ломуто (упоряд.)": ("o", "-", "#d62728"),
        "QuickSort дет. Ломуто (все равны)": ("s", "--", "#ff7f0e"),
        "QuickSort дет. Ломуто (случ.)": ("^", ":", "#8c564b"),
        "QuickSort ранд. 3-way (упоряд.)": ("D", "-", "#9467bd"),
        "QuickSort ранд. 3-way (все равны)": ("v", "--", "#2ca02c"),
        "QuickSort ранд. 3-way (случ.)": ("P", ":", "#1f77b4"),
    }
    for label, pts in degrad.items():
        marker, ls, color = qs_styles[label]
        slope = log_log_slope(pts)
        ax_qs.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            marker=marker,
            linestyle=ls,
            color=color,
            linewidth=1.7,
            label=f"{label} (k≈{slope:.2f})",
        )
    ax_qs.set_xscale("log")
    ax_qs.set_yscale("log")
    ax_qs.set_xlabel("размер массива n")
    ax_qs.set_ylabel("медианное время, с")
    ax_qs.set_title("Эффект рандомизации пивота и 3-way разбиения QuickSort")
    ax_qs.grid(True, which="both", linewidth=0.35, alpha=0.7)
    ax_qs.legend(fontsize=7.5, loc="upper left")

    fig2.tight_layout()
    extra_path = out_dir / "lab03_counters_and_quicksort.png"
    fig2.savefig(extra_path, dpi=150)
    plt.close(fig2)

    print(f"\nГрафики сохранены:\n  {loglog_path}\n  {extra_path}")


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
        help="выполнить только самопроверку и демонстрацию стабильности без замеров",
    )
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    print(f"ЛР 3 — вариант {args.variant}, seed = {seed}")

    self_check()
    stability_demo(seed)
    if args.check_only:
        return

    counters = collect_counters(seed)
    results, degrad = run_benchmarks(seed)
    plot_results(results, counters, degrad, args.out, args.variant)


if __name__ == "__main__":
    main()
