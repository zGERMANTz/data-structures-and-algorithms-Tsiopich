#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 4. MergeSort, Counting, Radix и HeapSort: оценка производительности.

Реализованы четыре алгоритма сортировки:
- merge_sort (стабильное слияние: при равенстве ключей берётся левый элемент);
- counting_sort (устойчивый вариант с префиксными суммами и обходом с конца);
- radix_sort_lsd (поразрядная сортировка по основанию 10 поверх устойчивого прохода);
- heap_sort (in-place max-heap через sift_down, построение кучи за O(n)).
Также перенесена собственная реализация рандомизированного 3-way quick_sort из ЛР 3.

Выполняются:
- самопроверка инвариантов, стабильности merge/counting/radix, свойства кучи,
  граничных случаев и сверка с sorted() (без assert, работает и под python -O);
- демонстрация роли устойчивости внутреннего прохода в RadixSort LSD;
- бенчмарк всех шести сортировок на пяти распределениях и диапазонах ключей;
- эксперимент зависимости времени и памяти CountingSort от диапазона ключей k;
- построение log-log графиков и графика ограничений CountingSort.

Запуск:
    python lab04-mergesort-linear-heapsort-starter.py --variant 20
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


def _identity(x: Any) -> Any:
    """Тождественная функция ключа по умолчанию для merge_sort."""
    return x


# ---------------------------------------------------------------------------
# 1. Сортировки (реализуются вручную; sorted() используется только как эталон)
# ---------------------------------------------------------------------------


def merge(
    left: list,
    right: list,
    key: Callable[[Any], Any] = _identity,
) -> list:
    """Стабильное слияние двух отсортированных списков в новый список.

    Стабильность: при равенстве ключей (<=) элемент из left идёт раньше,
    что сохраняет исходный взаимный порядок элементов с равными ключами.
    Сложность: Theta(len(left) + len(right)) по времени и дополнительной памяти.
    """
    out: list = []
    i = 0
    j = 0
    n_left = len(left)
    n_right = len(right)

    if key is _identity:
        while i < n_left and j < n_right:
            if left[i] <= right[j]:
                out.append(left[i])
                i += 1
            else:
                out.append(right[j])
                j += 1
    else:
        while i < n_left and j < n_right:
            if key(left[i]) <= key(right[j]):
                out.append(left[i])
                i += 1
            else:
                out.append(right[j])
                j += 1

    if i < n_left:
        out.extend(left[i:])
    if j < n_right:
        out.extend(right[j:])
    return out


def merge_sort(a: list, key: Callable[[Any], Any] = _identity) -> list:
    """MergeSort: возвращает новый отсортированный список.

    Сложность:
    - лучший, средний и худший случаи: всегда Theta(n log n) — массив делится
      строго пополам, вырожденных разбиений не бывает;
    - дополнительная память: Theta(n) на буферы слияния + O(log n) стек;
    - стабильна благодаря условию '<=' при слиянии.
    """
    n = len(a)
    if n <= 1:
        return list(a)
    mid = n // 2
    left = merge_sort(a[:mid], key=key)
    right = merge_sort(a[mid:], key=key)
    return merge(left, right, key=key)


def counting_sort(
    a: list,
    key_max: int,
    key: Callable[[Any], int] | None = None,
) -> list:
    """Устойчивая сортировка подсчётом: ключи — целые из диапазона [0, key_max].

    Схема: массив счётчиков -> префиксные суммы -> расстановка с конца входа.
    Сложность:
    - время: Theta(n + k), где k = key_max + 1 (размер диапазона ключей);
    - дополнительная память: Theta(n + k) (выходной массив + массив счётчиков);
    - стабильна благодаря обходу входного массива в обратном порядке;
    - ограничение: применима только к целым ключам малого диапазона (k = O(n)).
    """
    if key_max < 0:
        raise ValueError("key_max должен быть неотрицательным")
    n = len(a)
    if n == 0:
        return []

    k = key_max + 1
    count = [0] * k

    if key is None:
        for x in a:
            count[x] += 1
        for v in range(1, k):
            count[v] += count[v - 1]
        out = [0] * n
        for x in reversed(a):
            count[x] -= 1
            out[count[x]] = x
        return out

    for x in a:
        count[key(x)] += 1
    for v in range(1, k):
        count[v] += count[v - 1]
    out_any: list[Any] = [None] * n
    for x in reversed(a):
        idx = key(x)
        count[idx] -= 1
        out_any[count[idx]] = x
    return out_any


def _radix_counting_pass(arr: list[int], exp: int, stable: bool = True) -> list[int]:
    """Один поразрядный проход подсчётом по десятичной цифре (x // exp) % 10.

    Флаг stable=False используется только в демонстрации/тесте, чтобы показать,
    как неустойчивый обход (слева направо) разрушает порядок младших разрядов.
    """
    n = len(arr)
    count = [0] * 10
    for x in arr:
        count[(x // exp) % 10] += 1
    for digit in range(1, 10):
        count[digit] += count[digit - 1]

    out = [0] * n
    iterable = reversed(arr) if stable else arr
    for x in iterable:
        digit = (x // exp) % 10
        count[digit] -= 1
        out[count[digit]] = x
    return out


def radix_sort_lsd(a: list[int]) -> list[int]:
    """RadixSort LSD по десятичным разрядам, неотрицательные целые.

    Поверх устойчивой поразрядной counting-сортировки: от младшего разряда
    к старшему (exp = 1, 10, 100, ...).
    Сложность:
    - время: Theta(d * (n + b)), где d — число десятичных разрядов max(a),
      b = 10 — основание системы счисления;
    - дополнительная память: Theta(n + b) = Theta(n);
    - стабильна (каждый проход устойчив).
    """
    if len(a) <= 1:
        return list(a)
    max_val = max(a)
    if max_val == 0:
        return list(a)

    arr = list(a)
    exp = 1
    while max_val // exp > 0:
        arr = _radix_counting_pass(arr, exp, stable=True)
        exp *= 10
    return arr


def sift_down(a: list[int], i: int, n: int) -> None:
    """Просейка вниз элемента i в куче a[0:n] (max-heap), на месте."""
    while True:
        big = i
        left = 2 * i + 1
        right = 2 * i + 2
        if left < n and a[left] > a[big]:
            big = left
        if right < n and a[right] > a[big]:
            big = right
        if big == i:
            return
        a[i], a[big] = a[big], a[i]
        i = big


def build_max_heap(a: list[int]) -> None:
    """Построение max-кучи на месте снизу вверх за O(n)."""
    n = len(a)
    for i in range(n // 2 - 1, -1, -1):
        sift_down(a, i, n)


def heap_sort(a: list[int]) -> None:
    """HeapSort in-place: сортирует список a на месте, без вспомогательного массива.

    Схема: построение max-кучи просейками вниз (снизу вверх, O(n)),
    затем n - 1 обменов вершины с последним элементом кучи и просейка.
    Сложность:
    - лучший, средний и худший случаи: Theta(n log n);
    - дополнительная память: O(1) (итеративная просейка, без рекурсии и буфера);
    - нестабильна (дальний обмен корня с концом кучи меняет порядок равных ключей).
    """
    n = len(a)
    build_max_heap(a)
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        sift_down(a, 0, end)


# ---------------------------------------------------------------------------
# 1а. QuickSort с рандомизацией опорного элемента (перенесено из ЛР 3)
# ---------------------------------------------------------------------------


def _insertion_sort_range(arr: list[int], lo: int, hi: int) -> None:
    """Досортировка малого подмассива arr[lo..hi] вставками на месте."""
    for i in range(lo + 1, hi + 1):
        x = arr[i]
        j = i - 1
        while j >= lo and arr[j] > x:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = x


def _quicksort_3way(
    arr: list[int],
    lo: int,
    hi: int,
    rng: random.Random,
    cutoff: int,
) -> None:
    """In-place QuickSort из ЛР 3: случайный пивот, 3-way, хвостовая рекурсия."""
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


def quick_sort(a: list[int], rng: random.Random | None = None) -> list[int]:
    """QuickSort с рандомизацией опорного элемента из ЛР 3. Возвращает новый список."""
    if rng is None:
        rng = random.Random()
    arr = list(a)
    if len(arr) <= 1:
        return arr
    _quicksort_3way(arr, 0, len(arr) - 1, rng, QUICK_SORT_CUTOFF)
    return arr


# ---------------------------------------------------------------------------
# 2. Верификация: инварианты + сверка с эталоном sorted()
#    (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def heap_sorted(a: list[int]) -> list[int]:
    """heap_sort сортирует на месте: проверяется тот список, который ему передали."""
    buf = list(a)
    heap_sort(buf)
    return buf


# Каждая функция возвращает отсортированный список; ключи — целые из [0, 999].
SORTS = {
    "merge_sort": lambda a: merge_sort(a),
    "counting_sort": lambda a: counting_sort(a, key_max=999),
    "radix_sort_lsd": lambda a: radix_sort_lsd(a),
    "heap_sort": lambda a: heap_sorted(a),
    "quick_sort": lambda a: quick_sort(a, random.Random(0)),
}


def is_sorted(a: list[int]) -> bool:
    """Инвариант упорядоченности: неубывающий порядок."""
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


def is_max_heap(a: list[int]) -> bool:
    """Инвариант max-кучи: родитель не меньше каждого из своих потомков."""
    n = len(a)
    for i in range(n // 2):
        left = 2 * i + 1
        right = 2 * i + 2
        if left < n and a[i] < a[left]:
            return False
        if right < n and a[i] < a[right]:
            return False
    return True


def check_sort(fn: Callable[[list[int]], list[int]]) -> None:
    """Граничные случаи, инварианты сортировки и сверка с эталоном sorted()."""
    boundary = [
        [],                    # пустой массив
        [7],                   # один элемент
        [0],                   # нулевой ключ
        [0, 0, 0],             # все нули
        [5, 5, 5],             # все элементы равны
        [1, 2, 3, 4, 5],       # уже отсортирован
        [5, 4, 3, 2, 1],       # обратный порядок
        [170, 45, 75, 90, 802, 24, 2, 66],  # разное число разрядов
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
        expect(res == sorted(a), f"на {a} получено {res}, ожидалось {sorted(a)}")

    # Случайные тесты: инвариант перестановки + сверка с эталоном.
    rng = random.Random(0)
    for _ in range(250):
        a = [rng.randint(0, 999) for _ in range(rng.randint(0, 80))]
        original = list(a)
        res = fn(original)
        expect(original == a, "функция мутировала случайный вход")
        expect(
            Counter(res) == Counter(a),
            f"не перестановка входа {a}: получено {res}",
        )
        expect(res == sorted(a), f"расходится с sorted() на {a}: получено {res}")


def check_merge_stability() -> None:
    """Стабильность слияния на парах (ключ, порядковый номер)."""
    # Пример из Лекции 4: левая [(1,'a'),(2,'b'),(2,'c')], правая [(2,'d'),(3,'e')].
    left_sample = [(1, "a"), (2, "b"), (2, "c")]
    right_sample = [(2, "d"), (3, "e")]
    merged = merge(left_sample, right_sample, key=lambda p: p[0])
    expect(
        merged == [(1, "a"), (2, "b"), (2, "c"), (2, "d"), (3, "e")],
        f"merge нарушил стабильность на примере Лекции 4: {merged}",
    )

    rng = random.Random(0)
    pairs = [(rng.randint(0, 5), i) for i in range(100)]
    got = merge_sort(pairs, key=lambda p: p[0])
    expect(
        got == sorted(pairs, key=lambda p: p[0]),
        "merge_sort нестабилен: при равных ключах нарушен исходный порядок номеров",
    )


def check_counting_stability() -> None:
    """Стабильность counting_sort с префиксными суммами и проходом с конца."""
    # Пример из Лекции 4: 2a 0b 3c 2d 0e 1f -> 0b 0e 1f 2a 2d 3c.
    sample = [(2, "a"), (0, "b"), (3, "c"), (2, "d"), (0, "e"), (1, "f")]
    got = counting_sort(sample, key_max=3, key=lambda p: p[0])
    expected = [(0, "b"), (0, "e"), (1, "f"), (2, "a"), (2, "d"), (3, "c")]
    expect(got == expected, f"counting_sort нарушил стабильность: {got}")

    rng = random.Random(7)
    for _ in range(50):
        pairs = [(rng.randint(0, 10), i) for i in range(rng.randint(0, 60))]
        res = counting_sort(pairs, key_max=10, key=lambda p: p[0])
        expect(
            res == sorted(pairs, key=lambda p: p[0]),
            "counting_sort нарушил стабильность на случайных парах",
        )


def check_radix_pass_stability() -> None:
    """Проверка инварианта LSD и роли устойчивости поразрядного прохода."""
    # Пример из Лекции 4: [21, 12, 22, 11].
    sample = [21, 12, 22, 11]
    pass1 = _radix_counting_pass(sample, exp=1, stable=True)
    expect(pass1 == [21, 11, 12, 22], f"radix pass1 неверный: {pass1}")

    pass2_stable = _radix_counting_pass(pass1, exp=10, stable=True)
    expect(
        pass2_stable == [11, 12, 21, 22],
        f"устойчивый radix pass2 дал неверный результат: {pass2_stable}",
    )

    # Демонстрация поломки при неустойчивом проходе (обход слева направо).
    pass2_unstable = _radix_counting_pass(pass1, exp=10, stable=False)
    expect(
        pass2_unstable != [11, 12, 21, 22],
        "ожидалось нарушение порядка при неустойчивом поразрядном проходе",
    )

    # Инвариант LSD: после прохода по 10^j числа упорядочены по остатку mod 10^(j+1).
    rng = random.Random(19)
    arr = [rng.randint(0, 10**6) for _ in range(200)]
    cur = list(arr)
    exp = 1
    while max(cur) // exp > 0:
        cur = _radix_counting_pass(cur, exp, stable=True)
        mod = exp * 10
        remainders = [x % mod for x in cur]
        expect(
            is_sorted(remainders),
            f"нарушен инвариант LSD после разряда exp={exp}",
        )
        exp *= 10
    expect(cur == sorted(arr), "radix_sort_lsd разошёлся с sorted() на больших числах")


def check_heap_properties() -> None:
    """Проверка инварианта max-кучи после построения и in-place контракта heap_sort."""
    sample = [4, 10, 3, 5, 1, 8, 9]
    build_max_heap(sample)
    expect(
        sample == [10, 5, 9, 4, 1, 8, 3],
        f"куча на примере Лекции 4 не совпала: {sample}",
    )
    expect(is_max_heap(sample), "нарушено свойство max-кучи на примере Лекции 4")

    rng = random.Random(42)
    for _ in range(100):
        arr = [rng.randint(-1000, 1000) for _ in range(rng.randint(0, 100))]
        orig_counts = Counter(arr)
        build_max_heap(arr)
        expect(is_max_heap(arr), f"нарушен инвариант max-кучи: {arr}")
        expect(Counter(arr) == orig_counts, "build_max_heap потерял элементы")

    # Проверка in-place: возвращается None и меняется тот же объект списка.
    target = [9, 3, 7, 1, 5, 2, 8]
    target_id = id(target)
    ret = heap_sort(target)
    expect(ret is None, f"heap_sort должен возвращать None, получено {ret!r}")
    expect(id(target) == target_id, "heap_sort должен сортировать на месте")
    expect(target == [1, 2, 3, 5, 7, 8, 9], f"неверный результат heap_sort: {target}")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = [(name, lambda fn=fn: check_sort(fn)) for name, fn in SORTS.items()]
    checks.append(("стабильность merge_sort", check_merge_stability))
    checks.append(("стабильность counting_sort", check_counting_stability))
    checks.append(("устойчивость прохода radix_sort", check_radix_pass_stability))
    checks.append(("свойство max-кучи и in-place", check_heap_properties))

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


def demo_stability_and_radix() -> None:
    """Наглядная печать демонстрации стабильности Merge/Counting и проходов Radix."""
    print("\n=== Демонстрация стабильности и роли устойчивого прохода Radix ===")

    pairs_merge = [(1, "a"), (2, "b"), (2, "c")]
    pairs_right = [(2, "d"), (3, "e")]
    print(
        f"MergeSort слияние {pairs_merge} + {pairs_right} -> "
        f"{merge(pairs_merge, pairs_right, key=lambda p: p[0])}"
    )

    pairs_cnt = [(2, "a"), (0, "b"), (3, "c"), (2, "d"), (0, "e"), (1, "f")]
    print(
        f"CountingSort {pairs_cnt} -> "
        f"{counting_sort(pairs_cnt, key_max=3, key=lambda p: p[0])}"
    )

    radix_sample = [21, 12, 22, 11]
    p1 = _radix_counting_pass(radix_sample, exp=1, stable=True)
    p2_ok = _radix_counting_pass(p1, exp=10, stable=True)
    p2_bad = _radix_counting_pass(p1, exp=10, stable=False)
    print(f"Radix LSD на {radix_sample}:")
    print(f"  после прохода по единицам:        {p1}")
    print(f"  десятки (устойчивый, с конца):    {p2_ok}  [ВЕРНО]")
    print(f"  десятки (неустойчивый, с начала): {p2_bad}  [ОШИБКА: порядок единиц потерян]")


# ---------------------------------------------------------------------------
# 3. Бенчмарк (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 7
SMALL_KEY_MAX = 100        # узкий диапазон: counting уместен
WIDE_KEY_MAX = 10**9       # широкий диапазон: counting теряет смысл
DISTRIBUTIONS = (
    "random_wide",
    "random_small",
    "sorted",
    "reversed",
    "almost_sorted",
)
COUNTING_K_N = 10_000
COUNTING_K_VALUES = [100, 1_000, 10_000, 100_000, 1_000_000, 5_000_000]


def _warmup_cpu(seconds: float = 1.0) -> None:
    """Короткий прогрев CPU для стабилизации тактовой частоты до замеров."""
    deadline = time.perf_counter() + seconds
    acc = 0
    while time.perf_counter() < deadline:
        acc = (acc + 1) & 0xFFFF


def make_datasets(rng: random.Random, n: int) -> dict[str, list[int]]:
    """Массивы разных распределений и диапазонов ключей для размера n."""
    almost = list(range(n))
    for _ in range(max(1, n // 100)):  # ~1 % случайных обменов
        i, j = rng.randrange(n), rng.randrange(n)
        almost[i], almost[j] = almost[j], almost[i]
    return {
        "random_wide": [rng.randint(0, WIDE_KEY_MAX) for _ in range(n)],
        "random_small": [rng.randint(0, SMALL_KEY_MAX) for _ in range(n)],
        "sorted": list(range(n)),
        "reversed": list(range(n, 0, -1)),
        "almost_sorted": almost,
    }


def bench(fn: Callable[[list[int]], Any], data: list[int]) -> float:
    """Медиана времени fn на копии data по REPEATS запускам, с прогревом.

    Каждый запуск получает свежую копию (критично для in-place heap_sort).
    Для вызовов быстрее 5 мс выполняется пакет из нескольких прогонов с делением
    на размер пакета для подавления шума таймера ОС.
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
        for buf in copies:
            fn(buf)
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


def run_benchmarks(
    seed: int,
) -> tuple[
    dict[str, dict[str, list[tuple[int, float]]]],
    dict[str, list[tuple[int, float]]],
]:
    """Замеры 6 сортировок на 5 распределениях + эксперимент CountingSort по k."""
    rng = random.Random(seed)

    def qs_run(a: list[int]) -> list[int]:
        return quick_sort(a, random.Random(seed))

    algorithms: list[tuple[str, Callable[[list[int]], Any]]] = [
        ("merge_sort", merge_sort),
        ("counting_sort", lambda a: counting_sort(a, key_max=max(a, default=0))),
        ("radix_sort_lsd", radix_sort_lsd),
        ("heap_sort", heap_sort),
        ("quick_sort (ЛР 3)", qs_run),
        ("sorted() (эталон)", sorted),
    ]

    results: dict[str, dict[str, list[tuple[int, float]]]] = {
        dist: {algo_name: [] for algo_name, _ in algorithms}
        for dist in DISTRIBUTIONS
    }

    _warmup_cpu(1.0)
    print("\n=== Бенчмарк 6 сортировок на 5 распределениях (медиана по 7 повторам) ===")
    for n in SIZES:
        datasets = make_datasets(rng, n)
        print(f"\nn = {n}:")
        for dist_name in DISTRIBUTIONS:
            data = datasets[dist_name]
            print(f"  распределение {dist_name}:")
            for algo_name, fn in algorithms:
                if algo_name == "counting_sort" and dist_name == "random_wide":
                    print(f"    {algo_name:>18}: пропуск (диапазон ключей 10^9)")
                    continue
                elapsed = bench(fn, data)
                results[dist_name][algo_name].append((n, elapsed))
                print(f"    {algo_name:>18}: t = {elapsed:.6f} c")

    print("\n=== Эмпирические наклоны (log-log) по распределениям ===")
    for dist_name in DISTRIBUTIONS:
        print(f"  {dist_name}:")
        for algo_name, _ in algorithms:
            pts = results[dist_name][algo_name]
            if not pts:
                print(f"    {algo_name:>18}: пропуск")
            else:
                print(f"    {algo_name:>18}: наклон = {log_log_slope(pts):.3f}")

    # Эксперимент: влияние диапазона ключей k на CountingSort при фиксированном n.
    k_rng = random.Random(seed + 10_000)
    k_algos = [
        ("counting_sort", lambda a, km: counting_sort(a, key_max=km)),
        ("radix_sort_lsd", lambda a, _km: radix_sort_lsd(a)),
        ("merge_sort", lambda a, _km: merge_sort(a)),
        ("quick_sort (ЛР 3)", lambda a, _km: quick_sort(a, random.Random(seed))),
        ("heap_sort", lambda a, _km: heap_sort(a)),
        ("sorted() (эталон)", lambda a, _km: sorted(a)),
    ]
    k_results: dict[str, list[tuple[int, float]]] = {name: [] for name, _ in k_algos}

    print(f"\n=== Эксперимент: зависимость от диапазона ключей k (n = {COUNTING_K_N}) ===")
    for key_max in COUNTING_K_VALUES:
        arr = [k_rng.randint(0, key_max) for _ in range(COUNTING_K_N)]
        row_parts = []
        for name, fn in k_algos:
            elapsed = bench(lambda buf, f=fn, km=key_max: f(buf, km), arr)
            k_results[name].append((key_max, elapsed))
            row_parts.append(f"{name}={elapsed:.5f}с")
        mem_mb = (key_max + 1) * 8 / (1024**2)
        print(
            f"  k={key_max:>9,} (буфер count ~{mem_mb:>5.1f} МиБ) | "
            + "  ".join(row_parts)
        )

    return results, k_results


# ---------------------------------------------------------------------------
# 4. Графики (log-log по распределениям + влияние диапазона ключей k)
# ---------------------------------------------------------------------------


def plot_results(
    results: dict[str, dict[str, list[tuple[int, float]]]],
    k_results: dict[str, list[tuple[int, float]]],
    out_dir: Path,
    variant: int,
) -> None:
    """Построить и сохранить графики бенчмарков и анализа диапазона ключей."""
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

    algo_styles = {
        "merge_sort": ("o", "-", "#1f77b4"),
        "counting_sort": ("s", "-", "#2ca02c"),
        "radix_sort_lsd": ("^", "-", "#ff7f0e"),
        "heap_sort": ("v", "-", "#d62728"),
        "quick_sort (ЛР 3)": ("D", "--", "#9467bd"),
        "sorted() (эталон)": ("P", ":", "#17becf"),
    }
    dist_titles = {
        "random_wide": "random_wide (ключи 0..10⁹)",
        "random_small": "random_small (ключи 0..100)",
        "sorted": "sorted (упорядоченный)",
        "reversed": "reversed (обратный)",
        "almost_sorted": "almost_sorted (~1% обменов)",
    }

    # 1. Сетка 2x3: 5 log-log графиков по распределениям + 6-й график сравнения при n=100K.
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.6))
    flat_axes = list(axes.flat)

    for ax, dist in zip(flat_axes[:5], DISTRIBUTIONS):
        for algo_name, (marker, ls, color) in algo_styles.items():
            pts = results[dist][algo_name]
            if not pts:
                continue
            slope = log_log_slope(pts)
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                marker=marker,
                linestyle=ls,
                color=color,
                linewidth=1.7,
                label=f"{algo_name} (k≈{slope:.2f})",
            )

        # Ориентиры O(n log n) и O(n).
        n_lo, n_hi = SIZES[0], SIZES[-1]
        ms_t0 = results[dist]["merge_sort"][0][1]
        ref_nlogn = [
            ms_t0 * (x * math.log2(x)) / (n_lo * math.log2(n_lo))
            for x in [n_lo, n_hi]
        ]
        rad_t0 = results[dist]["radix_sort_lsd"][0][1]
        ref_n = [rad_t0 * (x / n_lo) for x in [n_lo, n_hi]]

        ax.plot(
            [n_lo, n_hi],
            ref_nlogn,
            "--",
            color="grey",
            alpha=0.55,
            label="ориентир O(n log n)",
        )
        ax.plot(
            [n_lo, n_hi],
            ref_n,
            "-.",
            color="black",
            alpha=0.45,
            label="ориентир O(n)",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(dist_titles[dist])
        ax.set_xlabel("размер массива n")
        ax.set_ylabel("медианное время, с")
        ax.grid(True, which="both", linewidth=0.35, alpha=0.7)
        ax.legend(fontsize=7.2, loc="upper left")

    # 6-й график: сравнение времени всех 6 алгоритмов при n = 100 000.
    ax_bar = flat_axes[5]
    bar_algos = list(algo_styles.keys())
    x_pos = list(range(len(DISTRIBUTIONS)))
    n_algos = len(bar_algos)
    bar_w = 0.13
    for idx, algo_name in enumerate(bar_algos):
        _, _, color = algo_styles[algo_name]
        vals = []
        for dist in DISTRIBUTIONS:
            pts = results[dist][algo_name]
            vals.append(pts[-1][1] * 1000 if pts else float("nan"))
        offsets = [x + (idx - (n_algos - 1) / 2) * bar_w for x in x_pos]
        ax_bar.bar(offsets, vals, width=bar_w, color=color, label=algo_name)

    ax_bar.set_yscale("log")
    ax_bar.set_ylim(0.5, 3000)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(
        ["wide", "small", "sorted", "reversed", "almost"],
        fontsize=8.5,
    )
    ax_bar.set_ylabel("время при n = 100 000, мс (лог. шкала)")
    ax_bar.set_title("Итоговое сравнение при n = 100 000")
    ax_bar.grid(True, axis="y", which="both", linewidth=0.35, alpha=0.7)
    ax_bar.legend(fontsize=7.2, loc="upper center", ncol=2)

    fig.suptitle(
        f"ЛР 4 (вариант {variant}): сравнение 6 сортировок по распределениям (log-log)",
        fontsize=13,
    )
    fig.tight_layout()
    dist_path = out_dir / "lab04_loglog_distributions.png"
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)

    # 2. График ограничений CountingSort по диапазону ключей k (время + память).
    fig2, (ax_kt, ax_km) = plt.subplots(1, 2, figsize=(14.2, 5.2))

    for algo_name, pts in k_results.items():
        marker, ls, color = algo_styles[algo_name]
        ax_kt.plot(
            [p[0] for p in pts],
            [p[1] * 1000 for p in pts],
            marker=marker,
            linestyle=ls,
            color=color,
            linewidth=1.8,
            label=algo_name,
        )
    ax_kt.axvline(
        COUNTING_K_N,
        color="grey",
        linestyle="--",
        alpha=0.75,
        label=f"k = n = {COUNTING_K_N:,}",
    )
    ax_kt.set_xscale("log")
    ax_kt.set_yscale("log")
    ax_kt.set_xlabel("диапазон ключей k = key_max")
    ax_kt.set_ylabel("медианное время, мс")
    ax_kt.set_title(f"Время от диапазона ключей k (при n = {COUNTING_K_N:,})")
    ax_kt.grid(True, which="both", linewidth=0.35, alpha=0.7)
    ax_kt.legend(fontsize=8, loc="upper left")

    # Правая панель: оценка памяти под массив count в Python (8 байт/указатель).
    ks_mem = [10**2, 10**3, 10**4, 10**5, 10**6, 10**7, 10**8, 10**9]
    mem_mib = [(k + 1) * 8 / (1024**2) for k in ks_mem]
    ax_km.plot(
        ks_mem,
        mem_mib,
        marker="o",
        color="#d62728",
        linewidth=2.0,
        label="массив count (8 байт × k в 64-bit Python)",
    )
    ax_km.axhline(
        1024,
        color="grey",
        linestyle="--",
        alpha=0.75,
        label="порог 1 ГиБ (1 024 МиБ)",
    )
    ax_km.scatter([10**9], [mem_mib[-1]], color="black", zorder=5)
    ax_km.annotate(
        f"k = 10⁹ ≈ {mem_mib[-1] / 1024:.2f} ГиБ",
        xy=(10**9, mem_mib[-1]),
        xytext=(10**6, mem_mib[-1] * 0.45),
        arrowprops={"arrowstyle": "->", "color": "black"},
        fontsize=8.5,
    )
    ax_km.set_xscale("log")
    ax_km.set_yscale("log")
    ax_km.set_xlabel("диапазон ключей k")
    ax_km.set_ylabel("память под счётчики count, МиБ")
    ax_km.set_title("Рост памяти CountingSort: Θ(k) против Θ(10) у RadixSort")
    ax_km.grid(True, which="both", linewidth=0.35, alpha=0.7)
    ax_km.legend(fontsize=8, loc="upper left")

    fig2.suptitle(
        f"ЛР 4 (вариант {variant}): границы применимости CountingSort по диапазону k",
        fontsize=12,
    )
    fig2.tight_layout()
    k_path = out_dir / "lab04_counting_vs_k.png"
    fig2.savefig(k_path, dpi=150)
    plt.close(fig2)

    print(f"\nГрафики сохранены:\n  {dist_path}\n  {k_path}")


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
    print(f"ЛР 4 — вариант {args.variant}, seed = {seed}")

    self_check()
    demo_stability_and_radix()
    if args.check_only:
        return

    results, k_results = run_benchmarks(seed)
    plot_results(results, k_results, args.out, args.variant)


if __name__ == "__main__":
    main()
