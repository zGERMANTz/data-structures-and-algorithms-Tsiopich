#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Исправленная версия быстрой сортировки для ДЗ 1.

Устранены оба дефекта исходного файла dz01-ai-code.py:
1. Трёхстороннее разбиение Дейкстры (3-way partition: < pivot, == pivot, > pivot)
   сохраняет все дубликаты опорного элемента и ускоряет работу на массивах с
   повторами до O(n).
2. Случайный выбор опорного элемента исключает детерминированную деградацию до
   O(n^2) на упорядоченных и обратно упорядоченных входах.
3. Рекурсия вызывается только для меньшего подмассива, а больший обрабатывается
   в цикле while — глубина стека строго <= log2(n), поэтому RecursionError
   невозможен при любом входе.
4. Входной список не изменяется: сортируется его копия.
"""
from __future__ import annotations

import random


def quicksort(data: list[int], rng: random.Random | None = None) -> list[int]:
    """Вернуть новый отсортированный список (рандомизированный 3-way QuickSort).

    Ожидаемая временная сложность: O(n log n) на любых входах (и O(n) при
    ограниченном числе различных ключей).
    Глубина стека рекурсии: строго O(log n) в худшем случае.
    """
    res = list(data)
    n = len(res)
    if n <= 1:
        return res

    gen = rng if rng is not None else random.Random(50)

    def _sort(lo: int, hi: int) -> None:
        while lo < hi:
            pivot = res[gen.randint(lo, hi)]
            lt = lo
            i = lo
            gt = hi
            while i <= gt:
                val = res[i]
                if val < pivot:
                    res[lt], res[i] = val, res[lt]
                    lt += 1
                    i += 1
                elif val > pivot:
                    res[i], res[gt] = res[gt], val
                    gt -= 1
                else:
                    i += 1

            # Рекурсия только в меньшую часть -> стек строго <= log2(n).
            left_size = lt - lo
            right_size = hi - gt
            if left_size < right_size:
                if lo < lt - 1:
                    _sort(lo, lt - 1)
                lo = gt + 1
            else:
                if gt + 1 < hi:
                    _sort(gt + 1, hi)
                hi = lt - 1

    _sort(0, n - 1)
    return res


if __name__ == "__main__":
    example = [5, 2, 9, 1, 7, 2, 5]
    print("Input :", example)
    print("Sorted:", quicksort(example))
