#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 6. Линейный, бинарный и интерполяционный поиск: сравнение.

Реализованы три алгоритма поиска в отсортированном по неубыванию массиве:
- linear_search (первое вхождение, O(n));
- binary_search (инвариант отрезка [lo, hi], O(log n));
- interpolation_search (зонд по формуле интерполяции, защита от a[hi] == a[lo]
  и выхода за границы [a[lo], a[hi]], O(log log n) на равномерных данных,
  O(n) в худшем случае).
Дополнительно реализован гибридный interpolation_binary_search (чередование
интерполяционной и бинарной проб) для демонстрации защиты от худшего случая.

Единое правило счётчика для всех алгоритмов: считается число проб (трёхсторонних
сравнений ключа key с элементом массива a[idx], включая отсечение по границе
отрезка в интерполяционном поиске). На пустом массиве возвращается (-1, 0).

Запуск:
    python lab06-search-starter.py --variant 20
"""
from __future__ import annotations

import argparse
import bisect
import math
from pathlib import Path
import random
import statistics
import sys
import time
import traceback
from typing import Callable


# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска (реализуются вручную, без in/index/bisect в основной части)
# ---------------------------------------------------------------------------


def linear_search(a: list[int], key: int) -> tuple[int, int]:
    """Линейный поиск первого вхождения key.

    Возвращает (индекс первого вхождения или -1, число проб/сравнений ключей).
    Сложность:
    - лучший случай (первый элемент): O(1) — 1 проба;
    - средний случай (успешный поиск): Theta(n) — (n + 1) / 2 проб;
    - худший случай (последний или отсутствует): Theta(n) — n проб;
    - дополнительная память: O(1).
    """
    probes = 0
    for i, val in enumerate(a):
        probes += 1
        if val == key:
            return i, probes
    return -1, probes


def binary_search(a: list[int], key: int) -> tuple[int, int]:
    """Бинарный поиск key в отсортированном массиве.

    Инвариант цикла: если key есть в массиве, он лежит в отрезке a[lo..hi]
    (обе границы включительно). На каждом шаге mid исключается из отрезка,
    поэтому длина отрезка строго убывает и цикл гарантированно завершается.

    Возвращает (индекс любого вхождения или -1, число проб/сравнений ключей).
    Сложность:
    - лучший случай (попадание в середину): O(1) — 1 проба;
    - средний случай (успешный): Theta(log n) — около log2(n) - 1 проб;
    - худший случай: Theta(log n) — не более floor(log2(n)) + 1 проб;
    - дополнительная память: O(1).
    """
    lo = 0
    hi = len(a) - 1
    probes = 0
    while lo <= hi:
        mid = lo + (hi - lo) // 2
        probes += 1
        val = a[mid]
        if val == key:
            return mid, probes
        if val < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, probes


def interpolation_search(a: list[int], key: int) -> tuple[int, int]:
    """Интерполяционный поиск key в отсортированном массиве числовых ключей.

    Позиция зонда: pos = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo]).
    Защищён от выхода key за границы [a[lo], a[hi]] и от деления на ноль
    при a[hi] == a[lo] (все элементы текущего отрезка равны).

    Возвращает (индекс любого вхождения или -1, число проб/сравнений ключей).
    Сложность:
    - средний случай на равномерных данных: O(log log n) проб;
    - худший случай (выброс / сильная неравномерность): Theta(n) проб;
    - дополнительная память: O(1).
    """
    lo = 0
    hi = len(a) - 1
    probes = 0
    while lo <= hi:
        low_val = a[lo]
        high_val = a[hi]
        if key < low_val:
            probes += 1
            return -1, probes
        if key > high_val:
            probes += 1
            return -1, probes
        if high_val == low_val:
            probes += 1
            return lo, probes

        pos = lo + (key - low_val) * (hi - lo) // (high_val - low_val)
        probes += 1
        val = a[pos]
        if val == key:
            return pos, probes
        if val < key:
            lo = pos + 1
        else:
            hi = pos - 1
    return -1, probes


def interpolation_binary_hybrid(a: list[int], key: int) -> tuple[int, int]:
    """Гибрид: чередование интерполяционной и бинарной проб.

    Отрезок сокращается минимум вдвое не реже чем за две пробы, что гарантирует
    худший случай не более 2 * log2(n) при сохранении O(log log n) на равномерных
    данных. Используется в дополнительном эксперименте защиты от худшего случая.
    """
    lo = 0
    hi = len(a) - 1
    probes = 0
    use_interp = True
    while lo <= hi:
        low_val = a[lo]
        high_val = a[hi]
        if key < low_val:
            probes += 1
            return -1, probes
        if key > high_val:
            probes += 1
            return -1, probes
        if high_val == low_val:
            probes += 1
            return lo, probes

        if use_interp:
            pos = lo + (key - low_val) * (hi - lo) // (high_val - low_val)
        else:
            pos = lo + (hi - lo) // 2
        use_interp = not use_interp

        probes += 1
        val = a[pos]
        if val == key:
            return pos, probes
        if val < key:
            lo = pos + 1
        else:
            hi = pos - 1
    return -1, probes


# ---------------------------------------------------------------------------
# 2. Данные по варианту: два распределения, присутствующие/отсутствующие ключи
# ---------------------------------------------------------------------------


def make_dataset(n: int, distribution: str, rng: random.Random) -> list[int]:
    """Отсортированный массив n ключей: 'uniform' — равномерное распределение,
    'exponential' — неравномерное (экспоненциальное, значения сгущаются у нуля)."""
    if distribution == "uniform":
        return sorted(rng.randint(0, 10 * n) for _ in range(n))
    if distribution == "exponential":
        return sorted(int(rng.expovariate(1.0 / 1000.0)) for _ in range(n))
    raise ValueError(f"неизвестное распределение: {distribution!r}")


def pick_keys(
    a: list[int],
    rng: random.Random,
    count: int,
    present: bool,
) -> list[int]:
    """count ключей для серии поисков: присутствующие берутся из массива,
    отсутствующие подбираются вне множества его значений."""
    if present:
        return [a[rng.randrange(len(a))] for _ in range(count)]
    have = set(a)
    hi = (a[-1] if a else 0) + 2
    keys: list[int] = []
    while len(keys) < count:
        k = rng.randint(-hi, hi)
        if k not in have:
            keys.append(k)
    return keys


# ---------------------------------------------------------------------------
# 3. Репрезентативные тесты и инварианты (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------

ALGORITHMS: list[tuple[str, Callable[[list[int], int], tuple[int, int]]]] = [
    ("linear", linear_search),
    ("binary", binary_search),
    ("interpolation", interpolation_search),
]


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def check_boundary() -> None:
    """Граничные случаи: пустой, один элемент, равные ключи, края, вне диапазона."""
    all_algos = [*ALGORITHMS, ("hybrid", interpolation_binary_hybrid)]
    for name, fn in all_algos:
        expect(fn([], 1) == (-1, 0), f"{name}: пустой массив дал {fn([], 1)}")

        idx, cmp_cnt = fn([7], 7)
        expect(idx == 0 and cmp_cnt == 1, f"{name}: [7], ключ 7 -> {(idx, cmp_cnt)}")
        idx, cmp_cnt = fn([7], 3)
        expect(idx == -1 and cmp_cnt == 1, f"{name}: [7], ключ 3 -> {(idx, cmp_cnt)}")
        idx, cmp_cnt = fn([7], 9)
        expect(idx == -1 and cmp_cnt == 1, f"{name}: [7], ключ 9 -> {(idx, cmp_cnt)}")

        # Все элементы равны — проверка защиты от деления на ноль.
        eq = [5, 5, 5, 5, 5]
        idx, cmp_cnt = fn(eq, 5)
        expect(
            idx != -1 and eq[idx] == 5 and cmp_cnt >= 1,
            f"{name}: все равны (есть) -> {(idx, cmp_cnt)}",
        )
        idx, cmp_cnt = fn(eq, 2)
        expect(idx == -1 and cmp_cnt >= 1, f"{name}: все равны (<) -> {(idx, cmp_cnt)}")
        idx, cmp_cnt = fn(eq, 9)
        expect(idx == -1 and cmp_cnt >= 1, f"{name}: все равны (>) -> {(idx, cmp_cnt)}")

        a = [1, 3, 3, 5, 8, 13, 21]
        expect(fn(a, 1)[0] == 0, f"{name}: первый элемент")
        expect(fn(a, 21)[0] == len(a) - 1, f"{name}: последний элемент")
        expect(fn(a, 4)[0] == -1, f"{name}: отсутствующий ключ внутри диапазона")
        expect(fn(a, -10)[0] == -1, f"{name}: ключ меньше минимума")
        expect(fn(a, 100)[0] == -1, f"{name}: ключ больше максимума")


def check_lecture_examples() -> None:
    """Сверка точного числа проб с контрольными примерами Лекции 6."""
    arr = [3, 8, 12, 17, 21, 26, 30, 35, 41, 46, 52, 57, 63, 68, 74]
    expect(linear_search(arr, 52) == (10, 11), "linear_search(52) != (10, 11)")
    expect(linear_search(arr, 50) == (-1, 15), "linear_search(50) != (-1, 15)")
    expect(binary_search(arr, 52) == (10, 4), "binary_search(52) != (10, 4)")
    expect(binary_search(arr, 50) == (-1, 4), "binary_search(50) != (-1, 4)")
    expect(binary_search(arr, 26) == (5, 3), "binary_search(26) != (5, 3)")
    expect(interpolation_search(arr, 52) == (10, 2), "interpolation(52) != (10, 2)")

    # Контрольный пример выброса из Лекции 6: [1, 2, 3, 4, 5, 1000], ключ 5.
    outlier = [1, 2, 3, 4, 5, 1000]
    expect(binary_search(outlier, 5) == (4, 2), "binary на выбросе != (4, 2)")
    expect(
        interpolation_search(outlier, 5) == (4, 5),
        "interpolation на выбросе != (4, 5)",
    )


def check_against_reference() -> None:
    """Сверка с эталонами in, list.index и bisect.bisect_left на 400 массивах."""
    all_algos = [*ALGORITHMS, ("hybrid", interpolation_binary_hybrid)]
    rng = random.Random(0)
    for _ in range(400):
        n = rng.randint(1, 50)
        a = sorted(rng.randint(-30, 60) for _ in range(n))
        key = rng.randint(-35, 65)

        j = bisect.bisect_left(a, key)
        present = j < len(a) and a[j] == key
        expect(present == (key in a), "расхождение эталонов bisect_left и in")

        max_bin_probes = n.bit_length()  # floor(log2(n)) + 1
        for name, fn in all_algos:
            idx, cmp_count = fn(a, key)
            expect(cmp_count >= 1, f"{name}: счётчик сравнений не ведётся")
            if present:
                expect(idx != -1 and a[idx] == key, f"{name}: ключ {key} не найден")
            else:
                expect(idx == -1, f"{name}: найден отсутствующий ключ {key}")
            if name == "binary":
                expect(
                    cmp_count <= max_bin_probes,
                    f"binary: {cmp_count} проб > {max_bin_probes} при n={n}",
                )
        if present:
            expect(
                linear_search(a, key)[0] == a.index(key),
                "linear_search вернул не первое вхождение",
            )


def check_outlier_worst_case() -> None:
    """Проверка деградации интерполяционного поиска на выбросе и защиты гибридом."""
    n = 5_000
    arr = list(range(1, n)) + [10**12]
    key = n - 1
    b_idx, b_cmp = binary_search(arr, key)
    i_idx, i_cmp = interpolation_search(arr, key)
    h_idx, h_cmp = interpolation_binary_hybrid(arr, key)
    expect(b_idx == i_idx == h_idx == n - 2, "неверный индекс на массиве с выбросом")
    expect(i_cmp == n - 1, f"ожидалось {n - 1} проб на выбросе, получено {i_cmp}")
    expect(b_cmp <= n.bit_length(), f"binary превысил log2(n)+1: {b_cmp}")
    expect(h_cmp <= 2 * n.bit_length(), f"hybrid превысил 2*log2(n): {h_cmp}")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = (
        ("граничные случаи", check_boundary),
        ("контрольные примеры Лекции 6", check_lecture_examples),
        ("сверка с in / list.index / bisect_left", check_against_reference),
        ("выброс и гибридная защита", check_outlier_worst_case),
    )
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
# 4. Бенчмарк: сравнения и время от n (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 7      # число повторов серии замеров (берётся медиана)
N_KEYS = 200     # число ключей в одной серии поисков
DISTRIBUTIONS = ("uniform", "exponential")


def _warmup_cpu(seconds: float = 0.8) -> None:
    """Короткий прогрев CPU для стабилизации частоты до замеров."""
    deadline = time.perf_counter() + seconds
    acc = 0
    while time.perf_counter() < deadline:
        acc = (acc + 1) & 0xFFFF


def bench(
    fn: Callable[[list[int], int], tuple[int, int]],
    a: list[int],
    keys: list[int],
) -> float:
    """Медиана времени одной серии из len(keys) поисков по REPEATS запускам.

    Для быстрых серий (< 5 мс, характерно для binary/interpolation) выполняется
    пакет серий с делением на число прогонов для устранения шума таймера ОС.
    """
    t0 = time.perf_counter()
    for k in keys:  # прогрев — не учитывается
        fn(a, k)
    t_warm = time.perf_counter() - t0

    loops = 1
    if t_warm < 0.005:
        loops = max(1, min(100, int(0.015 / max(t_warm, 1e-6))))

    times = []
    for _ in range(REPEATS):
        t_start = time.perf_counter()
        for _ in range(loops):
            for k in keys:
                fn(a, k)
        times.append((time.perf_counter() - t_start) / loops)
    return statistics.median(times)


def mean_comparisons(
    fn: Callable[[list[int], int], tuple[int, int]],
    a: list[int],
    keys: list[int],
) -> float:
    """Среднее число сравнений (проб) ключей на один поиск."""
    return statistics.mean(fn(a, k)[1] for k in keys)


def log_log_slope(points: list[tuple[int, float]]) -> float:
    """Оценка показателя степени k по МНК в координатах (ln n, ln y)."""
    xs = [math.log(n) for n, y in points if y > 0]
    ys = [math.log(y) for _, y in points if y > 0]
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
    dict[str, dict[bool, dict[str, list[tuple[int, float, float]]]]],
    list[dict[str, float]],
]:
    """Замеры числа сравнений и времени для всех алгоритмов и распределений."""
    rng = random.Random(seed)
    bench_algos = [*ALGORITHMS, ("hybrid", interpolation_binary_hybrid)]

    results: dict[str, dict[bool, dict[str, list[tuple[int, float, float]]]]] = {
        dist: {
            pres: {name: [] for name, _ in bench_algos} for pres in (True, False)
        }
        for dist in DISTRIBUTIONS
    }

    _warmup_cpu(0.8)
    print(f"\n=== Бенчмарки ({N_KEYS} поисков в серии, медиана по {REPEATS} повторам) ===")
    for distribution in DISTRIBUTIONS:
        print(f"\nРаспределение: {distribution}")
        for n in SIZES:
            a = make_dataset(n, distribution, rng)
            unique_cnt = len(set(a))
            print(f"  n = {n} (уникальных ключей: {unique_cnt}, max = {a[-1]}):")
            for present in (True, False):
                keys = pick_keys(a, rng, N_KEYS, present)
                label = "есть" if present else "нет"
                for name, fn in bench_algos:
                    avg_cmp = mean_comparisons(fn, a, keys)
                    elapsed = bench(fn, a, keys)
                    results[distribution][present][name].append((n, avg_cmp, elapsed))
                    print(
                        f"    ключ {label:<4}  {name:<13}  "
                        f"сравнений={avg_cmp:>10.2f}  t={elapsed:.6f} c"
                    )

    # Дополнительный эксперимент: худший случай интерполяционного поиска (выброс).
    outlier_rows: list[dict[str, float]] = []
    print("\n=== Худший случай интерполяционного поиска: массив [1..n-1, 10^12], ключ n-1 ===")
    print(
        f"  {'n':>7} {'binary проб':>12} {'interp проб':>12} {'hybrid проб':>12} "
        f"{'t_bin, мс':>10} {'t_int, мс':>10} {'t_hyb, мс':>10}"
    )
    for n in [1_000, 3_000, 10_000, 30_000]:
        arr = list(range(1, n)) + [10**12]
        key = n - 1
        _, b_cmp = binary_search(arr, key)
        _, i_cmp = interpolation_search(arr, key)
        _, h_cmp = interpolation_binary_hybrid(arr, key)
        t_b = bench(binary_search, arr, [key]) * 1000
        t_i = bench(interpolation_search, arr, [key]) * 1000
        t_h = bench(interpolation_binary_hybrid, arr, [key]) * 1000
        outlier_rows.append(
            {
                "n": float(n),
                "b_cmp": float(b_cmp),
                "i_cmp": float(i_cmp),
                "h_cmp": float(h_cmp),
                "t_b": t_b,
                "t_i": t_i,
                "t_h": t_h,
            }
        )
        print(
            f"  {n:>7} {b_cmp:>12} {i_cmp:>12} {h_cmp:>12} "
            f"{t_b:>10.4f} {t_i:>10.4f} {t_h:>10.4f}"
        )

    return results, outlier_rows


# ---------------------------------------------------------------------------
# 5. Графики (сравнения от n и время от n, отдельно по распределениям)
# ---------------------------------------------------------------------------


def plot_results(
    results: dict[str, dict[bool, dict[str, list[tuple[int, float, float]]]]],
    out_dir: Path,
    variant: int,
) -> None:
    """Построить и сохранить графики сравнений и времени для обоих распределений."""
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

    colors = {
        "linear": "#d62728",
        "binary": "#1f77b4",
        "interpolation": "#2ca02c",
        "hybrid": "#9467bd",
    }
    dist_titles = {
        "uniform": "Равномерное распределение (uniform)",
        "exponential": "Экспоненциальное распределение (exponential)",
    }

    # 1. Общий обзор (2x2, log-log): все 3 основных алгоритма (сравнения и время).
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    for col, dist in enumerate(DISTRIBUTIONS):
        ax_cmp = axes[0, col]
        ax_time = axes[1, col]

        for name in ("linear", "binary", "interpolation"):
            for present, ls, marker, tag in (
                (True, "-", "o", "есть"),
                (False, "--", "s", "нет"),
            ):
                pts = results[dist][present][name]
                ns = [p[0] for p in pts]
                cmps = [p[1] for p in pts]
                ts_ms = [p[2] * 1000 for p in pts]

                extra = ""
                if name == "linear":
                    slope_c = log_log_slope([(p[0], p[1]) for p in pts])
                    extra = f", k≈{slope_c:.2f}"
                ax_cmp.plot(
                    ns,
                    cmps,
                    linestyle=ls,
                    marker=marker,
                    color=colors[name],
                    linewidth=1.7,
                    label=f"{name} ({tag}{extra})",
                )
                extra_t = ""
                if name == "linear":
                    slope_t = log_log_slope([(p[0], p[2]) for p in pts])
                    extra_t = f", k≈{slope_t:.2f}"
                ax_time.plot(
                    ns,
                    ts_ms,
                    linestyle=ls,
                    marker=marker,
                    color=colors[name],
                    linewidth=1.7,
                    label=f"{name} ({tag}{extra_t})",
                )

        ax_cmp.set_xscale("log")
        ax_cmp.set_yscale("log")
        ax_cmp.set_title(f"{dist_titles[dist]}: среднее число сравнений")
        ax_cmp.set_xlabel("размер массива n")
        ax_cmp.set_ylabel("среднее число сравнений (лог. шкала)")
        ax_cmp.grid(True, which="both", linewidth=0.35, alpha=0.7)
        ax_cmp.legend(fontsize=7.8, loc="upper left", ncol=2)

        ax_time.set_xscale("log")
        ax_time.set_yscale("log")
        ax_time.set_title(f"{dist_titles[dist]}: время {N_KEYS} поисков")
        ax_time.set_xlabel("размер массива n")
        ax_time.set_ylabel(f"время {N_KEYS} поисков, мс (лог. шкала)")
        ax_time.grid(True, which="both", linewidth=0.35, alpha=0.7)
        ax_time.legend(fontsize=7.8, loc="upper left", ncol=2)

    fig.suptitle(
        f"ЛР 6 (вариант {variant}): линейный, бинарный и интерполяционный поиск (log-log)",
        fontsize=12.5,
    )
    fig.tight_layout()
    all_path = out_dir / "lab06_all_algorithms_loglog.png"
    fig.savefig(all_path, dpi=150)
    plt.close(fig)

    # 2. Детальное сравнение binary vs interpolation vs hybrid (линейные оси от log2(n)).
    fig2, axes2 = plt.subplots(2, 2, figsize=(15, 9.5))
    log2_ns = [math.log2(n) for n in SIZES]
    loglog_ns = [math.log2(math.log2(n)) for n in SIZES]

    for col, dist in enumerate(DISTRIBUTIONS):
        ax_c = axes2[0, col]
        ax_t = axes2[1, col]

        for name in ("binary", "interpolation", "hybrid"):
            for present, ls, marker, tag in (
                (True, "-", "o", "есть"),
                (False, "--", "^", "нет"),
            ):
                pts = results[dist][present][name]
                cmps = [p[1] for p in pts]
                ts_ms = [p[2] * 1000 for p in pts]
                ax_c.plot(
                    log2_ns,
                    cmps,
                    linestyle=ls,
                    marker=marker,
                    color=colors[name],
                    linewidth=1.8,
                    label=f"{name} ({tag})",
                )
                ax_t.plot(
                    log2_ns,
                    ts_ms,
                    linestyle=ls,
                    marker=marker,
                    color=colors[name],
                    linewidth=1.8,
                    label=f"{name} ({tag})",
                )

        ax_c.plot(
            log2_ns,
            log2_ns,
            ":",
            color="black",
            alpha=0.6,
            label="ориентир log₂(n)",
        )
        if dist == "uniform":
            ax_c.plot(
                log2_ns,
                loglog_ns,
                "-.",
                color="teal",
                alpha=0.75,
                label="ориентир log₂(log₂(n))",
            )

        ax_c.set_title(f"{dist_titles[dist]}: сравнения от log₂(n)")
        ax_c.set_xlabel("log₂(n)")
        ax_c.set_ylabel("среднее число сравнений")
        ax_c.set_ylim(0, None)
        ax_c.grid(True, linewidth=0.35, alpha=0.7)
        ax_c.legend(fontsize=7.8, loc="upper left", ncol=2)

        ax_t.set_title(f"{dist_titles[dist]}: время {N_KEYS} поисков от log₂(n)")
        ax_t.set_xlabel("log₂(n)")
        ax_t.set_ylabel(f"время {N_KEYS} поисков, мс")
        ax_t.set_ylim(0, None)
        ax_t.grid(True, linewidth=0.35, alpha=0.7)
        ax_t.legend(fontsize=7.8, loc="upper left", ncol=2)

    fig2.suptitle(
        f"ЛР 6 (вариант {variant}): бинарный vs интерполяционный vs гибрид от log₂(n)",
        fontsize=12.5,
    )
    fig2.tight_layout()
    detail_path = out_dir / "lab06_binary_vs_interpolation.png"
    fig2.savefig(detail_path, dpi=150)
    plt.close(fig2)

    print(f"\nГрафики сохранены:\n  {all_path}\n  {detail_path}")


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
    print(f"ЛР 6 — вариант {args.variant}, seed = {seed}")

    self_check()
    if args.check_only:
        return

    results, _ = run_benchmarks(seed)
    plot_results(results, args.out, args.variant)


if __name__ == "__main__":
    main()
