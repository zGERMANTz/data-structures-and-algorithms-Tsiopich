#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 1. Четырёхшаговая верификация сортировки (КИМ-01, вариант 20).

Выполняет полную верификацию исходного файла dz01-ai-code.py (без его изменения)
по шагам 1–4 методики, фиксирует найденные дефекты и минимальный контрпример,
проводит бенчмарки на трёх классах входов (random, sorted, reversed) и на
упорядоченных уникальных ключах, затем повторяет ту же полную верификацию для
исправленной версии dz01_quicksort_fixed.py и строит графики.

Запуск:
    python dz01-verification-starter.py --variant 20
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
from pathlib import Path
import random
import statistics
import time
from typing import Callable

from dz01_quicksort_fixed import quicksort as quicksort_fixed


# ---------------------------------------------------------------------------
# 0. Загрузка проверяемого кода из dz01-ai-code.py (без изменений)
# ---------------------------------------------------------------------------

AI_CODE_PATH = Path(__file__).with_name("dz01-ai-code.py")


def load_quicksort() -> Callable[[list[int]], list[int]]:
    """Загружает функцию quicksort из соседнего файла dz01-ai-code.py."""
    spec = importlib.util.spec_from_file_location("dz01_ai_code", AI_CODE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Не удалось загрузить {AI_CODE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.quicksort


quicksort_orig = load_quicksort()


# ---------------------------------------------------------------------------
# 1. Шаг 1 методики: инварианты сортировки
# ---------------------------------------------------------------------------


def is_sorted(a: list[int]) -> bool:
    """Инвариант 1: последовательность упорядочена по неубыванию."""
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


def same_multiset(a: list[int], b: list[int]) -> bool:
    """Инвариант 2: b — перестановка a (мультимножества элементов совпадают)."""
    return len(a) == len(b) and Counter(a) == Counter(b)


def check_invariants(original: list[int], result: list[int]) -> list[str]:
    """Возвращает список нарушенных инвариантов (пустой список — нарушений нет)."""
    violations: list[str] = []
    if not is_sorted(result):
        violations.append("нарушен инвариант 1: результат не упорядочен по неубыванию")
    if not same_multiset(original, result):
        lost = Counter(original) - Counter(result)
        extra = Counter(result) - Counter(original)
        violations.append(
            f"нарушен инвариант 2: результат не является перестановкой входа "
            f"(len {len(result)} != {len(original)}, потеряно={dict(lost)}, "
            f"лишние={dict(extra)})"
        )
    return violations


# ---------------------------------------------------------------------------
# 2. Шаг 2 методики: репрезентативные тесты
# ---------------------------------------------------------------------------


def representative_cases(rng: random.Random) -> list[tuple[str, list[int]]]:
    """Именованные тестовые входы по всем обязательным классам."""
    return [
        ("граничный: пустой", []),
        ("граничный: 1 элемент", [42]),
        ("граничный: 2 элемента (упорядочены)", [1, 2]),
        ("граничный: 2 элемента (обратный)", [2, 1]),
        ("граничный: 2 равных элемента", [7, 7]),
        ("вырожденный: все элементы равны", [5, 5, 5, 5, 5, 5]),
        ("вырожденный: уже отсортирован (уникальные)", list(range(10))),
        ("вырожденный: обратно отсортирован (уникальные)", list(range(9, -1, -1))),
        ("вырожденный: отсортирован с дубликатами", [1, 1, 2, 3, 3, 3, 5]),
        ("типовой: случайный без дубликатов", rng.sample(range(-50, 50), 15)),
        (
            "типовой: случайный с дубликатами и отрицательными",
            [rng.randint(-5, 5) for _ in range(20)],
        ),
    ]


def run_representative_tests(
    sort_fn: Callable[[list[int]], list[int]],
    label: str,
    rng: random.Random,
) -> tuple[int, int]:
    """Прогоняет sort_fn по всем репрезентативным классам входов."""
    print(f"\n--- Шаги 1–2 ({label}): репрезентативные тесты ---")
    cases = representative_cases(rng)
    failed = 0
    for name, data in cases:
        snapshot = list(data)
        try:
            result = sort_fn(data)
        except Exception as err:  # noqa: BLE001
            print(f"  [ИСКЛЮЧЕНИЕ] {name}: {type(err).__name__}: {err}")
            failed += 1
            continue

        violations = check_invariants(snapshot, result)
        if data != snapshot:
            violations.append("побочный эффект: входной список был модифицирован")

        if violations:
            failed += 1
            print(f"  [FAIL] {name}")
            print(f"         вход={snapshot}, выход={result}")
            for msg in violations:
                print(f"         -> {msg}")
        else:
            print(f"  [ OK ] {name} (n={len(snapshot)})")
    print(f"Итого по репрезентативным тестам ({label}): {len(cases) - failed}/{len(cases)} OK")
    return len(cases) - failed, len(cases)


# ---------------------------------------------------------------------------
# 3. Шаг 3 методики: сравнение с эталоном sorted()
# ---------------------------------------------------------------------------


def compare_with_reference(
    sort_fn: Callable[[list[int]], list[int]],
    label: str,
    rng: random.Random,
    runs: int = 300,
) -> tuple[int, tuple[list[int], list[int], list[int]] | None]:
    """Сверка sort_fn с sorted() на runs случайных входах разных размеров."""
    print(f"\n--- Шаг 3 ({label}): сверка с sorted() ({runs} случайных входов) ---")
    mismatches = 0
    min_counterexample: tuple[list[int], list[int], list[int]] | None = None
    first_examples: list[tuple[list[int], list[int], list[int]]] = []

    for i in range(runs):
        # Первые 100 входов — маленькие (удобны для минимального контрпримера),
        # остальные — средние до 80 элементов, с дубликатами и отрицательными числами.
        if i < 100:
            size = rng.randint(0, 8)
            lo_val, hi_val = -3, 3
        else:
            size = rng.randint(5, 80)
            lo_val, hi_val = -20, 20
        data = [rng.randint(lo_val, hi_val) for _ in range(size)]
        expected = sorted(data)
        actual = sort_fn(list(data))
        if actual != expected:
            mismatches += 1
            if len(first_examples) < 3:
                first_examples.append((data, actual, expected))
            if min_counterexample is None or len(data) < len(min_counterexample[0]):
                min_counterexample = (data, actual, expected)

    print(f"  Проверено: {runs}, расхождений: {mismatches} ({mismatches / runs * 100:.1f}%)")
    if first_examples:
        print("  Примеры расхождений:")
        for inp, act, exp in first_examples:
            print(f"    вход={inp} -> получено={act}, ожидалось={exp}")
    if min_counterexample is not None:
        inp, act, exp = min_counterexample
        print(
            f"  Минимальный контрпример (n={len(inp)}): "
            f"вход={inp} -> получено={act}, ожидалось={exp}"
        )
    return mismatches, min_counterexample


# ---------------------------------------------------------------------------
# 4. Шаг 4 методики: бенчмарк на трёх классах входов + упорядоченные уникальные
# ---------------------------------------------------------------------------

SIZES = [500, 1_000, 2_000, 4_000, 8_000]
SMALL_QUAD_SIZES = [100, 200, 300, 500, 700, 900]
REPEATS = 7
INPUT_KINDS = ("random", "sorted", "reversed", "sorted_unique")


def _warmup_cpu(seconds: float = 0.6) -> None:
    """Короткий прогрев CPU для стабилизации частоты перед замерами."""
    deadline = time.perf_counter() + seconds
    acc = 0
    while time.perf_counter() < deadline:
        acc = (acc + 1) & 0xFFFF


def make_input(rng: random.Random, n: int, kind: str) -> list[int]:
    """Вход размера n одного из классов: random / sorted / reversed / sorted_unique."""
    if kind == "sorted_unique":
        return list(range(n))
    a = [rng.randint(-1000, 1000) for _ in range(n)]
    if kind == "sorted":
        a.sort()
    elif kind == "reversed":
        a.sort(reverse=True)
    return a


def bench(fn: Callable[[list[int]], list[int]], data: list[int]) -> float:
    """Медиана времени выполнения fn(data) по REPEATS запускам с прогревом."""
    t0 = time.perf_counter()
    fn(data)  # прогрев — не учитывается
    t_warm = time.perf_counter() - t0

    loops = 1
    if t_warm < 0.005:
        loops = max(1, min(30, int(0.015 / max(t_warm, 1e-6))))

    times = []
    for _ in range(REPEATS):
        t_start = time.perf_counter()
        for _ in range(loops):
            fn(data)
        times.append((time.perf_counter() - t_start) / loops)
    return statistics.median(times)


def run_benchmarks(
    seed: int,
) -> tuple[
    dict[str, dict[str, dict[int, float | None]]],
    dict[str, dict[int, float | None]],
]:
    """Замеры исходного quicksort, исправленного quicksort и эталона sorted()."""
    _warmup_cpu(0.6)
    print(f"\n--- Шаг 4: бенчмарки на классах входов (медиана по {REPEATS} повторам) ---")

    funcs: list[tuple[str, Callable[[list[int]], list[int]]]] = [
        ("orig (dz01-ai-code)", quicksort_orig),
        ("fixed (3-way rand)", quicksort_fixed),
        ("sorted (эталон C)", sorted),
    ]
    main_res: dict[str, dict[str, dict[int, float | None]]] = {
        kind: {name: {} for name, _ in funcs} for kind in INPUT_KINDS
    }

    rng = random.Random(seed)
    for kind in INPUT_KINDS:
        print(f"\nКласс входа: {kind}")
        print("       n | orig (мс)     | fixed (мс)  | sorted (мс) | orig/fixed")
        print("  " + "-" * 65)
        for n in SIZES:
            data = make_input(rng, n, kind)
            row_vals: dict[str, float | None] = {}
            for name, fn in funcs:
                try:
                    t_ms = bench(fn, data) * 1000
                    row_vals[name] = t_ms
                except RecursionError:
                    row_vals[name] = None
                main_res[kind][name][n] = row_vals[name]

            t_orig = row_vals["orig (dz01-ai-code)"]
            t_fix = row_vals["fixed (3-way rand)"]
            t_std = row_vals["sorted (эталон C)"]
            orig_s = f"{t_orig:10.3f} мс" if t_orig is not None else "RecursionErr "
            fix_s = f"{t_fix:8.3f} мс" if t_fix is not None else "RecursionErr"
            std_s = f"{t_std:8.3f} мс" if t_std is not None else "RecursionErr"
            ratio_s = (
                f"{t_orig / t_fix:6.2f}x"
                if (t_orig is not None and t_fix is not None and t_fix > 0)
                else "    —"
            )
            print(f"  {n:>6} | {orig_s} | {fix_s} | {std_s} | {ratio_s}")

    # Дополнительная серия на sorted_unique для n = 100..900 (до порога RecursionError),
    # чтобы наглядно подтвердить квадратичный рост O(n^2) у исходного кода.
    print("\nДеградация orig на sorted_unique (n = 100..900, до порога RecursionError):")
    print("     n | orig (мс)  | orig / n^2 (нс) | fixed (мс) | orig / fixed")
    print("  " + "-" * 64)
    quad_res: dict[str, dict[int, float | None]] = {
        "orig": {},
        "fixed": {},
        "sorted": {},
    }
    for n in SMALL_QUAD_SIZES:
        data = list(range(n))
        t_o = bench(quicksort_orig, data) * 1000
        t_f = bench(quicksort_fixed, data) * 1000
        t_s = bench(sorted, data) * 1000
        quad_res["orig"][n] = t_o
        quad_res["fixed"][n] = t_f
        quad_res["sorted"][n] = t_s
        per_n2_ns = t_o * 1e6 / (n * n)
        print(
            f"  {n:>4} | {t_o:10.3f} | {per_n2_ns:15.2f} | "
            f"{t_f:10.3f} | {t_o / t_f:8.2f}x"
        )

    return main_res, quad_res


# ---------------------------------------------------------------------------
# 5. Самопроверка каркаса верификации без assert (работает под python -O)
# ---------------------------------------------------------------------------


class SelfCheckError(AssertionError):
    """Исключение провала самопроверки каркаса (работает и под python -O)."""


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise SelfCheckError(message)


def self_check() -> None:
    """Проверяет вспомогательные функции инвариантов до основной верификации."""
    expect(is_sorted([]) and is_sorted([7]) and is_sorted([1, 2, 2, 3]), "is_sorted True")
    expect(not is_sorted([3, 1, 2]), "is_sorted False")
    expect(same_multiset([], []) and same_multiset([2, 1, 2], [1, 2, 2]), "same_multiset True")
    expect(not same_multiset([1, 1, 2], [1, 2, 2]), "same_multiset False")
    expect(not same_multiset([1, 1], [1]), "same_multiset должен ловить потерю дубликата")

    rng = random.Random(0)
    for _ in range(100):
        a = [rng.randint(-20, 20) for _ in range(rng.randint(0, 30))]
        expect(is_sorted(sorted(a)), "эталон sorted() должен быть упорядочен")
        expect(same_multiset(a, sorted(a)), "эталон sorted() должен быть перестановкой")
        expect(check_invariants(a, sorted(a)) == [], "check_invariants на sorted() != []")
    print("self_check каркаса: OK")


# ---------------------------------------------------------------------------
# 6. Графики верификации (до и после исправления + O(n^2) деградация)
# ---------------------------------------------------------------------------


def plot_results(
    main_res: dict[str, dict[str, dict[int, float | None]]],
    quad_res: dict[str, dict[int, float | None]],
    out_dir: Path,
    variant: int,
) -> None:
    """Построить и сохранить два графика для отчёта ДЗ 1."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — графики пропущены")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    # График 1: сравнение orig vs fixed vs sorted на трёх основных классах входов.
    fig1, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    titles = {
        "random": "Случайный вход (random)",
        "sorted": "Упорядоченный (sorted, [-1000..1000])",
        "reversed": "Обратный (reversed, [-1000..1000])",
    }
    for ax, kind in zip(axes, ("random", "sorted", "reversed")):
        orig_pts = [(n, main_res[kind]["orig (dz01-ai-code)"][n]) for n in SIZES]
        ok_x = [n for n, v in orig_pts if v is not None]
        ok_y = [v for _, v in orig_pts if v is not None]
        err_x = [n for n, v in orig_pts if v is None]

        if ok_x:
            ax.plot(
                ok_x,
                ok_y,
                marker="o",
                linewidth=2.0,
                color="#d62728",
                label="исходный (dz01-ai-code)",
            )
        if err_x:
            y_mark = max(ok_y) * 1.35 if ok_y else 50.0
            ax.scatter(
                err_x,
                [y_mark] * len(err_x),
                marker="x",
                s=85,
                linewidths=2.4,
                color="#8b0000",
                zorder=5,
                label="RecursionError (исходный)",
            )

        ax.plot(
            SIZES,
            [main_res[kind]["fixed (3-way rand)"][n] for n in SIZES],
            marker="s",
            linewidth=2.0,
            color="#1f77b4",
            label="исправленный (3-way rand)",
        )
        ax.plot(
            SIZES,
            [main_res[kind]["sorted (эталон C)"][n] for n in SIZES],
            marker="^",
            linestyle="--",
            linewidth=1.7,
            color="#2ca02c",
            label="sorted() (эталон C)",
        )
        ax.set_yscale("log")
        if err_x and ok_y:
            ax.set_ylim(top=max(ok_y) * 2.5)
        ax.set_xlabel("размер массива n")
        ax.set_ylabel("время, мс (лог. шкала)")
        ax.set_title(titles[kind])
        ax.grid(True, which="both", linewidth=0.35, alpha=0.7)
        ax.legend(fontsize=7.8, loc="lower right")

    fig1.suptitle(
        f"ДЗ 1 (вариант {variant}): время сортировки до и после исправления дефектов",
        fontsize=12.5,
    )
    fig1.tight_layout()
    p1 = out_dir / "dz01_before_vs_after.png"
    fig1.savefig(p1, dpi=150)
    plt.close(fig1)

    # График 2: квадратичная деградация O(n^2) на sorted_unique (n = 100..900).
    fig2, (ax_lin, ax_norm) = plt.subplots(1, 2, figsize=(14.0, 5.0))
    ns = SMALL_QUAD_SIZES
    t_orig = [quad_res["orig"][n] for n in ns]
    t_fix = [quad_res["fixed"][n] for n in ns]
    # Опорная парабола c * n^2, привязанная к точке n = 500.
    c_quad = quad_res["orig"][500] / (500**2)
    ref_n2 = [c_quad * (n**2) for n in ns]

    ax_lin.plot(
        ns, t_orig, marker="o", linewidth=2.2, color="#d62728", label="исходный (ai-code)"
    )
    ax_lin.plot(
        ns, ref_n2, linestyle="--", linewidth=1.6, color="#333333", label="опорная c · n²"
    )
    ax_lin.plot(
        ns, t_fix, marker="s", linewidth=2.0, color="#1f77b4", label="исправленный (3-way rand)"
    )
    ax_lin.axvline(
        1000,
        color="#8b0000",
        linestyle=":",
        linewidth=1.5,
        label="порог RecursionError (n ≈ 1000)",
    )
    ax_lin.set_xlabel("размер массива n (уникальные упорядоченные)")
    ax_lin.set_ylabel("время сортировки, мс")
    ax_lin.set_title("Деградация исходного кода до Θ(n²) на sorted_unique")
    ax_lin.grid(True, linewidth=0.4, alpha=0.7)
    ax_lin.legend(fontsize=8.3, loc="upper left")

    norm_orig = [quad_res["orig"][n] * 1e6 / (n * n) for n in ns]
    ax_norm.plot(
        ns,
        norm_orig,
        marker="o",
        linewidth=2.0,
        color="#d62728",
        label="t_orig(n) / n² (нс)",
    )
    ax_norm.set_ylim(0, max(norm_orig) * 1.4)
    ax_norm.set_xlabel("размер массива n")
    ax_norm.set_ylabel("t(n) / n², нс")
    ax_norm.set_title("Проверка Θ(n²): отношение t(n) / n² ≈ const")
    ax_norm.grid(True, linewidth=0.4, alpha=0.7)
    ax_norm.legend(fontsize=9, loc="upper right")

    fig2.suptitle(
        f"ДЗ 1 (вариант {variant}): подтверждение квадратичной асимптотики исходного кода",
        fontsize=12.5,
    )
    fig2.tight_layout()
    p2 = out_dir / "dz01_quadratic_degradation.png"
    fig2.savefig(p2, dpi=150)
    plt.close(fig2)

    print(f"\nГрафики сохранены:\n  {p1}\n  {p2}")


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
        help="выполнить только шаги 1–3 без бенчмарков и графиков",
    )
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    print(f"ДЗ 1 — вариант {args.variant}, seed = {seed}")

    self_check()

    # Первичная верификация исходного файла dz01-ai-code.py (шаги 1–3).
    orig_ok, orig_total = run_representative_tests(
        quicksort_orig, "исходный dz01-ai-code.py", random.Random(seed)
    )
    orig_mismatches, _ = compare_with_reference(
        quicksort_orig, "исходный dz01-ai-code.py", random.Random(seed), runs=300
    )

    # Повторная верификация исправленной версии dz01_quicksort_fixed.py (шаги 1–3).
    fix_ok, fix_total = run_representative_tests(
        quicksort_fixed, "исправленный dz01_quicksort_fixed.py", random.Random(seed)
    )
    fix_mismatches, _ = compare_with_reference(
        quicksort_fixed, "исправленный dz01_quicksort_fixed.py", random.Random(seed), runs=300
    )

    expect(
        orig_ok < orig_total and orig_mismatches > 0,
        "верификатор обязан выявлять дефект потери дубликатов в dz01-ai-code.py",
    )
    expect(
        fix_ok == fix_total and fix_mismatches == 0,
        "исправленная сортировка обязана пройти все тесты без расхождений",
    )

    if args.check_only:
        return

    # Шаг 4: бенчмарки обоих вариантов и эталона + построение графиков.
    main_res, quad_res = run_benchmarks(seed)
    plot_results(main_res, quad_res, args.out, args.variant)


if __name__ == "__main__":
    main()
