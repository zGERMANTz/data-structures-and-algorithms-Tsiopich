#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 5. Бинарное дерево поиска: обходы, вставка и удаление.

Реализация класса BST вынесена в переносимый модуль bst.py (для повторного
использования в ДЗ 2). В этом скрипте выполняются:
- полная самопроверка вставки, поиска, четырёх обходов, высоты/размера,
  удаления (все 3 случая, включая преемника с ребёнком), глобальной проверки
  инварианта с границами и сверки с эталоном set/sorted (без assert,
  работает и под python -O);
- бенчмарк поиска в случайном BST против линейного поиска в списке (in);
- дополнительный эксперимент по деградации BST на упорядоченных данных
  и сравнение высоты с идеалом log2(n) и границей AVL 1.44*log2(n);
- построение графиков (log-log и линейный от log2(n), плюс деградация).

Запуск:
    python lab05-bst-starter.py --variant 20
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import statistics
import sys
import time
import traceback
from typing import Callable

# Гарантируем импорт локального bst.py независимо от текущего рабочего каталога.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from bst import BST, Node, is_valid_bst  # noqa: E402


# ---------------------------------------------------------------------------
# 2. Верификация: инвариант BST и сверка с эталоном (docs/ai-verification.md)
# ---------------------------------------------------------------------------


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def build(keys) -> BST:
    """Дерево, полученное последовательной вставкой keys в пустое BST."""
    tree = BST()
    for k in keys:
        tree.insert(k)
    return tree


def expect_search(tree: BST, key: int, present: bool, where: str) -> None:
    """search(key) обязан вернуть именно True или False."""
    got = tree.search(key)
    expect(
        got is present,
        f"{where}: search({key}) вернул {got!r}, ожидалось {present}",
    )


TRAVERSALS = ("in_order", "pre_order", "post_order", "level_order")

# Деревья с известными обходами: идеальное дерево 4-2-6-1-3-5-7 (вставка по уровням)
# и пример лекции 5, где у узлов 10 и 14 по одному ребёнку.
KNOWN_TREES = {
    (4, 2, 6, 1, 3, 5, 7): {
        "in_order": [1, 2, 3, 4, 5, 6, 7],
        "pre_order": [4, 2, 1, 3, 6, 5, 7],
        "post_order": [1, 3, 2, 5, 7, 6, 4],
        "level_order": [4, 2, 6, 1, 3, 5, 7],
        "height": 2,
        "size": 7,
    },
    (8, 3, 10, 1, 6, 14, 4, 7, 13): {
        "in_order": [1, 3, 4, 6, 7, 8, 10, 13, 14],
        "pre_order": [8, 3, 1, 6, 4, 7, 10, 14, 13],
        "post_order": [1, 4, 7, 6, 3, 13, 14, 10, 8],
        "level_order": [8, 3, 10, 1, 6, 14, 4, 7, 13],
        "height": 3,
        "size": 9,
    },
}

# Удаление узла с двумя детьми: (ключи, удаляемый ключ, pre_order после замены
# преемником, pre_order после замены предшественником). В последних двух случаях
# у преемника (предшественника) есть свой ребёнок.
TWO_CHILDREN_CASES = [
    (
        (8, 3, 10, 1, 6, 14, 4, 7, 13),
        3,
        [8, 4, 1, 6, 7, 10, 14, 13],
        [8, 1, 6, 4, 7, 10, 14, 13],
    ),
    (
        (8, 3, 10, 1, 6, 14, 4, 7, 13),
        6,
        [8, 3, 1, 7, 4, 10, 14, 13],
        [8, 3, 1, 4, 7, 10, 14, 13],
    ),
    (
        (8, 3, 10, 1, 6, 14, 4, 7, 13),
        8,
        [10, 3, 1, 6, 4, 7, 14, 13],
        [7, 3, 1, 6, 4, 10, 14, 13],
    ),
    (
        (50, 30, 70, 60, 80, 65),
        50,
        [60, 30, 70, 65, 80],
        [30, 70, 60, 65, 80],
    ),
    (
        (50, 30, 70, 60, 80, 65),
        70,
        [50, 30, 80, 60, 65],
        [50, 30, 65, 60, 80],
    ),
]


def check_insert_search() -> None:
    """Поиск в пустом дереве, вставка, поиск есть/нет, повторная вставка."""
    tree = BST()
    expect_search(tree, 1, False, "пустое дерево")
    tree.insert(5)
    expect_search(tree, 5, True, "дерево из одного узла 5")
    expect_search(tree, 4, False, "дерево из одного узла 5")

    keys = [5, 2, 8, 1, 3, 9, 7]
    tree = build(keys)
    for k in range(11):
        expect_search(tree, k, k in keys, f"дерево из вставок {keys}")
    got = tree.in_order()
    expect(
        got == sorted(keys),
        f"in_order() после вставок {keys}: {got}, ожидалось {sorted(keys)}",
    )
    tree.insert(5)
    tree.insert(1)
    got = tree.in_order()
    expect(
        got == sorted(keys),
        f"повторная вставка 5 и 1 изменила дерево: in_order() = {got}",
    )


def check_traversals() -> None:
    """Четыре обхода: пустое дерево и деревья с известным ответом."""
    empty = BST()
    for name in TRAVERSALS:
        got = getattr(empty, name)()
        expect(got == [], f"{name}() пустого дерева: {got}, ожидалось []")
    for keys, answer in KNOWN_TREES.items():
        tree = build(keys)
        for name in TRAVERSALS:
            got = getattr(tree, name)()
            expect(
                got == answer[name],
                f"{name}() дерева из вставок {list(keys)}: {got}, "
                f"ожидалось {answer[name]}",
            )


def check_height_size() -> None:
    """Высота в рёбрах (пустое дерево -1, один узел 0) и число узлов."""
    cases = [("пустое дерево", (), -1, 0), ("один узел 5", (5,), 0, 1)]
    cases += [
        (f"дерево из вставок {list(keys)}", keys, answer["height"], answer["size"])
        for keys, answer in KNOWN_TREES.items()
    ]
    cases.append(
        ("ключи 1, 2, ..., 50 по возрастанию (цепочка)", tuple(range(1, 51)), 49, 50)
    )
    for where, keys, height, size in cases:
        tree = build(keys)
        got_h, got_s = tree.height(), tree.size()
        expect(got_h == height, f"{where}: height() = {got_h}, ожидалось {height}")
        expect(got_s == size, f"{where}: size() = {got_s}, ожидалось {size}")


def check_delete() -> None:
    """Пустое дерево, лист, один ребёнок, корень с 2 детьми, отсутствующий, последний."""
    tree = BST()
    tree.delete(1)
    got = tree.in_order()
    expect(got == [], f"delete(1) из пустого дерева: in_order() = {got}")

    keys = [5, 2, 8, 1, 3]
    tree = build(keys)
    left = set(keys)
    steps = [
        (1, "лист 1"),
        (2, "узел 2 с одним ребёнком"),
        (5, "корень 5 с двумя детьми"),
        (4, "отсутствующий ключ 4"),
        (3, "ключ 3"),
        (8, "последний ключ 8"),
    ]
    for k, what in steps:
        tree.delete(k)
        left.discard(k)
        where = f"дерево из вставок {keys}, удаление: {what}"
        got = tree.in_order()
        expect(
            got == sorted(left),
            f"{where}: in_order() = {got}, ожидалось {sorted(left)}",
        )
        expect(is_valid_bst(tree), f"{where}: нарушен инвариант BST с границами")
        expect_search(tree, k, False, where)
        for rest in left:
            expect_search(tree, rest, True, where)
    got_h, got_s = tree.height(), tree.size()
    expect(
        got_h == -1 and got_s == 0,
        f"после удаления всех ключей: height() = {got_h}, size() = {got_s}, "
        "ожидалось -1 и 0",
    )


def check_delete_two_children() -> None:
    """Узел с двумя детьми получает ключ преемника; форму подтверждает pre_order()."""
    for keys, k, by_successor, by_predecessor in TWO_CHILDREN_CASES:
        tree = build(keys)
        tree.delete(k)
        where = f"delete({k}) в дереве из вставок {list(keys)}"
        rest = sorted(set(keys) - {k})
        got = tree.in_order()
        expect(got == rest, f"{where}: in_order() = {got}, ожидалось {rest}")
        expect(is_valid_bst(tree), f"{where}: нарушен инвариант BST")
        got = tree.pre_order()
        expect(
            got in (by_successor, by_predecessor),
            f"{where}: pre_order() = {got}; при замене преемником ожидалось "
            f"{by_successor}, предшественником — {by_predecessor}",
        )


def check_against_reference() -> None:
    """Случайные команды insert/delete: после каждой сверка с set/sorted и границами."""
    rng = random.Random(0)
    for run in range(1, 101):
        tree = BST()
        etalon: set[int] = set()
        for step in range(1, rng.randint(1, 80) + 1):
            k = rng.randint(-30, 30)
            if rng.random() < 0.6:
                tree.insert(k)
                etalon.add(k)
                op = f"insert({k})"
            else:
                tree.delete(k)
                etalon.discard(k)
                op = f"delete({k})"
            got = tree.in_order()
            expect(
                got == sorted(etalon),
                f"прогон {run}, команда №{step} {op}: "
                f"in_order() = {got}, эталон {sorted(etalon)}",
            )
            expect(
                is_valid_bst(tree),
                f"прогон {run}, команда №{step} {op}: нарушен инвариант BST",
            )
        where = f"прогон {run}, итоговое дерево"
        for k in range(-30, 31):
            expect_search(tree, k, k in etalon, where)
        n = len(etalon)
        got = tree.size()
        expect(got == n, f"{where}: size() = {got}, эталон {n}")
        for name in TRAVERSALS[1:]:
            got = getattr(tree, name)()
            expect(
                sorted(got) == sorted(etalon),
                f"{where}: {name}() содержит не те ключи: {got}",
            )
        got = tree.height()
        low, high = (-1, -1) if n == 0 else (n.bit_length() - 1, n - 1)
        expect(
            low <= got <= high,
            f"{where}: height() = {got} при {n} узлах, возможно от {low} до {high}",
        )


def check_bounds_and_degenerate() -> None:
    """Глобальная проверка инварианта (ловушка Лекции 5 §8) + вырожденная цепочка."""
    # Ловушка: 5 -> left=3, right=8; 3 -> right=7 (локально 3<5, 8>5, 7>3, но 7 > 5!).
    broken = BST()
    broken.root = Node(5)
    broken.root.left = Node(3)
    broken.root.right = Node(8)
    broken.root.left.right = Node(7)
    expect(
        not is_valid_bst(broken),
        "is_valid_bst должен отбраковывать дерево с 7 в левом поддереве 5",
    )
    expect(
        broken.in_order() == [3, 7, 5, 8],
        f"неверный in_order сломанного дерева: {broken.in_order()}",
    )

    # Цепочка из 2 000 упорядоченных ключей (превышает лимит рекурсии CPython 1000).
    chain = build(range(2_000))
    expect(chain.height() == 1_999, f"высота цепочки {chain.height()} != 1999")
    expect(chain.size() == 2_000, f"размер цепочки {chain.size()} != 2000")
    expect_search(chain, 1_999, True, "цепочка 2000")
    expect_search(chain, 2_000, False, "цепочка 2000")
    expect(
        chain.level_order() == list(range(2_000)),
        "level_order на цепочке 2000 не совпал",
    )
    chain.delete(0)
    chain.delete(1_999)
    expect(chain.size() == 1_998, "ошибка удаления из цепочки 2000")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = (
        ("вставка и поиск", check_insert_search),
        ("обходы", check_traversals),
        ("высота и размер", check_height_size),
        ("удаление", check_delete),
        ("удаление узла с двумя детьми", check_delete_two_children),
        ("сверка с эталоном set/sorted", check_against_reference),
        ("инвариант с границами и цепочка 2000", check_bounds_and_degenerate),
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
# 3. Бенчмарк: поиск в BST против поиска в списке (docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
SIZES_DEGRAD = [250, 500, 1_000, 2_000, 4_000]
REPEATS = 7
QUERIES = 1_000        # число поисков на один замер
QUERIES_DEGRAD = 500   # число поисков в эксперименте деградации


def _warmup_cpu(seconds: float = 0.8) -> None:
    """Короткий прогрев CPU для стабилизации частоты перед замерами."""
    deadline = time.perf_counter() + seconds
    acc = 0
    while time.perf_counter() < deadline:
        acc = (acc + 1) & 0xFFFF


def bench(fn: Callable[[], None]) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам, с прогревом.

    Для вызовов быстрее 5 мс выполняется пакет из нескольких прогонов с делением
    на размер пакета для устранения шума таймера ОС.
    """
    t0 = time.perf_counter()
    fn()  # прогрев — не учитывается
    t_warm = time.perf_counter() - t0

    loops = 1
    if t_warm < 0.005:
        loops = max(1, min(100, int(0.015 / max(t_warm, 1e-6))))

    times = []
    for _ in range(REPEATS):
        t_start = time.perf_counter()
        for _ in range(loops):
            fn()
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
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Сравнение поиска в BST и списке + эксперимент деградации на упорядоченных."""
    rng = random.Random(seed)
    _warmup_cpu(0.8)

    main_rows: list[dict[str, float]] = []
    print(
        f"\n=== Поиск ({QUERIES} запросов): случайный BST vs list (in), "
        f"медиана из {REPEATS} повторов ==="
    )
    print(
        f"{'n':>8} {'h(BST)':>7} {'log2(n)':>8} {'1.44*log2':>10} "
        f"{'h/log2':>7} {'t_bst, c':>10} {'t_list, c':>10} {'ускорение':>10}"
    )

    for n in SIZES:
        keys = rng.sample(range(10 * n), n)
        queries = [rng.randint(0, 10 * n) for _ in range(QUERIES)]
        tree = BST()
        for k in keys:
            tree.insert(k)
        h = tree.height()

        def search_bst() -> None:
            for q in queries:
                tree.search(q)

        def search_list() -> None:
            for q in queries:
                _ = q in keys

        t_bst = bench(search_bst)
        t_list = bench(search_list)
        log2_n = math.log2(n)
        avl_bound = 1.44 * log2_n
        speedup = t_list / t_bst

        main_rows.append(
            {
                "n": float(n),
                "h": float(h),
                "log2_n": log2_n,
                "avl_bound": avl_bound,
                "t_bst": t_bst,
                "t_list": t_list,
                "speedup": speedup,
            }
        )
        print(
            f"{n:>8} {h:>7} {log2_n:>8.2f} {avl_bound:>10.2f} "
            f"{h / log2_n:>7.2f} {t_bst:>10.6f} {t_list:>10.6f} {speedup:>9.1f}x"
        )

    slope_list = log_log_slope([(int(r["n"]), r["t_list"]) for r in main_rows])
    slope_bst = log_log_slope([(int(r["n"]), r["t_bst"]) for r in main_rows])
    print(f"  Наклон log-log list (in): {slope_list:.3f} (теория O(n): 1.00)")
    print(
        f"  Наклон log-log BST:       {slope_bst:.3f} "
        "(для O(log n) анализируется t(log2 n))"
    )

    # Эксперимент деградации BST на упорядоченных ключах (мостик к AVL и ДЗ 2).
    degrad_rows: list[dict[str, float]] = []
    deg_rng = random.Random(seed + 1_000)
    print(
        f"\n=== Деградация BST на упорядоченных данных ({QUERIES_DEGRAD} поисков) ==="
    )
    print(
        f"{'n':>6} {'h_rand':>7} {'h_sort':>7} "
        f"{'t_bst_rand':>11} {'t_bst_sort':>11} {'t_list':>11} {'деградация':>11}"
    )

    for n in SIZES_DEGRAD:
        rand_keys = deg_rng.sample(range(10 * n), n)
        sorted_keys = sorted(rand_keys)
        queries = [deg_rng.randint(0, 10 * n) for _ in range(QUERIES_DEGRAD)]

        tree_rand = build(rand_keys)
        tree_sort = build(sorted_keys)

        def s_rand() -> None:
            for q in queries:
                tree_rand.search(q)

        def s_sort() -> None:
            for q in queries:
                tree_sort.search(q)

        def s_list() -> None:
            for q in queries:
                _ = q in rand_keys

        t_rand = bench(s_rand)
        t_sort = bench(s_sort)
        t_lst = bench(s_list)
        ratio = t_sort / t_rand

        degrad_rows.append(
            {
                "n": float(n),
                "h_rand": float(tree_rand.height()),
                "h_sort": float(tree_sort.height()),
                "t_rand": t_rand,
                "t_sort": t_sort,
                "t_list": t_lst,
                "ratio": ratio,
            }
        )
        print(
            f"{n:>6} {tree_rand.height():>7} {tree_sort.height():>7} "
            f"{t_rand:>11.6f} {t_sort:>11.6f} {t_lst:>11.6f} {ratio:>10.1f}x"
        )

    slope_deg_sort = log_log_slope([(int(r["n"]), r["t_sort"]) for r in degrad_rows])
    slope_deg_list = log_log_slope([(int(r["n"]), r["t_list"]) for r in degrad_rows])
    print(
        f"  Наклон log-log BST (упорядоченный): {slope_deg_sort:.3f} (деградация до O(n)!)"
    )
    print(f"  Наклон log-log list (in):           {slope_deg_list:.3f}")

    return main_rows, degrad_rows


# ---------------------------------------------------------------------------
# 4. Графики (log-log, линейный от log2(n), высота и деградация BST)
# ---------------------------------------------------------------------------


def plot_results(
    main_rows: list[dict[str, float]],
    degrad_rows: list[dict[str, float]],
    out_dir: Path,
    variant: int,
) -> None:
    """Построить и сохранить графики поиска BST vs list и деградации высоты."""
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

    ns = [int(r["n"]) for r in main_rows]
    hs = [int(r["h"]) for r in main_rows]
    log2_ns = [r["log2_n"] for r in main_rows]
    avl_bounds = [r["avl_bound"] for r in main_rows]
    t_bst_ms = [r["t_bst"] * 1000 for r in main_rows]
    t_list_ms = [r["t_list"] * 1000 for r in main_rows]

    slope_list = log_log_slope([(int(r["n"]), r["t_list"]) for r in main_rows])

    # 1. График поиска: log-log (BST vs list) + линейный t_bst(log2 n) по reproducibility.md.
    fig, (ax_ll, ax_lin) = plt.subplots(1, 2, figsize=(14.2, 5.2))

    ax_ll.plot(
        ns,
        t_list_ms,
        marker="s",
        color="#d62728",
        linewidth=2.0,
        label=f"list (in), O(n) (наклон k≈{slope_list:.2f})",
    )
    ax_ll.plot(
        ns,
        t_bst_ms,
        marker="o",
        color="#1f77b4",
        linewidth=2.0,
        label="BST (случайный), O(log n)",
    )
    ref_n = [t_list_ms[0] * (x / ns[0]) for x in ns]
    ax_ll.plot(ns, ref_n, "--", color="grey", alpha=0.65, label="ориентир O(n)")
    ax_ll.set_xscale("log")
    ax_ll.set_yscale("log")
    ax_ll.set_xlabel("число элементов n")
    ax_ll.set_ylabel(f"время {QUERIES} поисков, мс")
    ax_ll.set_title("Сравнение поиска: BST против list (log-log)")
    ax_ll.grid(True, which="both", linewidth=0.35, alpha=0.7)
    ax_ll.legend(fontsize=8.5, loc="upper left")

    # Правая панель: линейные оси t_bst от log2(n) — для O(log n) это прямая!
    ax_lin.plot(
        log2_ns,
        t_bst_ms,
        marker="o",
        color="#1f77b4",
        linewidth=2.0,
        label=f"t_bst ({QUERIES} поисков)",
    )
    for x, y, h_val, n_val in zip(log2_ns, t_bst_ms, hs, ns):
        ax_lin.annotate(
            f"n={n_val // 1000}K\nh={h_val}",
            xy=(x, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
        )
    ax_lin.set_xlabel("log₂(n)")
    ax_lin.set_ylabel(f"время {QUERIES} поисков в BST, мс")
    ax_lin.set_title("Линейность поиска в случайном BST от log₂(n)")
    ax_lin.set_ylim(0, max(t_bst_ms) * 1.32)
    ax_lin.grid(True, linewidth=0.35, alpha=0.7)
    ax_lin.legend(fontsize=8.5, loc="upper left")

    fig.suptitle(
        f"ЛР 5 (вариант {variant}): поиск в BST против линейного поиска в списке",
        fontsize=12,
    )
    fig.tight_layout()
    search_path = out_dir / "lab05_bst_vs_list.png"
    fig.savefig(search_path, dpi=150)
    plt.close(fig)

    # 2. График высоты случайного BST (vs идеал и AVL) + деградация на упорядоченных.
    fig2, (ax_h, ax_deg) = plt.subplots(1, 2, figsize=(14.2, 5.2))

    ax_h.plot(
        log2_ns,
        hs,
        marker="o",
        color="#1f77b4",
        linewidth=2.0,
        label="факт: h(BST) на случайных данных",
    )
    ax_h.plot(
        log2_ns,
        avl_bounds,
        marker="^",
        linestyle="--",
        color="#2ca02c",
        linewidth=1.8,
        label="граница AVL: 1.44·log₂(n)",
    )
    ax_h.plot(
        log2_ns,
        log2_ns,
        marker="s",
        linestyle=":",
        color="grey",
        linewidth=1.6,
        label="идеал: log₂(n)",
    )
    ax_h.set_xlabel("log₂(n)")
    ax_h.set_ylabel("высота дерева h (в рёбрах)")
    ax_h.set_title("Высота случайного BST vs идеал и граница AVL")
    ax_h.grid(True, linewidth=0.35, alpha=0.7)
    ax_h.legend(fontsize=8.5, loc="upper left")

    d_ns = [int(r["n"]) for r in degrad_rows]
    d_rand = [r["t_rand"] * 1000 for r in degrad_rows]
    d_sort = [r["t_sort"] * 1000 for r in degrad_rows]
    d_list = [r["t_list"] * 1000 for r in degrad_rows]
    slope_d_sort = log_log_slope([(int(r["n"]), r["t_sort"]) for r in degrad_rows])
    slope_d_list = log_log_slope([(int(r["n"]), r["t_list"]) for r in degrad_rows])

    ax_deg.plot(
        d_ns,
        d_sort,
        marker="o",
        color="#d62728",
        linewidth=2.0,
        label=f"BST упорядоченный, h=n−1 (k≈{slope_d_sort:.2f})",
    )
    ax_deg.plot(
        d_ns,
        d_list,
        marker="s",
        linestyle="--",
        color="#ff7f0e",
        linewidth=1.8,
        label=f"list (in) на C (k≈{slope_d_list:.2f})",
    )
    ax_deg.plot(
        d_ns,
        d_rand,
        marker="^",
        color="#1f77b4",
        linewidth=2.0,
        label="BST случайный, h≈O(log n)",
    )
    ax_deg.set_xscale("log")
    ax_deg.set_yscale("log")
    ax_deg.set_xlabel("число элементов n")
    ax_deg.set_ylabel(f"время {QUERIES_DEGRAD} поисков, мс")
    ax_deg.set_title("Деградация BST на упорядоченных данных (log-log)")
    ax_deg.grid(True, which="both", linewidth=0.35, alpha=0.7)
    ax_deg.legend(fontsize=8.2, loc="upper left")

    fig2.suptitle(
        f"ЛР 5 (вариант {variant}): высота дерева, граница AVL и деградация BST",
        fontsize=12,
    )
    fig2.tight_layout()
    degrad_path = out_dir / "lab05_height_and_degradation.png"
    fig2.savefig(degrad_path, dpi=150)
    plt.close(fig2)

    print(f"\nГрафики сохранены:\n  {search_path}\n  {degrad_path}")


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
    print(f"ЛР 5 — вариант {args.variant}, seed = {seed}")

    self_check()
    if args.check_only:
        return

    main_rows, degrad_rows = run_benchmarks(seed)
    plot_results(main_rows, degrad_rows, args.out, args.variant)


if __name__ == "__main__":
    main()
