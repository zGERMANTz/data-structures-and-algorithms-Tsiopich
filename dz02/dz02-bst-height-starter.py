#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 2. Эксперимент: высота BST и деградация операций (КИМ-02).

Подключает переносимый модуль BST из ЛР 5 (lab05/bst.py) и выполняет:
- верификацию измерительных функций (без assert, работает под python -O):
  граничные деревья, вырожденное дерево (в т. ч. глубины 2 000 > recursionlimit),
  сверка итеративного in-order с sorted() на 200 случайных деревьях;
- измерение высоты h(n) и средней глубины узла d(n) для случайного и
  упорядоченного (1..n) потоков вставок при n ∈ {100, 300, 1000, 3000, 10000};
- замеры времени 300 операций поиска (медиана по 7 повторам) для обоих деревьев;
- построение графиков h(n) и d(n) на фоне log2(n), 1.44·log2(n) (AVL) и n,
  а также графика деградации времени поиска.

Запуск:
    python dz02-bst-height-starter.py --variant 20
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Callable

# Подключаем модуль BST из ЛР 5 (как рекомендовано в КИМ-02).
LAB05_DIR = Path(__file__).resolve().parent.parent / "lab05"
if str(LAB05_DIR) not in sys.path:
    sys.path.insert(0, str(LAB05_DIR))

from bst import BST, Node, is_valid_bst  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Итеративное построение BST (на базе класса BST из ЛР 5)
# ---------------------------------------------------------------------------


def insert_iter(root: Node | None, key: int) -> Node:
    """Итеративная вставка ключа в BST; возвращает корень дерева."""
    if root is None:
        return Node(key)
    cur = root
    while True:
        if key < cur.key:
            if cur.left is None:
                cur.left = Node(key)
                return root
            cur = cur.left
        elif key > cur.key:
            if cur.right is None:
                cur.right = Node(key)
                return root
            cur = cur.right
        else:
            return root


def build_bst_obj(keys: list[int]) -> BST:
    """Построить экземпляр BST из ЛР 5 итеративной вставкой ключей."""
    tree = BST()
    for key in keys:
        tree.insert(key)
    return tree


def build_bst(keys: list[int]) -> Node | None:
    """Построить BST и вернуть его корень (совместимость со стартером)."""
    return build_bst_obj(keys).root


# ---------------------------------------------------------------------------
# 2. Измеряемые величины: высота, сумма глубин, число узлов, итеративный in-order
# ---------------------------------------------------------------------------


def tree_height(root: Node | None) -> int:
    """Высота дерева (число рёбер от корня до самого глубокого листа).

    Пустое дерево: -1; один узел: 0. Полностью итеративно (явный стек).
    """
    if root is None:
        return -1
    max_depth = 0
    stack: list[tuple[Node, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            max_depth = depth
        if node.left is not None:
            stack.append((node.left, depth + 1))
        if node.right is not None:
            stack.append((node.right, depth + 1))
    return max_depth


def sum_depths(root: Node | None) -> int:
    """Сумма глубин всех узлов дерева (глубина корня = 0). Итеративно."""
    if root is None:
        return 0
    total = 0
    stack: list[tuple[Node, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        total += depth
        if node.left is not None:
            stack.append((node.left, depth + 1))
        if node.right is not None:
            stack.append((node.right, depth + 1))
    return total


def count_nodes(root: Node | None) -> int:
    """Число узлов дерева. Итеративно."""
    if root is None:
        return 0
    count = 0
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        count += 1
        if node.left is not None:
            stack.append(node.left)
        if node.right is not None:
            stack.append(node.right)
    return count


def avg_depth(root: Node | None) -> float:
    """Средняя глубина узла: sum_depths / count_nodes (0.0 для пустого)."""
    n = count_nodes(root)
    if n == 0:
        return 0.0
    return sum_depths(root) / n


def inorder_keys(root: Node | None) -> list[int]:
    """Итеративный симметричный обход (in-order) с явным стеком."""
    out: list[int] = []
    stack: list[Node] = []
    cur = root
    while cur is not None or stack:
        while cur is not None:
            stack.append(cur)
            cur = cur.left
        cur = stack.pop()
        out.append(cur.key)
        cur = cur.right
    return out


# ---------------------------------------------------------------------------
# 3. Верификация без assert (работает под python -O)
# ---------------------------------------------------------------------------


class SelfCheckError(AssertionError):
    """Исключение провала верификации (не отключается под python -O)."""


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise SelfCheckError(message)


def self_check() -> None:
    """Граничные деревья, аналитические формулы, глубокая цепочка, сверка с sorted()."""
    # Граничные случаи: пустое дерево и один узел.
    expect(tree_height(None) == -1, "высота пустого дерева должна быть -1")
    expect(avg_depth(None) == 0.0, "средняя глубина пустого дерева должна быть 0.0")
    expect(count_nodes(None) == 0 and inorder_keys(None) == [], "пустое дерево")

    single = build_bst([42])
    expect(tree_height(single) == 0, "высота одного узла должна быть 0")
    expect(avg_depth(single) == 0.0, "средняя глубина одного узла должна быть 0.0")
    expect(count_nodes(single) == 1 and inorder_keys(single) == [42], "один узел")

    # Идеально сбалансированное дерево из 3 узлов [2, 1, 3].
    small = build_bst([2, 1, 3])
    expect(tree_height(small) == 1, "высота [2, 1, 3] должна быть 1")
    expect(sum_depths(small) == 2, "сумма глубин [2, 1, 3] должна быть 2")
    expect(abs(avg_depth(small) - 2 / 3) < 1e-12, "средняя глубина [2, 1, 3]")

    # Вырожденное дерево 1..n (включая глубину 2000 > sys.getrecursionlimit()).
    for n in (100, 2_000):
        keys = list(range(1, n + 1))
        degenerate = build_bst(keys)
        expect(tree_height(degenerate) == n - 1, f"h(1..{n}) != {n - 1}")
        expect(
            abs(avg_depth(degenerate) - (n - 1) / 2) < 1e-12,
            f"avg_depth(1..{n}) != {(n - 1) / 2}",
        )
        expect(count_nodes(degenerate) == n, f"count_nodes(1..{n}) != {n}")
        expect(inorder_keys(degenerate) == keys, f"inorder(1..{n}) != 1..{n}")

    # Сверка с sorted() и is_valid_bst на 200 случайных деревьях.
    rng = random.Random(0)
    for _ in range(200):
        keys = rng.sample(range(-1000, 1000), rng.randint(1, 60))
        tree = build_bst_obj(keys)
        expect(inorder_keys(tree.root) == sorted(keys), "in-order != sorted()")
        expect(count_nodes(tree.root) == len(keys), "count_nodes != len(keys)")
        expect(tree_height(tree.root) == tree.height(), "tree_height != BST.height()")
        expect(is_valid_bst(tree), "нарушен глобальный инвариант BST")
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент и бенчмарк поиска (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [100, 300, 1_000, 3_000, 10_000]
N_QUERIES = 300
REPEATS = 7
RAND_TRIALS = 5  # усреднение высоты/глубины по 5 случайным деревьям на каждый n


def _warmup_cpu(seconds: float = 0.6) -> None:
    """Короткий прогрев CPU для стабилизации частоты."""
    deadline = time.perf_counter() + seconds
    acc = 0
    while time.perf_counter() < deadline:
        acc = (acc + 1) & 0xFFFF


def random_keys(n: int, rng: random.Random) -> list[int]:
    """n уникальных случайных ключей."""
    return rng.sample(range(10 * n), n)


def ordered_keys(n: int) -> list[int]:
    """n упорядоченных ключей 1..n — худший поток вставок для BST."""
    return list(range(1, n + 1))


def bench(fn: Callable[[], None]) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам с прогревом."""
    t0 = time.perf_counter()
    fn()  # прогрев — не учитывается
    t_warm = time.perf_counter() - t0

    loops = 1
    if t_warm < 0.005:
        loops = max(1, min(50, int(0.015 / max(t_warm, 1e-6))))

    times = []
    for _ in range(REPEATS):
        t_start = time.perf_counter()
        for _ in range(loops):
            fn()
        times.append((time.perf_counter() - t_start) / loops)
    return statistics.median(times)


def bench_search(tree: BST, queries: list[int]) -> float:
    """Медиана времени поиска N_QUERIES ключей в дереве tree (в секундах)."""

    def run() -> None:
        for q in queries:
            tree.search(q)

    return bench(run)


def run_experiment(seed: int) -> list[dict[str, float]]:
    """Замеры высоты, средней глубины и времени поиска на обоих потоках."""
    _warmup_cpu(0.6)
    rng = random.Random(seed)

    print(
        f"\n=== Эксперимент ДЗ 2: высота, средняя глубина и поиск "
        f"(seed = {seed}, {N_QUERIES} запросов, медиана по {REPEATS} повторам) ==="
    )
    print(
        f"{'n':>7} | {'h_случ':>6} | {'h_ср(5)':>7} | {'d_случ':>6} | "
        f"{'h_упор':>6} | {'d_упор':>7} | {'log2 n':>6} | {'1.44lg':>6} | "
        f"{'t_случ мс':>9} | {'t_упор мс':>9} | {'упор/случ':>9}"
    )
    print("-" * 108)

    rows: list[dict[str, float]] = []
    for n in SIZES:
        keys_rand = random_keys(n, rng)
        tree_rand = build_bst_obj(keys_rand)
        h_rand = tree_height(tree_rand.root)
        d_rand = avg_depth(tree_rand.root)

        # Дополнительно усредняем h и d по RAND_TRIALS случайным деревьям.
        h_trials = [h_rand]
        d_trials = [d_rand]
        for _ in range(RAND_TRIALS - 1):
            t_extra = build_bst_obj(random_keys(n, rng))
            h_trials.append(tree_height(t_extra.root))
            d_trials.append(avg_depth(t_extra.root))
        h_rand_mean = statistics.mean(h_trials)
        d_rand_mean = statistics.mean(d_trials)

        keys_ord = ordered_keys(n)
        tree_ord = build_bst_obj(keys_ord)
        h_ord = tree_height(tree_ord.root)
        d_ord = avg_depth(tree_ord.root)

        # Одинаковая доля присутствующих (100%) случайных ключей из дерева.
        q_rand = [rng.choice(keys_rand) for _ in range(N_QUERIES)]
        q_ord = [rng.choice(keys_ord) for _ in range(N_QUERIES)]
        t_rand_ms = bench_search(tree_rand, q_rand) * 1000
        t_ord_ms = bench_search(tree_ord, q_ord) * 1000

        log2_n = math.log2(n)
        avl_bound = 1.44 * log2_n
        ratio = t_ord_ms / t_rand_ms

        rows.append(
            {
                "n": float(n),
                "h_rand": float(h_rand),
                "h_rand_mean": h_rand_mean,
                "d_rand": d_rand,
                "d_rand_mean": d_rand_mean,
                "h_ord": float(h_ord),
                "d_ord": d_ord,
                "log2_n": log2_n,
                "avl_bound": avl_bound,
                "t_rand_ms": t_rand_ms,
                "t_ord_ms": t_ord_ms,
                "ratio": ratio,
            }
        )
        print(
            f"{n:>7} | {h_rand:>6} | {h_rand_mean:>7.1f} | {d_rand:>6.2f} | "
            f"{h_ord:>6} | {d_ord:>7.1f} | {log2_n:>6.2f} | {avl_bound:>6.2f} | "
            f"{t_rand_ms:>9.4f} | {t_ord_ms:>9.3f} | {ratio:>8.1f}x"
        )
    return rows


# ---------------------------------------------------------------------------
# 5. Графики
# ---------------------------------------------------------------------------


def plot_results(rows: list[dict[str, float]], out_dir: Path, variant: int) -> None:
    """Построить два графика: (1) h(n) и d(n) на фоне опорных кривых; (2) поиск."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — графики пропущены")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    ns = [r["n"] for r in rows]

    # График 1: высота h(n) и средняя глубина d(n) в log-log осях.
    fig1, (ax_h, ax_d) = plt.subplots(1, 2, figsize=(14.5, 5.4))

    ax_h.plot(
        ns,
        [r["h_ord"] for r in rows],
        marker="s",
        linewidth=2.2,
        color="#d62728",
        label="упорядоченный BST: h = n − 1",
    )
    ax_h.plot(
        ns,
        ns,
        linestyle=":",
        linewidth=1.5,
        color="#8b0000",
        label="опорная кривая n",
    )
    ax_h.plot(
        ns,
        [r["h_rand_mean"] for r in rows],
        marker="o",
        linewidth=2.2,
        color="#1f77b4",
        label="случайный BST (среднее по 5)",
    )
    ax_h.plot(
        ns,
        [r["avl_bound"] for r in rows],
        linestyle="--",
        linewidth=1.8,
        color="#ff7f0e",
        label="верхняя граница AVL: 1.44·log₂(n)",
    )
    ax_h.plot(
        ns,
        [r["log2_n"] for r in rows],
        linestyle="-.",
        linewidth=1.7,
        color="#2ca02c",
        label="нижняя граница: log₂(n)",
    )
    ax_h.set_xscale("log")
    ax_h.set_yscale("log")
    ax_h.set_xlabel("число узлов n (лог. шкала)")
    ax_h.set_ylabel("высота дерева h(n) (лог. шкала)")
    ax_h.set_title("Высота BST на фоне log₂(n), AVL и n")
    ax_h.grid(True, which="both", linewidth=0.35, alpha=0.7)
    ax_h.legend(fontsize=8.2, loc="upper left")

    ax_d.plot(
        ns,
        [r["d_ord"] for r in rows],
        marker="s",
        linewidth=2.2,
        color="#d62728",
        label="упорядоченный BST: d = (n − 1) / 2",
    )
    ax_d.plot(
        ns,
        [r["d_rand_mean"] for r in rows],
        marker="o",
        linewidth=2.2,
        color="#1f77b4",
        label="случайный BST (среднее по 5)",
    )
    ax_d.plot(
        ns,
        [2 * math.log(n) for n in ns],
        linestyle="--",
        linewidth=1.8,
        color="#ff7f0e",
        label="теория случайного BST: 2·ln(n) ≈ 1.39·log₂(n)",
    )
    ax_d.plot(
        ns,
        [r["log2_n"] for r in rows],
        linestyle="-.",
        linewidth=1.7,
        color="#2ca02c",
        label="опорная log₂(n)",
    )
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlabel("число узлов n (лог. шкала)")
    ax_d.set_ylabel("средняя глубина узла d(n) (лог. шкала)")
    ax_d.set_title("Средняя глубина узла на обоих потоках")
    ax_d.grid(True, which="both", linewidth=0.35, alpha=0.7)
    ax_d.legend(fontsize=8.2, loc="upper left")

    fig1.suptitle(
        f"ДЗ 2 (вариант {variant}): высота и средняя глубина BST (n до 10 000)",
        fontsize=12.5,
    )
    fig1.tight_layout()
    p1 = out_dir / "dz02_height_and_depth.png"
    fig1.savefig(p1, dpi=150)
    plt.close(fig1)

    # График 2: время поиска (слева) и нормированные константы случайного BST (справа).
    fig2, (ax_t, ax_c) = plt.subplots(1, 2, figsize=(14.5, 5.2))

    ax_t.plot(
        ns,
        [r["t_ord_ms"] for r in rows],
        marker="s",
        linewidth=2.2,
        color="#d62728",
        label="упорядоченный BST — O(n)",
    )
    ax_t.plot(
        ns,
        [r["t_rand_ms"] for r in rows],
        marker="o",
        linewidth=2.2,
        color="#1f77b4",
        label="случайный BST — O(log n)",
    )
    ax_t.set_xscale("log")
    ax_t.set_yscale("log")
    ax_t.set_xlabel("число узлов n (лог. шкала)")
    ax_t.set_ylabel(f"время {N_QUERIES} поисков, мс (лог. шкала)")
    ax_t.set_title("Деградация поиска на упорядоченном потоке")
    ax_t.grid(True, which="both", linewidth=0.35, alpha=0.7)
    ax_t.legend(fontsize=9, loc="upper left")

    ax_c.plot(
        ns,
        [r["h_rand_mean"] / r["log2_n"] for r in rows],
        marker="o",
        linewidth=2.1,
        color="#1f77b4",
        label="h_случ / log₂(n)",
    )
    ax_c.axhline(
        4.311 * math.log(2),
        linestyle="--",
        linewidth=1.5,
        color="#1f77b4",
        alpha=0.75,
        label="асимптотика Рида–Девруа ≈ 2.99",
    )
    ax_c.plot(
        ns,
        [r["d_rand_mean"] / r["log2_n"] for r in rows],
        marker="s",
        linewidth=2.1,
        color="#2ca02c",
        label="d_случ / log₂(n)",
    )
    ax_c.axhline(
        2 * math.log(2),
        linestyle="--",
        linewidth=1.5,
        color="#2ca02c",
        alpha=0.75,
        label="теория средней глубины 2·ln(2) ≈ 1.39",
    )
    ax_c.axhline(
        1.44,
        linestyle=":",
        linewidth=1.7,
        color="#ff7f0e",
        label="верхняя граница AVL = 1.44",
    )
    ax_c.set_xscale("log")
    ax_c.set_ylim(0.8, 3.4)
    ax_c.set_xlabel("число узлов n (лог. шкала)")
    ax_c.set_ylabel("отношение к log₂(n)")
    ax_c.set_title("Относительная высота и глубина случайного BST")
    ax_c.grid(True, which="both", linewidth=0.35, alpha=0.7)
    ax_c.legend(fontsize=8.2, loc="lower right")

    fig2.suptitle(
        f"ДЗ 2 (вариант {variant}): деградация поиска и сравнение констант с AVL",
        fontsize=12.5,
    )
    fig2.tight_layout()
    p2 = out_dir / "dz02_search_degradation.png"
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
        help="выполнить только самопроверку без замеров",
    )
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    print(f"ДЗ 2 — вариант {args.variant}, seed = {seed}")

    self_check()
    if args.check_only:
        return

    rows = run_experiment(seed)
    plot_results(rows, args.out, args.variant)


if __name__ == "__main__":
    main()
