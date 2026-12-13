#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 4. Кейс hh.ru «Семантический подбор резюме и вакансий» (КИМ-04).

Реализованы:
- точный поиск k ближайших вакансий по косинусной близости (линейный скан
  с векторными операциями на numpy и собственной логикой отбора);
- приближённый поиск LSH (бакетизация случайными гиперплоскостями: m-битная
  подпись знаков скалярных произведений) на собственной хеш-таблице
  BucketHashTable с цепочечным хешированием и автоматическим rehash;
- многотабличный режим LSH (L = 4) для демонстрации управления компромиссом
  «скорость — полнота»;
- верификация без assert (работает под python -O), включая проверку точного
  поиска на эталонных соответствиях варианта 20 (embeddings_ground_truth.json);
- бенчмарки (прогрев, 7 повторов, медиана) для m ∈ {2, 4, 6, 8, 12, 16} и
  построение графиков «время — recall@k» и вероятности совпадения LSH-подписей.

Запуск:
    python dz04-semantic-matching-starter.py --variant 20
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Callable

import numpy as np

Vector = list[float]

DIM = 24
K = 10
M_BITS = [2, 4, 6, 8, 12, 16]
MULTI_M_BITS = [4, 8, 12, 16]
MULTI_L = 4
N_QUERIES = 200
REPEATS = 7


# ---------------------------------------------------------------------------
# 1. Загрузка данных варианта (generate_data.py --only embeddings)
# ---------------------------------------------------------------------------


def load_embeddings_csv(path: Path) -> tuple[list[str], np.ndarray]:
    """Загрузить CSV «id,d00,...,dXX» в список строковых ID и матрицу float64."""
    ids: list[str] = []
    rows: list[list[float]] = []
    with open(path, encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            return [], np.empty((0, 0), dtype=np.float64)
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            ids.append(parts[0])
            rows.append([float(x) for x in parts[1:]])
    return ids, np.asarray(rows, dtype=np.float64)


def normalize_matrix(mat: np.ndarray) -> np.ndarray:
    """Построчно нормировать матрицу векторов к единичной L2-норме."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return mat / norms


# ---------------------------------------------------------------------------
# 2. Точный поиск: косинусная близость и линейный скан
# ---------------------------------------------------------------------------


def cosine_similarity(u: Vector | np.ndarray, v: Vector | np.ndarray) -> float:
    """Косинусная близость ненулевых векторов u и v. Сложность: O(d)."""
    ua = np.asarray(u, dtype=np.float64)
    va = np.asarray(v, dtype=np.float64)
    nu = float(np.linalg.norm(ua))
    nv = float(np.linalg.norm(va))
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return float(np.dot(ua, va) / (nu * nv))


def _select_top_k_indices(scores: np.ndarray, orig_indices: list[int] | None, k: int) -> list[int]:
    """Собственный отбор k индексов с максимальным score (при равенстве — меньший индекс)."""
    n = len(scores)
    if n == 0 or k <= 0:
        return []
    k_eff = min(k, n)
    if orig_indices is None:
        pairs = [(-float(scores[i]), i) for i in range(n)]
    else:
        pairs = [(-float(scores[pos]), orig_indices[pos]) for pos in range(n)]
    best = heapq.nsmallest(k_eff, pairs)
    return [idx for _neg_score, idx in best]


def exact_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Линейный скан по базе списков: индексы k ближайших к query векторов.

    Сложность: O(N * d + N * log k) по времени, O(N) по памяти.
    Если k > N, возвращает все N индексов в порядке убывания косинуса.
    """
    if not base or k <= 0:
        return []
    q_arr = np.asarray(query, dtype=np.float64)
    q_norm = float(np.linalg.norm(q_arr))
    b_arr = np.asarray(base, dtype=np.float64)
    b_norms = np.linalg.norm(b_arr, axis=1)
    denom = np.where((b_norms == 0.0) | (q_norm == 0.0), 1.0, b_norms * q_norm)
    scores = (b_arr @ q_arr) / denom
    return _select_top_k_indices(scores, None, k)


def exact_top_k_unit(query_unit: np.ndarray, base_unit: np.ndarray, k: int) -> list[int]:
    """Точный линейный скан по преднормализованным векторам: O(N*d + N*log k)."""
    if base_unit.shape[0] == 0 or k <= 0:
        return []
    scores = base_unit @ query_unit
    return _select_top_k_indices(scores, None, k)


# ---------------------------------------------------------------------------
# 3. Ускорение: LSH (случайные гиперплоскости) + собственная BucketHashTable
# ---------------------------------------------------------------------------


def random_hyperplanes(m: int, dim: int, rng: random.Random) -> list[Vector]:
    """Сгенерировать m случайных нормалей размерности dim с координатами N(0, 1)."""
    return [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(m)]


def lsh_signature(v: Vector | np.ndarray, planes: list[Vector] | np.ndarray) -> int:
    """m-битная LSH-подпись вектора: бит i = 1, если (v · plane[i]) >= 0.

    Сложность: O(m * d). Инвариантна к умножению v на положительную константу.
    """
    va = np.asarray(v, dtype=np.float64)
    pa = np.asarray(planes, dtype=np.float64)
    dots = pa @ va
    sig = 0
    for i in range(len(dots)):
        if dots[i] >= 0.0:
            sig |= 1 << i
    return sig


class BucketHashTable:
    """Собственная хеш-таблица «LSH-подпись -> список индексов» (метод цепочек).

    Реализована по образцу ЛР 8 с автоматическим rehash при load_factor > 0.75.
    Встроенные dict/set для хранения бакетов не используются.
    """

    def __init__(self, n_slots: int = 1024, max_load_factor: float = 0.75) -> None:
        if n_slots < 1:
            raise ValueError("n_slots должен быть >= 1")
        self._slots: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_slots)]
        self._num_keys = 0
        self._max_load_factor = max_load_factor

    def _slot_index(self, signature: int) -> int:
        """Хеш-функция целой подписи (смешивание Кнута + остаток) за O(1)."""
        mixed = (signature * 2654435761) & 0xFFFFFFFF
        return mixed % len(self._slots)

    def _rehash(self) -> None:
        """Удвоить число слотов и перераспределить бакеты за O(B)."""
        new_cap = len(self._slots) * 2
        new_slots: list[list[tuple[int, list[int]]]] = [[] for _ in range(new_cap)]
        for chain in self._slots:
            for sig, indices in chain:
                slot = ((sig * 2654435761) & 0xFFFFFFFF) % new_cap
                new_slots[slot].append((sig, indices))
        self._slots = new_slots

    def add(self, signature: int, index: int) -> None:
        """Добавить индекс вектора в бакет его подписи; амортизированно O(1)."""
        slot = self._slot_index(signature)
        chain = self._slots[slot]
        for sig, indices in chain:
            if sig == signature:
                indices.append(index)
                return
        chain.append((signature, [index]))
        self._num_keys += 1
        if self._num_keys / len(self._slots) > self._max_load_factor:
            self._rehash()

    def get(self, signature: int) -> list[int]:
        """Вернуть список индексов бакета подписи (или [], если бакета нет) за O(1)."""
        slot = self._slot_index(signature)
        for sig, indices in self._slots[slot]:
            if sig == signature:
                return indices
        return []

    @property
    def num_buckets(self) -> int:
        """Число непустых LSH-бакетов в таблице."""
        return self._num_keys

    def bucket_sizes(self) -> list[int]:
        """Размеры всех непустых LSH-бакетов."""
        sizes: list[int] = []
        for chain in self._slots:
            for _sig, indices in chain:
                sizes.append(len(indices))
        return sizes


def build_lsh_index(
    base_unit: np.ndarray,
    m: int,
    rng: random.Random,
) -> tuple[np.ndarray, BucketHashTable]:
    """Построить один LSH-индекс: m гиперплоскостей + собственная BucketHashTable.

    Сложность построения: O(N * m * d).
    """
    dim = base_unit.shape[1]
    planes_arr = np.asarray(random_hyperplanes(m, dim, rng), dtype=np.float64)
    n_slots = max(16, min(4096, 1 << min(m, 12)))
    table = BucketHashTable(n_slots=n_slots)

    # Матричное вычисление знаков для всех N векторов базы.
    proj = base_unit @ planes_arr.T
    weights = 1 << np.arange(m, dtype=np.int64)
    sigs = (proj >= 0.0).astype(np.int64) @ weights
    for idx, sig in enumerate(sigs.tolist()):
        table.add(sig, idx)
    return planes_arr, table


def lsh_top_k(
    query: Vector,
    base: list[Vector],
    k: int,
    planes: list[Vector],
    table: BucketHashTable,
) -> list[int]:
    """Приближённый поиск для списков (совместимость со стартером)."""
    sig = lsh_signature(query, planes)
    candidates = table.get(sig)
    if not candidates:
        return []
    sub_base = [base[i] for i in candidates]
    local_best = exact_top_k(query, sub_base, k)
    return [candidates[pos] for pos in local_best]


def lsh_top_k_unit(
    query_unit: np.ndarray,
    base_unit: np.ndarray,
    k: int,
    planes_arr: np.ndarray,
    table: BucketHashTable,
) -> tuple[list[int], int]:
    """Приближённый поиск по преднормализованным векторам (возвращает top-k и |B|).

    Сложность одного запроса: O(m * d + |B| * d + |B| * log k),
    где |B| — число кандидатов в бакете подписи запроса.
    """
    dots = planes_arr @ query_unit
    sig = 0
    for i in range(len(dots)):
        if dots[i] >= 0.0:
            sig |= 1 << i
    candidates = table.get(sig)
    if not candidates:
        return [], 0
    scores = base_unit[candidates] @ query_unit
    return _select_top_k_indices(scores, candidates, k), len(candidates)


def lsh_multi_top_k_unit(
    query_unit: np.ndarray,
    base_unit: np.ndarray,
    k: int,
    tables: list[tuple[np.ndarray, BucketHashTable]],
) -> tuple[list[int], int]:
    """Многотабличный LSH (L таблиц): объединение кандидатов + точный отбор."""
    seen: set[int] = set()
    for planes_arr, table in tables:
        dots = planes_arr @ query_unit
        sig = 0
        for i in range(len(dots)):
            if dots[i] >= 0.0:
                sig |= 1 << i
        seen.update(table.get(sig))
    if not seen:
        return [], 0
    candidates = list(seen)
    scores = base_unit[candidates] @ query_unit
    return _select_top_k_indices(scores, candidates, k), len(candidates)


def recall_at_k(exact_ids: list[int], approx_ids: list[int]) -> float:
    """Доля точных top-k ответов, найденных приближённым поиском (0.0..1.0)."""
    if not exact_ids:
        return 1.0 if not approx_ids else 0.0
    return len(set(exact_ids) & set(approx_ids)) / len(exact_ids)


# ---------------------------------------------------------------------------
# 4. Верификация без assert (работает под python -O)
# ---------------------------------------------------------------------------


class SelfCheckError(AssertionError):
    """Исключение провала самопроверки (не отключается под python -O)."""


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise SelfCheckError(message)


def _reference_cosine(u: Vector, v: Vector) -> float:
    """Эталон из стандартной библиотеки: косинус через math.fsum и math.sqrt."""
    dot = math.fsum(x * y for x, y in zip(u, v))
    norm_u = math.sqrt(math.fsum(x * x for x in u))
    norm_v = math.sqrt(math.fsum(y * y for y in v))
    return dot / (norm_u * norm_v)


def _reference_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Эталон точного поиска: sorted() по убыванию косинуса, при равенстве — индекс."""
    order = sorted(
        range(len(base)),
        key=lambda i: (-_reference_cosine(query, base[i]), i),
    )
    return order[:k]


def check_table_invariants(table: BucketHashTable) -> None:
    """Проверить инварианты собственной BucketHashTable."""
    seen: set[int] = set()
    total_keys = 0
    for slot_idx, chain in enumerate(table._slots):
        for sig, _indices in chain:
            expect(table._slot_index(sig) == slot_idx, f"подпись {sig} не в своём слоте")
            expect(sig not in seen, f"дубликат подписи {sig}")
            seen.add(sig)
            total_keys += 1
    expect(total_keys == table.num_buckets, "счётчик бакетов расходится с цепочками")


def self_check() -> None:
    """Граничные случаи, инварианты, сверка с эталонами (math/sorted/dict)."""
    # 1. Косинусная близость.
    expect(math.isclose(cosine_similarity([1.0, 0.0], [2.0, 0.0]), 1.0), "cos(0) != 1")
    expect(
        math.isclose(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0, abs_tol=1e-12),
        "cos(90) != 0",
    )
    expect(math.isclose(cosine_similarity([1.0, 2.0], [-1.0, -2.0]), -1.0), "cos(180) != -1")

    # 2. Точный поиск: граничные случаи и 200 случайных сверок с эталоном.
    expect(exact_top_k([1.0, 0.0], [], 5) == [], "пустая база")
    expect(exact_top_k([1.0, 0.0], [[5.0, 0.0]], 1) == [0], "база из одного вектора")
    expect(
        exact_top_k([1.0, 0.0], [[1.0, 1.0], [1.0, 0.1]], 5) == [1, 0],
        "k > размера базы",
    )
    expect(
        exact_top_k([1.0, 0.0], [[2.0, 0.0], [5.0, 0.0]], 2) == [0, 1],
        "при равных косинусах порядок должен быть по индексу",
    )
    rng = random.Random(0)
    for _ in range(200):
        base = [
            [rng.gauss(0.0, 1.0) for _ in range(5)]
            for _ in range(rng.randint(1, 40))
        ]
        query = [rng.gauss(0.0, 1.0) for _ in range(5)]
        k = rng.randint(1, len(base) + 2)
        expect(
            exact_top_k(query, base, k) == _reference_top_k(query, base, k),
            "расхождение exact_top_k с эталоном",
        )

    # 3. LSH-подпись: диапазон и инвариантность к положительному масштабированию.
    planes = random_hyperplanes(6, 5, random.Random(2))
    expect(len(planes) == 6 and all(len(p) == 5 for p in planes), "размерность гиперплоскостей")
    vec = [0.5, -1.0, 2.0, 0.1, -0.3]
    sig = lsh_signature(vec, planes)
    expect(0 <= sig < (1 << 6), f"подпись вне диапазона: {sig}")
    expect(lsh_signature([3.5 * x for x in vec], planes) == sig, "нет инвариантности к масштабу")

    # 4. Собственная BucketHashTable (с коллизиями и rehash) против dict.
    table = BucketHashTable(n_slots=8)
    ref_dict: dict[int, list[int]] = {}
    rng_ht = random.Random(1)
    for idx in range(300):
        s_val = rng_ht.randrange(64)
        table.add(s_val, idx)
        ref_dict.setdefault(s_val, []).append(idx)
    check_table_invariants(table)
    for s_val in range(64):
        expect(table.get(s_val) == ref_dict.get(s_val, []), f"расхождение бакета {s_val}")

    # 5. recall@k.
    expect(recall_at_k([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0, "recall 1.0")
    expect(recall_at_k([1, 2, 3, 4], [5, 6, 7, 8]) == 0.0, "recall 0.0")
    expect(recall_at_k([1, 2, 3, 4], [1, 2, 9, 9]) == 0.5, "recall 0.5")
    expect(recall_at_k([1, 2], []) == 0.0, "recall пустого ответа")
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 5. Эксперименты на данных варианта 20 + графики
# ---------------------------------------------------------------------------


def _warmup_cpu(seconds: float = 0.6) -> None:
    deadline = time.perf_counter() + seconds
    acc = 0
    while time.perf_counter() < deadline:
        acc = (acc + 1) & 0xFFFF


def bench_per_query(fn: Callable[[np.ndarray], object], queries: np.ndarray) -> float:
    """Медиана времени одного запроса (в секундах) по REPEATS прогонам, с прогревом."""
    fn(queries[0])  # прогрев
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        times.append((time.perf_counter() - t0) / len(queries))
    return statistics.median(times)


def run_experiment(
    seed: int,
    resumes_csv: Path,
    vacancies_csv: Path,
    gt_json: Path,
) -> tuple[
    float,
    float,
    list[dict[str, float]],
    list[dict[str, float]],
    dict[int, list[tuple[float, float]]],
]:
    """Полный эксперимент на данных варианта 20."""
    r_ids, r_mat = load_embeddings_csv(resumes_csv)
    v_ids, v_mat = load_embeddings_csv(vacancies_csv)
    gt_data = json.loads(gt_json.read_text(encoding="utf-8"))
    gt_matches: dict[str, set[str]] = {
        rid: set(vlist) for rid, vlist in gt_data["matches"].items()
    }

    r_unit = normalize_matrix(r_mat)
    v_unit = normalize_matrix(v_mat)
    n_vac, dim = v_unit.shape
    queries = r_unit[:N_QUERIES]
    query_ids = r_ids[:N_QUERIES]

    print(
        f"\nДанные варианта: {len(r_ids):,} резюме, {n_vac:,} вакансий, "
        f"dim = {dim}, кластеров = {gt_data['k']}, запросов в серии = {N_QUERIES}"
    )

    _warmup_cpu(0.6)

    # 1. Точный поиск + верификация на эталонных соответствиях (ground truth).
    exact_answers = [exact_top_k_unit(q, v_unit, K) for q in queries]
    gt_prec_exact = statistics.fmean(
        sum(1 for vid_idx in ans if v_ids[vid_idx] in gt_matches[query_ids[i]]) / K
        for i, ans in enumerate(exact_answers)
    )
    t_exact_us = bench_per_query(lambda q: exact_top_k_unit(q, v_unit, K), queries) * 1e6
    print(
        f"\nТочный линейный скан: t = {t_exact_us:7.2f} мкс/запрос | "
        f"recall@{K} = 1.000 | точность по кластерам (ground truth) = {gt_prec_exact:.4f}"
    )

    # 2. Одиночный LSH (L = 1) для m ∈ {2, 4, 6, 8, 12, 16}.
    print(f"\n=== Одиночный LSH (L = 1, медиана по {REPEATS} повторам) ===")
    print(
        "   m | индекс мс | бакетов | ср. |B| (% базы) |  t, мкс | ускор. | "
        f"recall@{K} | кластер@{K}"
    )
    print("  " + "-" * 84)

    single_rows: list[dict[str, float]] = []
    rng = random.Random(seed)
    angle_emp: dict[int, list[tuple[float, float]]] = {}

    for m in M_BITS:
        t0 = time.perf_counter()
        planes_arr, table = build_lsh_index(v_unit, m, rng)
        t_build_ms = (time.perf_counter() - t0) * 1000
        check_table_invariants(table)

        t_lsh_us = (
            bench_per_query(
                lambda q, p=planes_arr, tbl=table: lsh_top_k_unit(q, v_unit, K, p, tbl),
                queries,
            )
            * 1e6
        )

        recalls: list[float] = []
        cand_counts: list[int] = []
        gt_hits: list[float] = []
        for i, q in enumerate(queries):
            approx_ids, n_cand = lsh_top_k_unit(q, v_unit, K, planes_arr, table)
            recalls.append(recall_at_k(exact_answers[i], approx_ids))
            cand_counts.append(n_cand)
            gt_hits.append(
                sum(1 for idx in approx_ids if v_ids[idx] in gt_matches[query_ids[i]]) / K
            )

        mean_rec = statistics.fmean(recalls)
        mean_cand = statistics.fmean(cand_counts)
        mean_gt = statistics.fmean(gt_hits)
        speedup = t_exact_us / t_lsh_us
        single_rows.append(
            {
                "m": float(m),
                "build_ms": t_build_ms,
                "buckets": float(table.num_buckets),
                "mean_cand": mean_cand,
                "cand_pct": mean_cand / n_vac * 100.0,
                "t_us": t_lsh_us,
                "speedup": speedup,
                "recall": mean_rec,
                "gt_prec": mean_gt,
            }
        )
        print(
            f"  {m:>2} | {t_build_ms:9.2f} | {table.num_buckets:7} | "
            f"{mean_cand:7.1f} ({mean_cand / n_vac * 100:5.1f}%) | "
            f"{t_lsh_us:7.2f} | {speedup:5.2f}x | {mean_rec:9.3f} | {mean_gt:10.3f}"
        )

        # Эмпирическая проверка формулы Чаррикара (1 - theta / pi)^m для m = 4, 8, 12.
        if m in (4, 8, 12):
            proj_r = r_unit[:400] @ planes_arr.T
            proj_v = v_unit[:400] @ planes_arr.T
            weights = 1 << np.arange(m, dtype=np.int64)
            sig_r = (proj_r >= 0.0).astype(np.int64) @ weights
            sig_v = (proj_v >= 0.0).astype(np.int64) @ weights
            cos_mat = np.clip(r_unit[:400] @ v_unit[:400].T, -1.0, 1.0)
            theta_mat = np.arccos(cos_mat)
            same_mat = sig_r[:, None] == sig_v[None, :]
            bins = np.linspace(0.0, math.pi, 13)
            pts: list[tuple[float, float]] = []
            for bi in range(len(bins) - 1):
                mask = (theta_mat >= bins[bi]) & (theta_mat < bins[bi + 1])
                if int(np.sum(mask)) >= 30:
                    pts.append((float(np.mean(theta_mat[mask])), float(np.mean(same_mat[mask]))))
            angle_emp[m] = pts

    # 3. Многотабличный LSH (L = 4) для демонстрации подъёма recall@K.
    print(f"\n=== Многотабличный LSH (L = {MULTI_L}, медиана по {REPEATS} повторам) ===")
    print(
        "   m | индекс мс | ср. |B| (% базы) |  t, мкс | ускор. | "
        f"recall@{K} | кластер@{K}"
    )
    print("  " + "-" * 74)

    multi_rows: list[dict[str, float]] = []
    for m in MULTI_M_BITS:
        t0 = time.perf_counter()
        tables = [build_lsh_index(v_unit, m, rng) for _ in range(MULTI_L)]
        t_build_ms = (time.perf_counter() - t0) * 1000
        t_mlsh_us = (
            bench_per_query(
                lambda q, tbls=tables: lsh_multi_top_k_unit(q, v_unit, K, tbls),
                queries,
            )
            * 1e6
        )
        recalls = []
        cand_counts = []
        gt_hits = []
        for i, q in enumerate(queries):
            approx_ids, n_cand = lsh_multi_top_k_unit(q, v_unit, K, tables)
            recalls.append(recall_at_k(exact_answers[i], approx_ids))
            cand_counts.append(n_cand)
            gt_hits.append(
                sum(1 for idx in approx_ids if v_ids[idx] in gt_matches[query_ids[i]]) / K
            )
        mean_rec = statistics.fmean(recalls)
        mean_cand = statistics.fmean(cand_counts)
        mean_gt = statistics.fmean(gt_hits)
        speedup = t_exact_us / t_mlsh_us
        multi_rows.append(
            {
                "m": float(m),
                "build_ms": t_build_ms,
                "mean_cand": mean_cand,
                "cand_pct": mean_cand / n_vac * 100.0,
                "t_us": t_mlsh_us,
                "speedup": speedup,
                "recall": mean_rec,
                "gt_prec": mean_gt,
            }
        )
        print(
            f"  {m:>2} | {t_build_ms:9.2f} | "
            f"{mean_cand:7.1f} ({mean_cand / n_vac * 100:5.1f}%) | "
            f"{t_mlsh_us:7.2f} | {speedup:5.2f}x | {mean_rec:9.3f} | {mean_gt:10.3f}"
        )

    return t_exact_us, gt_prec_exact, single_rows, multi_rows, angle_emp


def plot_results(
    t_exact_us: float,
    single_rows: list[dict[str, float]],
    multi_rows: list[dict[str, float]],
    angle_emp: dict[int, list[tuple[float, float]]],
    out_dir: Path,
    variant: int,
) -> None:
    """Построить два графика для отчёта ДЗ 4."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — графики пропущены")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    # График 1: компромисс «время — recall@10» + ускорение и доля кандидатов от m.
    fig1, (ax_pr, ax_sp) = plt.subplots(1, 2, figsize=(14.8, 5.4))

    ax_pr.plot(
        [r["t_us"] for r in single_rows],
        [r["recall"] for r in single_rows],
        marker="o",
        linewidth=2.1,
        color="#1f77b4",
        label="LSH (L = 1 таблица)",
    )
    for r in single_rows:
        ax_pr.annotate(
            f"m={int(r['m'])}",
            xy=(r["t_us"], r["recall"]),
            xytext=(5, -10 if int(r["m"]) in (2, 4) else 6),
            textcoords="offset points",
            fontsize=8.2,
            color="#0d3c61",
        )

    ax_pr.plot(
        [r["t_us"] for r in multi_rows],
        [r["recall"] for r in multi_rows],
        marker="s",
        linewidth=2.1,
        color="#2ca02c",
        label=f"Multi-LSH (L = {MULTI_L} таблицы)",
    )
    for r in multi_rows:
        ax_pr.annotate(
            f"m={int(r['m'])}",
            xy=(r["t_us"], r["recall"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8.2,
            color="#145a14",
        )

    ax_pr.scatter(
        [t_exact_us],
        [1.0],
        marker="*",
        s=190,
        color="#d62728",
        zorder=6,
        label="Точный линейный скан (recall = 1.0)",
    )
    ax_pr.set_xlabel("время одного запроса, мкс")
    ax_pr.set_ylabel(f"полнота recall@{K}")
    ax_pr.set_ylim(-0.04, 1.09)
    ax_pr.set_title("Компромисс «скорость — полнота» (лучше: левее и выше)")
    ax_pr.grid(True, linewidth=0.35, alpha=0.7)
    ax_pr.legend(fontsize=8.5, loc="lower right")

    ms = [r["m"] for r in single_rows]
    ax_sp.plot(
        ms,
        [r["speedup"] for r in single_rows],
        marker="o",
        linewidth=2.2,
        color="#d62728",
        label="ускорение t_exact / t_lsh (L = 1)",
    )
    ax_sp.set_xlabel("число гиперплоскостей m")
    ax_sp.set_ylabel("ускорение относительно линейного скана, раз", color="#d62728")
    ax_sp.tick_params(axis="y", labelcolor="#d62728")
    ax_sp.set_xticks(ms)
    ax_sp.grid(True, linewidth=0.35, alpha=0.7)

    ax_pct = ax_sp.twinx()
    ax_pct.plot(
        ms,
        [r["cand_pct"] for r in single_rows],
        marker="s",
        linestyle="--",
        linewidth=2.0,
        color="#1f77b4",
        label="доля просматриваемой базы |B|/N, %",
    )
    ax_pct.set_ylabel("доля кандидатов |B| / N, %", color="#1f77b4")
    ax_pct.tick_params(axis="y", labelcolor="#1f77b4")
    ax_sp.set_title("Влияние m на размер бакета и ускорение (L = 1)")

    h1, l1 = ax_sp.get_legend_handles_labels()
    h2, l2 = ax_pct.get_legend_handles_labels()
    ax_sp.legend(h1 + h2, l1 + l2, fontsize=8.3, loc="center right")

    fig1.suptitle(
        f"ДЗ 4 (вариант {variant}, кейс hh.ru): точный поиск против LSH-бакетизации",
        fontsize=12.5,
    )
    fig1.tight_layout()
    p1 = out_dir / "dz04_speed_vs_recall.png"
    fig1.savefig(p1, dpi=150)
    plt.close(fig1)

    # График 2: теорема Чаррикара P(sig(u)=sig(v)) = (1 - theta / pi)^m.
    fig2, ax_th = plt.subplots(figsize=(8.6, 5.0))
    thetas = np.linspace(0.0, math.pi, 200)
    colors = {4: "#1f77b4", 8: "#2ca02c", 12: "#d62728"}
    for m_val, color in colors.items():
        prob_theory = (1.0 - thetas / math.pi) ** m_val
        ax_th.plot(
            np.degrees(thetas),
            prob_theory,
            linewidth=2.0,
            color=color,
            label=f"теория (1 − θ/π)^{m_val}",
        )
        if m_val in angle_emp:
            xs_deg = [math.degrees(th) for th, _ in angle_emp[m_val]]
            ys_emp = [pr for _, pr in angle_emp[m_val]]
            ax_th.scatter(
                xs_deg,
                ys_emp,
                s=36,
                color=color,
                edgecolors="black",
                linewidths=0.5,
                zorder=5,
                label=f"факт (данные варианта, m={m_val})",
            )
    ax_th.set_xlabel("угол θ между векторами, градусы (cos θ = 1 при 0°)")
    ax_th.set_ylabel("вероятность совпадения m-битной подписи")
    ax_th.set_title("Связь LSH-подписи и косинусной близости: P = (1 − θ/π)^m")
    ax_th.grid(True, linewidth=0.35, alpha=0.7)
    ax_th.legend(fontsize=8.3, loc="upper right", ncol=2)

    fig2.tight_layout()
    p2 = out_dir / "dz04_lsh_angle_theory.png"
    fig2.savefig(p2, dpi=150)
    plt.close(fig2)

    print(f"\nГрафики сохранены:\n  {p1}\n  {p2}")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    gen_dir = repo_root / "data" / "generated"

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=gen_dir,
        help="каталог с embeddings_*.csv и embeddings_ground_truth.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="каталог для сохранения графиков",
    )
    ap.add_argument("--check-only", action="store_true", help="только самопроверка")
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    print(f"ДЗ 4 (кейс hh.ru) — вариант {args.variant}, seed = {seed}")

    self_check()
    if args.check_only:
        return

    resumes_csv = args.data_dir / "embeddings_resumes.csv"
    vacancies_csv = args.data_dir / "embeddings_vacancies.csv"
    gt_json = args.data_dir / "embeddings_ground_truth.json"
    if not resumes_csv.is_file() or not vacancies_csv.is_file() or not gt_json.is_file():
        raise SystemExit(
            f"Данные эмбеддингов не найдены в {args.data_dir}. Сгенерируйте командой:\n"
            f"  python scripts/generate_data.py --variant {args.variant} --only embeddings"
        )

    t_exact_us, _gt_prec, single_rows, multi_rows, angle_emp = run_experiment(
        seed, resumes_csv, vacancies_csv, gt_json
    )
    plot_results(t_exact_us, single_rows, multi_rows, angle_emp, args.out, args.variant)


if __name__ == "__main__":
    main()
