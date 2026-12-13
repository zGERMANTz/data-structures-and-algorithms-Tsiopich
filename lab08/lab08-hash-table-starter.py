#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 8. Хеш-таблица с отдельным цепочечным хешированием.

Реализованы:
- полиномиальная хеш-функция poly_hash (схема Горнера, основание P = 31) и
  заведомо плохая хеш-функция bad_hash (только по первому символу);
- класс HashTable с отдельными цепочками: put, get, delete, __len__,
  __contains__, отслеживание load_factor и автоматический _rehash() при
  alpha > 0.75 (удвоение числа бакетов с полным перераспределением пар);
- программная проверка инвариантов и верификация без assert (работает под
  python -O), включая сверку с dict на случайных операциях;
- эксперимент с гистограммами длин цепочек (poly_hash vs bad_hash) с
  сопоставлением теоретическому распределению Пуассона;
- бенчмарки среднего времени get (успешный/безуспешный) и put от коэффициента
  загрузки alpha, сравнение с dict и тест эффекта rehash.

Запуск:
    python lab08-hash-table-starter.py --variant 20
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import statistics
import string
import sys
import time
import traceback
from typing import Callable


# ---------------------------------------------------------------------------
# 1. Хеш-функции для строковых ключей
# ---------------------------------------------------------------------------

P = 31  # простое основание полинома, близкое к размеру латинского алфавита


def poly_hash(key: str, mod: int) -> int:
    """Полиномиальный хеш строки по модулю mod (схема Горнера).

    h(s) = (s[0]·P^(k-1) + s[1]·P^(k-2) + ... + s[k-1]) mod mod,
    где s[i] = ord(key[i]). Остаток берётся на каждом шаге, поэтому
    промежуточные значения не растут с длиной строки.
    Основание P = 31 взаимно просто со степенями двойки (ёмкостью бакетов),
    благодаря чему все символы ключа влияют на все биты индекса.
    """
    if mod <= 0:
        raise ValueError("mod должен быть положительным целым числом")
    h = 0
    for ch in key:
        h = (h * P + ord(ch)) % mod
    return h


def bad_hash(key: str, mod: int) -> int:
    """Заведомо плохая хеш-функция: учитывает только первый символ ключа.

    Все ключи с общим первым символом попадают в один и тот же бакет —
    используется в эксперименте с гистограммой длин цепочек как контрпример.
    """
    if mod <= 0:
        raise ValueError("mod должен быть положительным целым числом")
    return (ord(key[0]) if key else 0) % mod


# ---------------------------------------------------------------------------
# 2. Хеш-таблица с отдельными цепочками
# ---------------------------------------------------------------------------


class HashTable:
    """Хеш-таблица с разрешением коллизий методом отдельных цепочек.

    Каждый бакет — список пар (key, value).
    Инварианты (проверяются в check_invariants):
      1) каждая пара лежит в бакете с индексом hash_fn(key, число бакетов);
      2) сумма длин всех цепочек равна len(table);
      3) ключи внутри таблицы не повторяются;
      4) при включённом rehash выполняется load_factor <= max_load_factor.
    """

    INITIAL_CAPACITY = 8

    def __init__(
        self,
        capacity: int = INITIAL_CAPACITY,
        hash_fn: Callable[[str, int], int] = poly_hash,
        max_load_factor: float = 0.75,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity должна быть не меньше 1")
        if max_load_factor <= 0:
            raise ValueError("max_load_factor должен быть положительным")
        self._buckets: list[list[tuple[str, object]]] = [[] for _ in range(capacity)]
        self._size = 0
        self._hash_fn = hash_fn
        # max_load_factor=float("inf") отключает rehash — используется в
        # экспериментах с фиксированным числом бакетов и заданным alpha.
        self._max_load_factor = max_load_factor
        self._rehash_count = 0

    def _bucket_index(self, key: str) -> int:
        """Индекс бакета для ключа при текущем числе бакетов."""
        return self._hash_fn(key, len(self._buckets))

    @property
    def capacity(self) -> int:
        """Текущее число бакетов таблицы."""
        return len(self._buckets)

    @property
    def load_factor(self) -> float:
        """Коэффициент загрузки alpha = число элементов / число бакетов."""
        return self._size / len(self._buckets)

    @property
    def rehash_count(self) -> int:
        """Сколько раз выполнялось перехеширование _rehash()."""
        return self._rehash_count

    def put(self, key: str, value: object) -> None:
        """Вставить пару (key, value) или обновить значение существующего ключа.

        Средняя сложность: O(1 + alpha) — при alpha <= 0.75 амортизированно O(1)
        (удвоение бакетов при rehash стоит O(n) раз в Theta(n) вставок).
        Худшая сложность: O(n), если все ключи попали в одну цепочку.
        """
        idx = self._bucket_index(key)
        bucket = self._buckets[idx]
        for i, (existing_key, _) in enumerate(bucket):
            if existing_key == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self._size += 1
        if self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, key: str, default: object = None) -> object:
        """Вернуть значение по ключу или default, если ключа нет.

        Средняя сложность: O(1 + alpha) (при alpha <= 0.75 — O(1)).
        Худшая сложность: O(n).
        """
        idx = self._bucket_index(key)
        for existing_key, value in self._buckets[idx]:
            if existing_key == key:
                return value
        return default

    def delete(self, key: str) -> None:
        """Удалить ключ из таблицы; если ключа нет — возбудить KeyError.

        Средняя сложность: O(1 + alpha) (при alpha <= 0.75 — O(1)).
        Худшая сложность: O(n).
        """
        idx = self._bucket_index(key)
        bucket = self._buckets[idx]
        for i, (existing_key, _) in enumerate(bucket):
            if existing_key == key:
                bucket.pop(i)
                self._size -= 1
                return
        raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        idx = self._bucket_index(key)
        for existing_key, _ in self._buckets[idx]:
            if existing_key == key:
                return True
        return False

    def __len__(self) -> int:
        return self._size

    def _rehash(self) -> None:
        """Удвоить число бакетов и заново распределить все пары по новым индексам."""
        new_capacity = len(self._buckets) * 2
        new_buckets: list[list[tuple[str, object]]] = [[] for _ in range(new_capacity)]
        hash_fn = self._hash_fn
        for bucket in self._buckets:
            for key, value in bucket:
                new_idx = hash_fn(key, new_capacity)
                new_buckets[new_idx].append((key, value))
        self._buckets = new_buckets
        self._rehash_count += 1

    def chain_lengths(self) -> list[int]:
        """Длины всех цепочек — данные для анализа и гистограммы."""
        return [len(bucket) for bucket in self._buckets]


# ---------------------------------------------------------------------------
# 3. Верификация: инварианты, граничные случаи, сверка с dict (без assert)
# ---------------------------------------------------------------------------


class SelfCheckError(AssertionError):
    """Исключение провала самопроверки (не отключается флагом python -O)."""


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise SelfCheckError(message)


def check_invariants(table: HashTable) -> None:
    """Программная проверка всех инвариантов экземпляра HashTable."""
    n_buckets = len(table._buckets)
    expect(n_buckets >= 1, f"некорректное число бакетов: {n_buckets}")
    seen: set[str] = set()
    total = 0
    for i, bucket in enumerate(table._buckets):
        total += len(bucket)
        for key, _value in bucket:
            expected_idx = table._hash_fn(key, n_buckets)
            expect(
                expected_idx == i,
                f"ключ {key!r} лежит в бакете {i}, а должен в {expected_idx}",
            )
            expect(key not in seen, f"ключ {key!r} встречается дважды")
            seen.add(key)
    expect(
        total == len(table),
        f"сумма длин цепочек {total} не равна размеру таблицы {len(table)}",
    )
    expect(
        sum(table.chain_lengths()) == len(table),
        "chain_lengths() расходится с размером таблицы",
    )
    if math.isfinite(table._max_load_factor) and len(table) > 0:
        expect(
            table.load_factor <= table._max_load_factor + 1e-12,
            f"load_factor={table.load_factor:.4f} > {table._max_load_factor}",
        )


def random_keys(rng: random.Random, n: int, length: int = 8) -> list[str]:
    """Сгенерировать n различных случайных строковых ключей фиксированной длины."""
    keys: set[str] = set()
    while len(keys) < n:
        keys.add("".join(rng.choice(string.ascii_lowercase) for _ in range(length)))
    return list(keys)


def check_hash_functions() -> None:
    """Базовые свойства poly_hash и bad_hash."""
    for mod in (8, 31, 512, 4096):
        for s in ("", "a", "abc", "cba", "hash_table", "кириллица"):
            h_poly = poly_hash(s, mod)
            h_bad = bad_hash(s, mod)
            expect(0 <= h_poly < mod, f"poly_hash({s!r}, {mod}) вне диапазона: {h_poly}")
            expect(0 <= h_bad < mod, f"bad_hash({s!r}, {mod}) вне диапазона: {h_bad}")
            expect(h_poly == poly_hash(s, mod), "poly_hash недетерминирована")

    # Анаграммы дают разные полиномиальные хеши (порядок символов важен).
    expect(poly_hash("abc", 1009) != poly_hash("cba", 1009), "poly_hash не различает порядок")
    # bad_hash склеивает любые строки с общим первым символом.
    expect(
        bad_hash("alpha", 512) == bad_hash("astronaut", 512),
        "bad_hash обязан давать одинаковый индекс при общем первом символе",
    )


def check_basic_and_edge_cases() -> None:
    """Граничные случаи: пустая таблица, None-значения, пустой ключ, Юникод, delete."""
    t = HashTable()
    expect(len(t) == 0, "новая таблица не пуста")
    expect(t.get("нет") is None, "get отсутствующего ключа без default != None")
    expect(t.get("нет", -1) == -1, "get отсутствующего ключа не вернул default")
    expect("нет" not in t, "__contains__ вернул True для пустой таблицы")

    # Обновление значения без создания дубликата.
    t.put("a", 1)
    t.put("a", 2)
    expect(len(t) == 1 and t.get("a") == 2, "обновление существующего ключа сломано")

    # Различение хранимого None и отсутствующего ключа.
    t.put("empty_val", None)
    expect("empty_val" in t, "ключ со значением None не найден через in")
    expect(t.get("empty_val", -1) is None, "get спутал хранимое None с отсутствием ключа")

    # Пустая строка и кириллица как ключи.
    t.put("", 42)
    t.put("ключ_юникод", "значение")
    expect(t.get("") == 42, "ошибка на пустом ключе ''")
    expect(t.get("ключ_юникод") == "значение", "ошибка на кириллическом ключе")
    check_invariants(t)

    # Удаление и KeyError на повторном удалении.
    t.delete("a")
    expect("a" not in t and t.get("a") is None, "ключ 'a' остался после delete")
    try:
        t.delete("a")
    except KeyError:
        pass
    else:
        raise SelfCheckError("delete отсутствующего ключа обязан возбуждать KeyError")

    # Удаление из начала, середины и конца одной коллизионной цепочки.
    colliding = HashTable(capacity=4, hash_fn=lambda _k, _m: 0, max_load_factor=float("inf"))
    for k in ("k1", "k2", "k3", "k4"):
        colliding.put(k, k.upper())
    expect(colliding.chain_lengths() == [4, 0, 0, 0], "ожидались все 4 ключа в бакете 0")
    colliding.delete("k2")  # середина
    colliding.delete("k1")  # начало
    colliding.delete("k4")  # конец
    expect(len(colliding) == 1 and colliding.get("k3") == "K3", "ошибка цепочки при delete")
    colliding.delete("k3")
    expect(len(colliding) == 0, "таблица не опустела после удаления всех элементов")
    check_invariants(colliding)


def check_rehash_behavior() -> None:
    """Точная проверка порога alpha > 0.75 и сохранности всех пар после rehash."""
    t = HashTable(capacity=8, max_load_factor=0.75)
    # 6 / 8 == 0.75 <= 0.75 — rehash ещё не должен срабатывать.
    for i in range(6):
        t.put(f"key_{i}", i * 10)
    expect(t.capacity == 8 and t.rehash_count == 0, "преждевременный rehash при alpha == 0.75")

    # 7-й ключ даёт 7 / 8 = 0.875 > 0.75 — должен сработать _rehash() до 16 бакетов.
    t.put("key_6", 60)
    expect(t.capacity == 16 and t.rehash_count == 1, "rehash не сработал при alpha > 0.75")
    expect(len(t) == 7 and t.load_factor <= 0.75, "неверный размер/alpha после rehash")
    for i in range(7):
        expect(t.get(f"key_{i}") == i * 10, f"потерян key_{i} после rehash")
    check_invariants(t)

    # Массовая вставка 500 случайных ключей.
    rng = random.Random(0)
    t_big = HashTable()
    keys = random_keys(rng, 500)
    for idx, key in enumerate(keys):
        t_big.put(key, idx)
    expect(len(t_big) == 500, "неверный размер после вставки 500 ключей")
    expect(t_big.load_factor <= 0.75, f"alpha={t_big.load_factor:.3f} > 0.75 после вставки")
    expect(t_big.capacity == 1024, f"ожидалось 1024 бакета, получено {t_big.capacity}")
    for idx, key in enumerate(keys):
        expect(t_big.get(key) == idx, f"потеряно значение ключа {key!r} после серии rehash")
    check_invariants(t_big)


def check_against_dict(seed: int) -> None:
    """Сверка с эталоном dict на двух сериях случайных операций (2000 + 5000 шагов)."""
    configs = [
        (0, 40, 2000),
        (seed, 300, 5000),
    ]
    for cfg_seed, pool_size, n_ops in configs:
        rng = random.Random(cfg_seed)
        t = HashTable()
        etalon: dict[str, int] = {}
        keys = random_keys(rng, pool_size)
        for step in range(n_ops):
            key = rng.choice(keys)
            op = rng.random()
            if op < 0.50:
                val = rng.randint(0, 9999)
                t.put(key, val)
                etalon[key] = val
            elif op < 0.80:
                expect(
                    t.get(key, -1) == etalon.get(key, -1),
                    f"расхождение get({key!r}) на шаге {step}",
                )
                expect(
                    (key in t) == (key in etalon),
                    f"расхождение __contains__({key!r}) на шаге {step}",
                )
            else:
                if key in etalon:
                    t.delete(key)
                    del etalon[key]
                else:
                    try:
                        t.delete(key)
                    except KeyError:
                        pass
                    else:
                        raise SelfCheckError(f"отсутствующий {key!r} не дал KeyError")
            expect(len(t) == len(etalon), f"расхождение len на шаге {step}")
            if step % 500 == 0:
                check_invariants(t)
        check_invariants(t)
        for k, v in etalon.items():
            expect(t.get(k) == v, f"итоговое расхождение по ключу {k!r}")


def self_check(seed: int) -> None:
    """Запуск всех разделов самопроверки; при ошибке эксперименты не выполняются."""
    checks = (
        ("свойства хеш-функций poly_hash и bad_hash", check_hash_functions),
        ("граничные случаи, None-значения, коллизии и delete", check_basic_and_edge_cases),
        ("порог rehash (alpha > 0.75) и сохранность ключей", check_rehash_behavior),
        ("сверка с dict на 7 000 случайных операций", lambda: check_against_dict(seed)),
    )
    failed = 0
    print("self_check:")
    for name, fn in checks:
        try:
            fn()
        except SelfCheckError as err:
            print(f"  {name}: ОШИБКА — {err}")
            failed += 1
        except Exception:  # noqa: BLE001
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
# 4. Эксперимент 1: гистограммы длин цепочек (poly_hash против bad_hash)
# ---------------------------------------------------------------------------


def chain_length_experiment(
    seed: int,
    n_keys: int = 2000,
    capacity: int = 512,
) -> dict[str, list[int]]:
    """Распределение длин цепочек для poly_hash и bad_hash на одном наборе ключей."""
    rng = random.Random(seed)
    keys = random_keys(rng, n_keys)
    alpha = n_keys / capacity
    expected_empty = capacity * math.exp(-alpha)
    expected_std = math.sqrt(alpha)

    print(
        f"\n=== Эксперимент 1: длины цепочек "
        f"(n = {n_keys}, бакетов = {capacity}, alpha = {alpha:.3f}) ==="
    )
    print(
        f"  Теория Пуассона (идеальный хеш): mean = {alpha:.3f}, "
        f"std ≈ {expected_std:.3f}, пустых ≈ {expected_empty:.1f} из {capacity}"
    )

    results: dict[str, list[int]] = {}
    for name, fn in [("poly_hash", poly_hash), ("bad_hash", bad_hash)]:
        table = HashTable(capacity=capacity, hash_fn=fn, max_load_factor=float("inf"))
        for key in keys:
            table.put(key, 0)
        check_invariants(table)
        lengths = table.chain_lengths()
        results[name] = lengths

        non_empty = [x for x in lengths if x > 0]
        mean_all = statistics.mean(lengths)
        std_all = statistics.pstdev(lengths)
        mean_non_empty = statistics.mean(non_empty) if non_empty else 0.0
        print(
            f"  {name:<10} max = {max(lengths):>3}, пустых = {lengths.count(0):>3}/{capacity} "
            f"({lengths.count(0) / capacity * 100:4.1f}%), mean = {mean_all:.3f}, "
            f"std = {std_all:.3f}, среднее по непустым = {mean_non_empty:.2f}"
        )
    return results


# ---------------------------------------------------------------------------
# 5. Эксперименты 2–3: бенчмарки времени от alpha и эффект rehash
# ---------------------------------------------------------------------------

ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0]
CAPACITY = 4096
N_PROBES = 1000
REPEATS = 7
REHASH_SIZES = [500, 1000, 2000, 4000, 8000, 16000]
NO_REHASH_CAP = 64


def _warmup_cpu(seconds: float = 0.8) -> None:
    """Короткий прогрев CPU для стабилизации тактовой частоты перед замерами."""
    deadline = time.perf_counter() + seconds
    acc = 0
    while time.perf_counter() < deadline:
        acc = (acc + 1) & 0xFFFF


def bench(fn: Callable[[], None]) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам с прогревом и батчингом."""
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


def bench_once_with_setup(
    setup: Callable[[], Callable[[], None]],
) -> float:
    """Медиана времени операции, изменяющей состояние (setup пересоздаёт структуру)."""
    op = setup()
    op()  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        op = setup()
        t_start = time.perf_counter()
        op()
        times.append(time.perf_counter() - t_start)
    return statistics.median(times)


def run_benchmarks(
    seed: int,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Замеры get/put от alpha (HashTable vs dict) и тест масштабирования с/без rehash."""
    rng = random.Random(seed)
    _warmup_cpu(0.8)

    # --- Эксперимент 2: зависимость времени get и put от alpha ---
    print(
        f"\n=== Эксперимент 2: время операций от alpha "
        f"(бакетов = {CAPACITY}, N_PROBES = {N_PROBES}, медиана по {REPEATS} повторам) ==="
    )
    print(
        "  alpha | get hit HT | get hit dict | get miss HT | get miss dict "
        "| put new HT | put new dict | HT/dict (hit)"
    )
    print("  " + "-" * 101)

    alpha_rows: list[dict[str, float]] = []
    miss_keys = [f"zz_{k}" for k in random_keys(rng, N_PROBES, length=8)]
    extra_put_keys = [f"new_{k}" for k in random_keys(rng, N_PROBES, length=8)]

    for alpha in ALPHAS:
        n = int(CAPACITY * alpha)
        keys = random_keys(rng, n)
        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        etalon: dict[str, int] = {}
        for idx, key in enumerate(keys):
            table.put(key, idx)
            etalon[key] = idx

        hit_probes = [rng.choice(keys) for _ in range(N_PROBES)]

        def probe_ht_hit() -> None:
            for k in hit_probes:
                table.get(k)

        def probe_dict_hit() -> None:
            for k in hit_probes:
                etalon.get(k)

        def probe_ht_miss() -> None:
            for k in miss_keys:
                table.get(k)

        def probe_dict_miss() -> None:
            for k in miss_keys:
                etalon.get(k)

        t_ht_hit = bench(probe_ht_hit) / N_PROBES * 1e6
        t_dict_hit = bench(probe_dict_hit) / N_PROBES * 1e6
        t_ht_miss = bench(probe_ht_miss) / N_PROBES * 1e6
        t_dict_miss = bench(probe_dict_miss) / N_PROBES * 1e6

        # Замер вставки N_PROBES новых ключей поверх уже заполненной до alpha таблицы.
        def setup_ht_put() -> Callable[[], None]:
            t_copy = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
            for i_b, bucket in enumerate(table._buckets):
                t_copy._buckets[i_b] = list(bucket)
            t_copy._size = table._size

            def do_put() -> None:
                for k in extra_put_keys:
                    t_copy.put(k, 1)

            return do_put

        def setup_dict_put() -> Callable[[], None]:
            d_copy = etalon.copy()

            def do_put() -> None:
                for k in extra_put_keys:
                    d_copy[k] = 1

            return do_put

        t_ht_put = bench_once_with_setup(setup_ht_put) / N_PROBES * 1e6
        t_dict_put = bench_once_with_setup(setup_dict_put) / N_PROBES * 1e6

        row = {
            "alpha": alpha,
            "ht_hit": t_ht_hit,
            "dict_hit": t_dict_hit,
            "ht_miss": t_ht_miss,
            "dict_miss": t_dict_miss,
            "ht_put": t_ht_put,
            "dict_put": t_dict_put,
        }
        alpha_rows.append(row)
        print(
            f"  {alpha:5.2f} | {t_ht_hit:7.3f} мкс | {t_dict_hit:9.3f} мкс | "
            f"{t_ht_miss:8.3f} мкс | {t_dict_miss:10.3f} мкс | "
            f"{t_ht_put:7.3f} мкс | {t_dict_put:9.3f} мкс | {t_ht_hit / t_dict_hit:6.1f}x"
        )

    # --- Эксперимент 3: амортизированная вставка с rehash vs без rehash vs dict ---
    print(
        f"\n=== Эксперимент 3: средняя стоимость put при росте n "
        f"(rehash при alpha > 0.75 vs фикс. capacity = {NO_REHASH_CAP} vs dict) ==="
    )
    print(
        f"        n | с rehash (мкс) | без rehash cap={NO_REHASH_CAP:<3} (мкс) "
        "| dict (мкс) | alpha_фикс"
    )
    print("  " + "-" * 78)

    rehash_rows: list[dict[str, float]] = []
    max_n = max(REHASH_SIZES)
    all_keys = random_keys(rng, max_n)

    for n in REHASH_SIZES:
        sub_keys = all_keys[:n]

        def run_with_rehash() -> None:
            ht = HashTable(capacity=8, max_load_factor=0.75)
            for k in sub_keys:
                ht.put(k, 1)

        def run_no_rehash() -> None:
            ht = HashTable(capacity=NO_REHASH_CAP, max_load_factor=float("inf"))
            for k in sub_keys:
                ht.put(k, 1)

        def run_dict() -> None:
            d: dict[str, int] = {}
            for k in sub_keys:
                d[k] = 1

        t_rehash = bench(run_with_rehash) / n * 1e6
        t_norehash = bench(run_no_rehash) / n * 1e6
        t_dict = bench(run_dict) / n * 1e6
        rehash_rows.append(
            {
                "n": float(n),
                "with_rehash": t_rehash,
                "no_rehash": t_norehash,
                "dict": t_dict,
                "alpha_fixed": n / NO_REHASH_CAP,
            }
        )
        print(
            f"  {n:>7,} | {t_rehash:14.3f} | {t_norehash:24.3f} | "
            f"{t_dict:10.3f} | {n / NO_REHASH_CAP:7.2f}"
        )

    return alpha_rows, rehash_rows


# ---------------------------------------------------------------------------
# 6. Графики (гистограммы длин цепочек + время от alpha и эффект rehash)
# ---------------------------------------------------------------------------


def plot_results(
    chain_res: dict[str, list[int]],
    alpha_rows: list[dict[str, float]],
    rehash_rows: list[dict[str, float]],
    out_dir: Path,
    variant: int,
    n_keys: int = 2000,
    capacity: int = 512,
) -> None:
    """Построить и сохранить два графика для отчёта."""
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

    # --- График 1: гистограммы длин цепочек poly_hash vs bad_hash ---
    fig1, (ax_good, ax_bad) = plt.subplots(1, 2, figsize=(14.5, 5.4))

    poly_len = chain_res["poly_hash"]
    bad_len = chain_res["bad_hash"]
    alpha = n_keys / capacity

    # Левая панель: poly_hash + теоретическое распределение Пуассона.
    max_good = max(poly_len)
    ks = list(range(0, max_good + 2))
    counts_good = [poly_len.count(k) for k in ks]
    poisson_expected = [
        capacity * (alpha**k) * math.exp(-alpha) / math.factorial(k) for k in ks
    ]
    ax_good.bar(
        ks,
        counts_good,
        width=0.75,
        color="#1f77b4",
        alpha=0.82,
        edgecolor="#0d3c61",
        label="poly_hash (факт)",
    )
    ax_good.plot(
        ks,
        poisson_expected,
        color="#d62728",
        marker="o",
        linewidth=2.0,
        markersize=5,
        label=f"Пуассон(α = {alpha:.2f})",
    )
    ax_good.set_xlabel("длина цепочки в бакете")
    ax_good.set_ylabel("число бакетов (из 512)")
    ax_good.set_title(
        f"poly_hash: max = {max_good}, пустых = {poly_len.count(0)}/512"
    )
    ax_good.set_xticks(ks)
    ax_good.grid(True, axis="y", linewidth=0.4, alpha=0.7)
    ax_good.legend(fontsize=9, loc="upper right")

    # Правая панель: bad_hash (лог. ось Y, т. к. 486 пустых и 26 длинных бакетов).
    max_bad = max(bad_len)
    bins_bad = list(range(0, max_bad + 6, 4))
    ax_bad.hist(
        bad_len,
        bins=bins_bad,
        color="#d62728",
        alpha=0.82,
        edgecolor="#6e1111",
        label="bad_hash (факт)",
    )
    ax_bad.set_yscale("log")
    ax_bad.set_ylim(0.5, 900)
    ax_bad.set_xlabel("длина цепочки в бакете")
    ax_bad.set_ylabel("число бакетов (лог. шкала)")
    ax_bad.set_title(
        f"bad_hash: max = {max_bad}, пустых = {bad_len.count(0)}/512 "
        f"(занято только {capacity - bad_len.count(0)})"
    )
    ax_bad.grid(True, axis="y", which="both", linewidth=0.4, alpha=0.7)
    ax_bad.annotate(
        f"{bad_len.count(0)} пустых\nбакетов (94.9%)",
        xy=(2, bad_len.count(0)),
        xytext=(16, 300),
        arrowprops={"arrowstyle": "->", "color": "#333333"},
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fff8dc", "ec": "#999999"},
    )
    non_empty_bad = [x for x in bad_len if x > 0]
    ax_bad.annotate(
        f"26 занятых бакетов:\nдлина {min(non_empty_bad)}..{max_bad}\n"
        f"(среднее {statistics.mean(non_empty_bad):.1f})",
        xy=(statistics.mean(non_empty_bad), 6),
        xytext=(34, 45),
        arrowprops={"arrowstyle": "->", "color": "#333333"},
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#ffe4e1", "ec": "#999999"},
    )
    ax_bad.legend(fontsize=9, loc="upper right")

    fig1.suptitle(
        f"ЛР 8 (вариант {variant}): распределение длин цепочек "
        f"(n = {n_keys}, бакетов = {capacity}, α = {alpha:.2f})",
        fontsize=12.5,
    )
    fig1.tight_layout()
    hist_path = out_dir / "lab08_chain_histograms.png"
    fig1.savefig(hist_path, dpi=150)
    plt.close(fig1)

    # --- График 2: время операций от alpha + эффект rehash при росте n ---
    fig2, (ax_a, ax_r) = plt.subplots(1, 2, figsize=(14.5, 5.4))

    xs = [r["alpha"] for r in alpha_rows]
    ax_a.plot(
        xs,
        [r["ht_hit"] for r in alpha_rows],
        marker="o",
        linewidth=2.0,
        color="#1f77b4",
        label="HashTable.get (найден)",
    )
    ax_a.plot(
        xs,
        [r["ht_miss"] for r in alpha_rows],
        marker="s",
        linewidth=2.0,
        color="#d62728",
        label="HashTable.get (нет ключа)",
    )
    ax_a.plot(
        xs,
        [r["ht_put"] for r in alpha_rows],
        marker="^",
        linewidth=2.0,
        color="#ff7f0e",
        label="HashTable.put (новый ключ)",
    )
    ax_a.plot(
        xs,
        [r["dict_hit"] for r in alpha_rows],
        marker="d",
        linestyle="--",
        linewidth=1.8,
        color="#2ca02c",
        label="dict.get (эталон C)",
    )
    ax_a.axvline(
        0.75,
        color="#555555",
        linestyle=":",
        linewidth=1.4,
        label="порог rehash α = 0.75",
    )
    ax_a.set_xlabel("коэффициент загрузки α = n / m")
    ax_a.set_ylabel("среднее время операции, мкс")
    ax_a.set_title("Время get и put от α (фиксировано m = 4 096)")
    ax_a.grid(True, linewidth=0.4, alpha=0.7)
    ax_a.legend(fontsize=8.3, loc="upper left")

    ns = [r["n"] for r in rehash_rows]
    ax_r.plot(
        ns,
        [r["no_rehash"] for r in rehash_rows],
        marker="s",
        linewidth=2.0,
        color="#d62728",
        label=f"HashTable без rehash (m = {NO_REHASH_CAP})",
    )
    ax_r.plot(
        ns,
        [r["with_rehash"] for r in rehash_rows],
        marker="o",
        linewidth=2.0,
        color="#1f77b4",
        label="HashTable с rehash (α ≤ 0.75)",
    )
    ax_r.plot(
        ns,
        [r["dict"] for r in rehash_rows],
        marker="d",
        linestyle="--",
        linewidth=1.8,
        color="#2ca02c",
        label="dict (эталон C)",
    )
    ax_r.set_xlabel("число вставленных ключей n")
    ax_r.set_ylabel("среднее время одного put, мкс")
    ax_r.set_title("Амортизированный O(1) с rehash против деградации без rehash")
    ax_r.grid(True, linewidth=0.4, alpha=0.7)
    ax_r.legend(fontsize=8.5, loc="upper left")

    fig2.suptitle(
        f"ЛР 8 (вариант {variant}): влияние α и rehash на производительность HashTable",
        fontsize=12.5,
    )
    fig2.tight_layout()
    bench_path = out_dir / "lab08_time_vs_alpha.png"
    fig2.savefig(bench_path, dpi=150)
    plt.close(fig2)

    print(f"\nГрафики сохранены:\n  {hist_path}\n  {bench_path}")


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
    print(f"ЛР 8 — вариант {args.variant}, seed = {seed}")

    self_check(seed)
    if args.check_only:
        return

    chain_res = chain_length_experiment(seed)
    alpha_rows, rehash_rows = run_benchmarks(seed)
    plot_results(chain_res, alpha_rows, rehash_rows, args.out, args.variant)


if __name__ == "__main__":
    main()
