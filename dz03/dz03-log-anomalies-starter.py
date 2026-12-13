#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 3. Обнаружение аномалий в журналах событий ОС (кейс ГК «Астра», КИМ-03).

Собирает детектор аномалий из собственных структур и алгоритмов ЛР 7 и ЛР 8:
1. Частотный анализ (process, event_type) на собственной хеш-таблице HashTable
   с цепочечным хешированием, полиномиальным хешем и rehash при alpha > 0.75.
2. Поиск всплесковых аномалий в 10-секундном скользящем окне за один проход
   методом двух указателей O(n).
3. Поиск сигнатурных аномалий в поле details алгоритмом Бойера–Мура с обеими
   эвристиками (плохой символ на dict + хороший суффикс за O(m)), с учётом
   перекрывающихся вхождений.
4. Количественная верификация по файлу-ответу (precision, recall, F1) — файл-ответ
   используется исключительно на финальном этапе оценки, не при разработке.

Запуск:
    python dz03-log-anomalies-starter.py --variant 20
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import random
import statistics
import time
from typing import Callable

# Запись журнала: (timestamp_sec, process, event_type, details)
Record = tuple[float, str, str, str]

WINDOW = 10.0  # ширина скользящего окна, секунд (КИМ-03)
BURST_TYPES = ("login", "net_conn", "exec")
BURST_THRESHOLD = 15  # > 1.5 события/с одного типа (фон ~0.5 событий/с всех типов)
DEFAULT_SIGNATURES = [
    "cmd=wget ",
    "cmd=chmod +x",
    "/tmp/.cache.bin",
    "/etc/shadow",
    "sudo-misconfig",
    "/etc/cron.d/backdoor",
]


# ---------------------------------------------------------------------------
# 1. Собственная хеш-таблица с цепочками и rehash (по образцу ЛР 8)
# ---------------------------------------------------------------------------

HASH_P = 31


def poly_hash_str(text: str, mod: int) -> int:
    """Полиномиальный хеш строки по схеме Горнера (основание P = 31)."""
    h = 0
    for ch in text:
        h = (h * HASH_P + ord(ch)) % mod
    return h


def poly_hash_key(key: object, mod: int) -> int:
    """Собственная полиномиальная хеш-функция для строки или кортежа строк."""
    if isinstance(key, str):
        return poly_hash_str(key, mod)
    if isinstance(key, tuple):
        h = 0
        for part in key:
            part_h = poly_hash_str(str(part), mod)
            h = (h * 131 + part_h + 1) % mod
        return h
    return poly_hash_str(str(key), mod)


class HashTable:
    """Хеш-таблица с отдельными цепочками и автоматическим rehash при alpha > 0.75.

    Инварианты (проверяются в check_ht_invariants):
      1) каждая пара лежит в бакете с индексом _index(key);
      2) сумма длин цепочек равна self.size;
      3) дубликаты ключей отсутствуют;
      4) self.size / self.capacity <= max_load_factor.
    """

    def __init__(self, capacity: int = 8, max_load_factor: float = 0.75) -> None:
        self.capacity = capacity
        self.size = 0
        self.max_load_factor = max_load_factor
        self.buckets: list[list[tuple[object, object]]] = [[] for _ in range(capacity)]

    def _index(self, key: object) -> int:
        """Индекс бакета за O(|key|)."""
        return poly_hash_key(key, self.capacity)

    def _rehash(self) -> None:
        """Удвоить число бакетов и перераспределить все пары за O(n)."""
        new_cap = self.capacity * 2
        new_buckets: list[list[tuple[object, object]]] = [[] for _ in range(new_cap)]
        for bucket in self.buckets:
            for key, value in bucket:
                new_buckets[poly_hash_key(key, new_cap)].append((key, value))
        self.capacity = new_cap
        self.buckets = new_buckets

    def put(self, key: object, value: object) -> None:
        """Вставка или обновление; амортизированная сложность O(1) при alpha <= 0.75."""
        idx = self._index(key)
        bucket = self.buckets[idx]
        for i, (k, _) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self.size += 1
        if self.size / self.capacity > self.max_load_factor:
            self._rehash()

    def get(self, key: object, default: object = None) -> object:
        """Поиск значения по ключу; средняя сложность O(1) при alpha <= 0.75."""
        idx = self._index(key)
        for k, val in self.buckets[idx]:
            if k == key:
                return val
        return default

    def items(self) -> list[tuple[object, object]]:
        """Все пары (key, value) — для отчёта и сверки с dict/Counter."""
        out: list[tuple[object, object]] = []
        for bucket in self.buckets:
            out.extend(bucket)
        return out

    def __len__(self) -> int:
        return self.size


# ---------------------------------------------------------------------------
# 2. Алгоритм поиска подстрок: Бойер–Мур с обеими эвристиками (из ЛР 7)
# ---------------------------------------------------------------------------


def _bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа на словаре (поддерживает весь Юникод)."""
    return {ch: idx for idx, ch in enumerate(pattern)}


def _good_suffix_table(pattern: str) -> list[int]:
    """Таблица хорошего суффикса за O(m); shift[0] сохраняет перекрытия."""
    m = len(pattern)
    shift = [0] * (m + 1)
    border = [0] * (m + 1)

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

    j = border[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = border[j]
    return shift


def _bm_search_precomputed(
    text: str,
    pattern: str,
    last: dict[str, int],
    gs_shift: list[int],
) -> list[int]:
    """Поиск всех вхождений (включая перекрывающиеся) по готовым таблицам БМ."""
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return []

    positions: list[int] = []
    s = 0
    limit = n - m
    while s <= limit:
        j = m - 1
        while j >= 0 and text[s + j] == pattern[j]:
            j -= 1
        if j < 0:
            positions.append(s)
            s += gs_shift[0]
        else:
            bc_step = j - last.get(text[s + j], -1)
            s += max(bc_step, gs_shift[j + 1])
    return positions


def find_all(text: str, pattern: str) -> list[int]:
    """Все вхождения pattern в text, включая перекрывающиеся (Бойер–Мур).

    Обоснование выбора: поле details содержит печатные ASCII-символы (большой
    алфавит ~70 символов), а длины сигнатур составляют 8–20 символов. В этом
    режиме Бойер–Мур работает сублинейно O(|text| / |pattern|) в среднем,
    опережая КМП и Рабина–Карпа, а эвристика хорошего суффикса защищает от
    квадратичной деградации и гарантирует поиск всех перекрывающихся вхождений.
    """
    if not pattern or len(pattern) > len(text):
        return []
    return _bm_search_precomputed(
        text, pattern, _bad_char_table(pattern), _good_suffix_table(pattern)
    )


# ---------------------------------------------------------------------------
# 3. Этапы детектора аномалий
# ---------------------------------------------------------------------------


def _parse_timestamp(raw: str) -> float:
    """Разобрать timestamp: число секунд (float) либо ISO-8601 datetime."""
    try:
        return float(raw)
    except ValueError:
        return datetime.fromisoformat(raw).timestamp()


def parse_log(path: str | Path) -> list[Record]:
    """Чтение журнала CSV «timestamp;process;event_type;details» за O(n)."""
    records: list[Record] = []
    t_base: float | None = None
    with open(path, encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split(";", 3)
            if line_no == 0 and parts[0].lower() == "timestamp":
                continue
            if len(parts) < 4:
                continue
            ts_abs = _parse_timestamp(parts[0])
            if t_base is None:
                # Сохраняем исходное число, если оно уже относительное, иначе
                # переводим ISO-метку в секунды от начала журнала.
                t_base = 0.0 if ts_abs < 1e8 else ts_abs
            records.append((ts_abs - t_base, parts[1], parts[2], parts[3]))
    return records


def event_frequencies(records: list[Record]) -> HashTable:
    """Частоты пар (process, event_type) на собственной HashTable за O(n)."""
    table = HashTable()
    for _t, proc, etype, _details in records:
        key = (proc, etype)
        prev = table.get(key, 0)
        table.put(key, int(prev) + 1)
    return table


def burst_windows(
    records: list[Record],
    event_type: str,
    window: float,
    threshold: int,
) -> list[tuple[float, float, int]]:
    """Всплесковые окна [t; t + window) с числом событий > threshold за O(n).

    Метод двух указателей: левый указатель left проходит каждое событие типа
    event_type, правый right монотонно сдвигается вперёд, пока times[right] <
    times[left] + window. Суммарное число шагов <= 2k <= 2n.
    """
    times = [t for t, _p, e, _d in records if e == event_type]
    k = len(times)
    result: list[tuple[float, float, int]] = []
    first_left = 0
    right = 0
    for left in range(k):
        t0 = times[left]
        if left > 0 and t0 != times[left - 1]:
            first_left = left
        end_t = t0 + window
        while right < k and times[right] < end_t:
            right += 1
        cnt = right - first_left
        if cnt > threshold:
            result.append((t0, end_t, cnt))
    return result


def detect_burst_lines(
    records: list[Record],
    event_types: tuple[str, ...],
    window: float,
    threshold: int,
) -> tuple[set[int], list[dict[str, object]]]:
    """Собрать номера строк и сводку всплесковых кластеров за O(n) на тип."""
    flagged: set[int] = set()
    clusters: list[dict[str, object]] = []

    for etype in event_types:
        indexed = [(idx, rec[0]) for idx, rec in enumerate(records) if rec[2] == etype]
        k = len(indexed)
        first_left = 0
        right = 0
        raw_intervals: list[tuple[int, int, float, float, int]] = []
        for left in range(k):
            t0 = indexed[left][1]
            if left > 0 and t0 != indexed[left - 1][1]:
                first_left = left
            end_t = t0 + window
            while right < k and indexed[right][1] < end_t:
                right += 1
            cnt = right - first_left
            if cnt > threshold:
                raw_intervals.append((first_left, right - 1, t0, indexed[right - 1][1], cnt))

        if not raw_intervals:
            continue

        # Объединяем перекрывающиеся всплесковые окна одного типа в единые эпизоды.
        cur_l, cur_r, cur_t0, cur_t1, max_cnt = raw_intervals[0]
        for l_i, r_i, t0_i, t1_i, cnt_i in raw_intervals[1:]:
            if l_i <= cur_r:
                cur_r = max(cur_r, r_i)
                cur_t1 = max(cur_t1, t1_i)
                max_cnt = max(max_cnt, cnt_i)
            else:
                for pos in range(cur_l, cur_r + 1):
                    flagged.add(indexed[pos][0])
                clusters.append(
                    {
                        "event_type": etype,
                        "start_line": indexed[cur_l][0],
                        "end_line": indexed[cur_r][0],
                        "t_start": cur_t0,
                        "t_end": cur_t1,
                        "max_in_window": max_cnt,
                        "lines_count": cur_r - cur_l + 1,
                    }
                )
                cur_l, cur_r, cur_t0, cur_t1, max_cnt = l_i, r_i, t0_i, t1_i, cnt_i

        for pos in range(cur_l, cur_r + 1):
            flagged.add(indexed[pos][0])
        clusters.append(
            {
                "event_type": etype,
                "start_line": indexed[cur_l][0],
                "end_line": indexed[cur_r][0],
                "t_start": cur_t0,
                "t_end": cur_t1,
                "max_in_window": max_cnt,
                "lines_count": cur_r - cur_l + 1,
            }
        )
    return flagged, clusters


def find_signatures(
    records: list[Record],
    signatures: list[str],
) -> list[tuple[int, str, int]]:
    """Поиск всех вхождений сигнатур в поле details (таблицы БМ строятся 1 раз)."""
    prepared = [
        (sig, _bad_char_table(sig), _good_suffix_table(sig))
        for sig in signatures
        if sig
    ]
    hits: list[tuple[int, str, int]] = []
    for line_idx, (_t, _p, _e, details) in enumerate(records):
        for sig, last, gs in prepared:
            for pos in _bm_search_precomputed(details, sig, last, gs):
                hits.append((line_idx, sig, pos))
    return hits


def load_answer_positions(path: str | Path) -> set[int]:
    """Чтение файла-ответа генератора (JSON или CSV): множество номеров строк."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        lines: set[int] = set()
        for burst in data.get("bursts", []):
            lines.update(range(int(burst["start_index"]), int(burst["end_index"]) + 1))
        for sig in data.get("signatures", []):
            lines.update(int(i) for i in sig.get("indices", []))
        return lines

    lines = set()
    for raw in p.read_text(encoding="utf-8").splitlines():
        token = raw.strip().split(";")[0].split(",")[0]
        if token.isdigit():
            lines.add(int(token))
    return lines


def load_answer_breakdown(path: str | Path) -> tuple[set[int], set[int], dict]:
    """Отдельно загрузить строки всплесков, сигнатур и метаданные из JSON-ответа."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    burst_lines: set[int] = set()
    for burst in data.get("bursts", []):
        burst_lines.update(range(int(burst["start_index"]), int(burst["end_index"]) + 1))
    sig_lines: set[int] = set()
    for sig in data.get("signatures", []):
        sig_lines.update(int(i) for i in sig.get("indices", []))
    return burst_lines, sig_lines, data


def detector_metrics(
    found_lines: set[int],
    answer_lines: set[int],
) -> tuple[float, float]:
    """Точность (precision) и полнота (recall) обнаружения аномалий."""
    tp = len(found_lines & answer_lines)
    precision = tp / len(found_lines) if found_lines else 0.0
    recall = tp / len(answer_lines) if answer_lines else 0.0
    return precision, recall


# ---------------------------------------------------------------------------
# 4. Наивные эталоны и верификация без assert (работает под python -O)
# ---------------------------------------------------------------------------


class SelfCheckError(AssertionError):
    """Исключение провала самопроверки (не отключается под python -O)."""


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise SelfCheckError(message)


def check_ht_invariants(table: HashTable) -> None:
    """Проверить все инварианты собственной HashTable."""
    seen: set[object] = set()
    total = 0
    for idx, bucket in enumerate(table.buckets):
        total += len(bucket)
        for key, _val in bucket:
            expect(table._index(key) == idx, f"ключ {key!r} в неверном бакете {idx}")
            expect(key not in seen, f"дубликат ключа {key!r}")
            seen.add(key)
    expect(total == table.size, f"сумма цепочек {total} != size {table.size}")
    if table.size > 0:
        expect(
            table.size / table.capacity <= table.max_load_factor + 1e-12,
            "превышен max_load_factor",
        )


def _naive_substring_positions(text: str, pattern: str) -> list[int]:
    """Эталон для поиска сигнатур: все вхождения через str.find (с перекрытиями)."""
    if not pattern:
        return []
    positions: list[int] = []
    start = 0
    while True:
        i = text.find(pattern, start)
        if i == -1:
            return positions
        positions.append(i)
        start = i + 1


def _naive_burst_windows(
    records: list[Record],
    event_type: str,
    window: float,
    threshold: int,
) -> list[tuple[float, float, int]]:
    """Наивный эталон окон O(k^2) — для сверки на малых данных."""
    times = [t for t, _p, e, _d in records if e == event_type]
    result: list[tuple[float, float, int]] = []
    for t0 in times:
        cnt = sum(1 for t in times if t0 <= t < t0 + window)
        if cnt > threshold:
            result.append((t0, t0 + window, cnt))
    return result


def self_check() -> None:
    """Полная верификация всех компонентов детектора с эталонами."""
    # 1. HashTable: граничные случаи, rehash, инварианты и сверка с dict.
    ht = HashTable()
    expect(ht.get(("sshd", "AUTH_FAIL")) is None, "get отсутствующего != None")
    ht.put(("sshd", "AUTH_FAIL"), 1)
    ht.put(("sshd", "AUTH_FAIL"), 2)
    expect(ht.get(("sshd", "AUTH_FAIL")) == 2 and len(ht.items()) == 1, "обновление ключа")
    check_ht_invariants(ht)

    rng = random.Random(0)
    reference: dict[tuple[str, str], int] = {}
    ht2 = HashTable()
    for _ in range(500):
        key = (f"proc{rng.randint(0, 14)}", f"ev{rng.randint(0, 6)}")
        val = rng.randint(0, 100)
        reference[key] = val
        ht2.put(key, val)
    expect(sorted(ht2.items()) == sorted(reference.items()), "расхождение HashTable с dict")
    check_ht_invariants(ht2)

    # 2. Частоты событий: пустой журнал и сверка с collections.Counter.
    expect(event_frequencies([]).items() == [], "пустой журнал частот")
    demo: list[Record] = [
        (0.0, "init", "START", "boot sequence"),
        (1.5, "sshd", "AUTH_FAIL", "invalid password for root"),
        (2.0, "sshd", "AUTH_FAIL", "invalid password for admin"),
        (3.2, "cron", "EXEC", "job=backup"),
    ]
    ref_cnt = Counter((p, e) for _t, p, e, _d in demo)
    expect(
        sorted(event_frequencies(demo).items()) == sorted(ref_cnt.items()),
        "расхождение event_frequencies с Counter",
    )

    # 3. Скользящее окно: граничные и 50 случайных сверок с наивным эталоном.
    expect(burst_windows([], "AUTH_FAIL", WINDOW, 3) == [], "пустое окно")
    burst = [(float(i), "sshd", "AUTH_FAIL", "x") for i in range(6)]
    quiet = [(100.0 + 20.0 * i, "sshd", "AUTH_FAIL", "x") for i in range(4)]
    events = burst + quiet
    expect(
        burst_windows(events, "AUTH_FAIL", WINDOW, 4)
        == _naive_burst_windows(events, "AUTH_FAIL", WINDOW, 4),
        "расхождение burst_windows на демо-всплеске",
    )
    expect(burst_windows(quiet, "AUTH_FAIL", WINDOW, 1) == [], "ложный всплеск на quiet")
    for _ in range(50):
        t_cur = 0.0
        rnd_rec: list[Record] = []
        for _j in range(rng.randint(5, 60)):
            t_cur += rng.choice([0.0, 0.5, 1.0, 2.0, 5.0])
            rnd_rec.append((t_cur, "p", rng.choice(["login", "exec"]), "d"))
        expect(
            burst_windows(rnd_rec, "login", WINDOW, 4)
            == _naive_burst_windows(rnd_rec, "login", WINDOW, 4),
            "расхождение burst_windows со случайным эталоном",
        )

    # 4. Поиск сигнатур (Бойер–Мур): перекрытия, кириллица, сверка с str.find.
    text = "abababa segfault at 0xdead segfault абаба"
    for pat in ("aba", "segfault", "нет такой строки", "a", "аба"):
        expect(
            find_all(text, pat) == _naive_substring_positions(text, pat),
            f"find_all расходится с str.find на {pat!r}",
        )
    rec_one: list[Record] = [(0.0, "kernel", "MSG", text)]
    expect(
        find_signatures(rec_one, ["segfault"]) == [(0, "segfault", 8), (0, "segfault", 27)],
        "ошибка find_signatures",
    )

    # 5. Метрики детектора.
    prec, rec = detector_metrics({1, 2, 3}, {2, 3, 4})
    expect(abs(prec - 2 / 3) < 1e-9 and abs(rec - 2 / 3) < 1e-9, "ошибка detector_metrics")
    expect(detector_metrics(set(), {1}) == (0.0, 0.0), "пустое множество найденных")
    expect(detector_metrics({1}, set()) == (0.0, 0.0), "пустое множество ответов")
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 5. Бенчмарки этапов и графики
# ---------------------------------------------------------------------------

REPEATS = 7


def _warmup_cpu(seconds: float = 0.6) -> None:
    deadline = time.perf_counter() + seconds
    acc = 0
    while time.perf_counter() < deadline:
        acc = (acc + 1) & 0xFFFF


def bench(fn: Callable[..., object], *args: object) -> float:
    """Медиана времени выполнения fn(*args) по REPEATS запускам с прогревом."""
    t0 = time.perf_counter()
    fn(*args)  # прогрев
    t_warm = time.perf_counter() - t0
    loops = 1
    if t_warm < 0.005:
        loops = max(1, min(30, int(0.015 / max(t_warm, 1e-6))))
    times = []
    for _ in range(REPEATS):
        t_start = time.perf_counter()
        for _ in range(loops):
            fn(*args)
        times.append((time.perf_counter() - t_start) / loops)
    return statistics.median(times)


def run_benchmarks(records: list[Record]) -> list[dict[str, float]]:
    """Замеры всех трёх этапов детектора на префиксах журнала разного размера."""
    _warmup_cpu(0.6)
    sizes = [n for n in (1_000, 3_000, 10_000, 30_000, 100_000) if n <= len(records)]
    print(f"\n=== Бенчмарки этапов детектора (медиана по {REPEATS} повторам) ===")
    print(
        f"{'n':>8} | {'частоты (мс)':>13} | {'окно 10с (мс)':>14} | "
        f"{'сигнатуры (мс)':>15} | {'сумма (мс)':>11} | {'мкс/зап.':>9}"
    )
    print("-" * 84)

    rows: list[dict[str, float]] = []
    for n in sizes:
        prefix = records[:n]
        t_freq = bench(event_frequencies, prefix) * 1000
        t_win = (
            bench(detect_burst_lines, prefix, BURST_TYPES, WINDOW, BURST_THRESHOLD) * 1000
        )
        t_sig = bench(find_signatures, prefix, DEFAULT_SIGNATURES) * 1000
        t_tot = t_freq + t_win + t_sig
        rows.append(
            {
                "n": float(n),
                "freq_ms": t_freq,
                "win_ms": t_win,
                "sig_ms": t_sig,
                "total_ms": t_tot,
            }
        )
        print(
            f"{n:>8,} | {t_freq:>13.3f} | {t_win:>14.3f} | "
            f"{t_sig:>15.3f} | {t_tot:>11.3f} | {t_tot * 1000 / n:>9.3f}"
        )
    return rows


def plot_results(
    bench_rows: list[dict[str, float]],
    top_freqs: list[tuple[str, int]],
    metrics_summary: dict[str, tuple[float, float, int, int, int]],
    out_dir: Path,
    variant: int,
) -> None:
    """Построить два графика для отчёта ДЗ 3."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — графики пропущены")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    ns = [r["n"] for r in bench_rows]

    # График 1: время этапов (log-log) и удельная стоимость мкс/запись.
    fig1, (ax_t, ax_u) = plt.subplots(1, 2, figsize=(14.5, 5.2))
    ax_t.plot(
        ns,
        [r["freq_ms"] for r in bench_rows],
        marker="o",
        linewidth=2.0,
        color="#1f77b4",
        label="Этап 1: частоты (HashTable) — O(n)",
    )
    ax_t.plot(
        ns,
        [r["win_ms"] for r in bench_rows],
        marker="s",
        linewidth=2.0,
        color="#2ca02c",
        label="Этап 2: окно 10 с (2 указателя) — O(n)",
    )
    ax_t.plot(
        ns,
        [r["sig_ms"] for r in bench_rows],
        marker="^",
        linewidth=2.0,
        color="#d62728",
        label="Этап 3: 6 сигнатур (Бойер–Мур) — O(n)",
    )
    ax_t.set_xscale("log")
    ax_t.set_yscale("log")
    ax_t.set_xlabel("число записей журнала n (лог. шкала)")
    ax_t.set_ylabel("время выполнения, мс (лог. шкала)")
    ax_t.set_title("Время этапов детектора от размера журнала")
    ax_t.grid(True, which="both", linewidth=0.35, alpha=0.7)
    ax_t.legend(fontsize=8.3, loc="upper left")

    ax_u.plot(
        ns,
        [r["freq_ms"] * 1000 / r["n"] for r in bench_rows],
        marker="o",
        linewidth=2.0,
        color="#1f77b4",
        label="частоты (HashTable)",
    )
    ax_u.plot(
        ns,
        [r["win_ms"] * 1000 / r["n"] for r in bench_rows],
        marker="s",
        linewidth=2.0,
        color="#2ca02c",
        label="окно 10 с (2 указателя)",
    )
    ax_u.plot(
        ns,
        [r["sig_ms"] * 1000 / r["n"] for r in bench_rows],
        marker="^",
        linewidth=2.0,
        color="#d62728",
        label="6 сигнатур (Бойер–Мур)",
    )
    ax_u.set_xscale("log")
    ax_u.set_xlabel("число записей журнала n (лог. шкала)")
    ax_u.set_ylabel("удельное время t(n) / n, мкс/запись")
    ax_u.set_title("Подтверждение линейности O(n): t(n) / n ≈ const")
    ax_u.grid(True, which="both", linewidth=0.35, alpha=0.7)
    ax_u.legend(fontsize=8.5, loc="upper right")

    fig1.suptitle(
        f"ДЗ 3 (вариант {variant}, кейс ГК «Астра»): профилирование этапов детектора",
        fontsize=12.5,
    )
    fig1.tight_layout()
    p1 = out_dir / "dz03_stage_timings.png"
    fig1.savefig(p1, dpi=150)
    plt.close(fig1)

    # График 2: топ частот (HashTable) и метрики качества детектора.
    fig2, (ax_f, ax_m) = plt.subplots(1, 2, figsize=(14.5, 5.2))
    labels_f = [lbl for lbl, _ in top_freqs][::-1]
    vals_f = [v for _, v in top_freqs][::-1]
    ax_f.barh(labels_f, vals_f, color="#1f77b4", alpha=0.85)
    ax_f.set_xlabel("число событий в журнале")
    ax_f.set_title("Топ-10 пар (process, event_type) по HashTable")
    ax_f.grid(True, axis="x", linewidth=0.35, alpha=0.7)

    cats = list(metrics_summary.keys())
    x_pos = list(range(len(cats)))
    w = 0.25
    precs = [metrics_summary[c][0] * 100 for c in cats]
    recs = [metrics_summary[c][1] * 100 for c in cats]
    f1s = [
        (2 * p * r / (p + r) if (p + r) > 0 else 0.0)
        for p, r in zip(precs, recs)
    ]
    b1 = ax_m.bar([x - w for x in x_pos], precs, width=w, color="#1f77b4", label="Precision, %")
    b2 = ax_m.bar(x_pos, recs, width=w, color="#2ca02c", label="Recall, %")
    b3 = ax_m.bar([x + w for x in x_pos], f1s, width=w, color="#ff7f0e", label="F1-мера, %")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_m.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
    ax_m.set_ylim(0, 115)
    ax_m.set_xticks(x_pos)
    ax_m.set_xticklabels(cats)
    ax_m.set_ylabel("значение метрики, %")
    ax_m.set_title("Верификация детектора по файлу-ответу")
    ax_m.grid(True, axis="y", linewidth=0.35, alpha=0.7)
    ax_m.legend(fontsize=8.5, loc="lower right")

    fig2.suptitle(
        f"ДЗ 3 (вариант {variant}): частотный профиль журнала и качество детектирования",
        fontsize=12.5,
    )
    fig2.tight_layout()
    p2 = out_dir / "dz03_anomalies_and_metrics.png"
    fig2.savefig(p2, dpi=150)
    plt.close(fig2)

    print(f"\nГрафики сохранены:\n  {p1}\n  {p2}")


# ---------------------------------------------------------------------------
# 6. Точка входа
# ---------------------------------------------------------------------------


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_log = repo_root / "data" / "generated" / "logs_events.csv"
    default_ans = repo_root / "data" / "generated" / "logs_answers.json"

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument("--log", type=Path, default=default_log, help="путь к CSV-журналу")
    ap.add_argument("--answers", type=Path, default=default_ans, help="путь к файлу-ответу")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="каталог для графиков",
    )
    ap.add_argument("--check-only", action="store_true", help="только самопроверка")
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    print(f"ДЗ 3 (кейс ГК «Астра») — вариант {args.variant}, seed = {seed}")

    self_check()
    if args.check_only:
        return

    if not args.log.is_file():
        raise SystemExit(
            f"Файл журнала {args.log} не найден. Сгенерируйте его командой:\n"
            f"  python scripts/generate_data.py --variant {args.variant} --only logs"
        )

    records = parse_log(args.log)
    print(f"\nЗагружено записей журнала: {len(records):,}")

    # Этап 1: частоты (process, event_type) на собственной HashTable + сверка с Counter.
    freq_ht = event_frequencies(records)
    check_ht_invariants(freq_ht)
    ref_counter = Counter((p, e) for _t, p, e, _d in records)
    expect(
        sorted(freq_ht.items()) == sorted(ref_counter.items()),
        "расхождение итоговых частот HashTable с Counter",
    )
    top_pairs = sorted(freq_ht.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))[:10]
    print(f"Уникальных пар (process, event_type): {len(freq_ht)} (сверка с Counter: OK)")
    print("Топ-5 самых частых пар:")
    for (proc, etype), cnt in top_pairs[:5]:
        print(f"  {proc:<14} {etype:<12} -> {cnt:>6}")

    # Этап 2: всплесковые окна (10 с, порог > 15 событий одного типа).
    burst_found, clusters = detect_burst_lines(
        records, BURST_TYPES, WINDOW, BURST_THRESHOLD
    )
    print(f"\nОбнаружено всплесковых эпизодов: {len(clusters)} (строк: {len(burst_found)})")
    for cl in clusters:
        print(
            f"  type={cl['event_type']:<9} строки=[{cl['start_line']}..{cl['end_line']}] "
            f"t=[{cl['t_start']:.0f}..{cl['t_end']:.0f}]с "
            f"max_в_окне={cl['max_in_window']} строк={cl['lines_count']}"
        )

    # Этап 3: поиск сигнатур алгоритмом Бойера–Мура.
    sig_hits = find_signatures(records, DEFAULT_SIGNATURES)
    sig_found = {line_idx for line_idx, _sig, _pos in sig_hits}
    print(f"\nНайдено вхождений сигнатур: {len(sig_hits)} (уникальных строк: {len(sig_found)})")
    for line_idx, sig, pos in sig_hits:
        print(
            f"  строка={line_idx:>6}  сигнатура={sig!r:<22}  pos={pos}  "
            f"process={records[line_idx][1]}  event={records[line_idx][2]}"
        )

    all_found = burst_found | sig_found

    # Этап 4: профилирование по размерам журнала.
    bench_rows = run_benchmarks(records)

    # Этап 5: итоговая верификация по файлу-ответу (ТОЛЬКО для оценки!).
    metrics_summary: dict[str, tuple[float, float, int, int, int]] = {}
    if args.answers.is_file():
        ans_burst, ans_sig, _meta = load_answer_breakdown(args.answers)
        ans_all = load_answer_positions(args.answers)
        print("\n=== Верификация детектора по файлу-ответу ===")
        for label, found_set, ans_set in [
            ("Всплески", burst_found, ans_burst),
            ("Сигнатуры", sig_found, ans_sig),
            ("Итого", all_found, ans_all),
        ]:
            prec, rec = detector_metrics(found_set, ans_set)
            tp = len(found_set & ans_set)
            fp = len(found_set - ans_set)
            fn = len(ans_set - found_set)
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            metrics_summary[label] = (prec, rec, tp, fp, fn)
            print(
                f"  {label:<10} TP={tp:>3}  FP={fp:>2}  FN={fn:>2}  "
                f"Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}"
            )
            if fp > 0:
                fp_sorted = sorted(found_set - ans_set)
                print(f"             ложные срабатывания (строки): {fp_sorted}")

    top_labels = [(f"{p}:{e}", int(c)) for (p, e), c in top_pairs]
    plot_results(bench_rows, top_labels, metrics_summary, args.out, args.variant)


if __name__ == "__main__":
    main()
