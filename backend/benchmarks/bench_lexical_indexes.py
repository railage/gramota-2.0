"""Бенчмарк структур поиска кандидатов: Вагнер-Фишер (база) vs BK-дерево vs SymSpell.

Измеряет:
1. Время построения индекса и прирост реальной физической памяти процесса (RSS, МБ).
2. Время поиска кандидатов (мс / запрос) на полном словаре (1.5+ млн словоформ)
   и на частотном подсловаре (100к слов).
3. Качество топ-1 и топ-3 исправлений на контрольном наборе опечаток разных классов.
"""

from __future__ import annotations

import csv
import ctypes
from ctypes import wintypes
import json
import os
import sys
import time
from typing import List, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from core.bk_tree import BKTree
from core.dictionary import load_lexicon, normalize_yo
from core.spell_engine import LexicalSpellChecker
from core.symspell_index import SymSpellIndex
import levenshtein as baseline_wf

TEST_CASES: List[Tuple[str, str, str]] = [
    ("пришол", "пришёл", "фонетическая_гласная"),
    ("лекцыю", "лекцию", "орфография_цы_ци"),
    ("тетрать", "тетрадь", "оглушение_согласной"),
    ("сонце", "солнце", "непроизносимая_согласная"),
    ("серце", "сердце", "непроизносимая_согласная"),
    ("чуство", "чувство", "непроизносимая_согласная"),
    ("празник", "праздник", "непроизносимая_согласная"),
    ("лесница", "лестница", "непроизносимая_согласная"),
    ("здраствуйте", "здравствуйте", "непроизносимая_согласная"),
    ("снек", "снег", "оглушение_согласной"),
    ("скаска", "сказка", "оглушение_согласной"),
    ("малако", "молоко", "безударная_гласная"),
    ("пирвет", "привет", "транспозиция"),
    ("прагроммирование", "программирование", "замена_гласных"),
    ("алгаритм", "алгоритм", "безударная_гласная"),
    ("математека", "математика", "безударная_гласная"),
    ("инофрмация", "информация", "транспозиция"),
    ("праверка", "проверка", "безударная_гласная"),
    ("ошыбка", "ошибка", "орфография_жи_ши"),
    ("клас", "класс", "пропуск_удвоения"),
    ("пррграмма", "программа", "раскладка_или_замена"),
    ("копьютер", "компьютер", "пропуск_согласной"),
    ("универсетет", "университет", "безударная_гласная"),
    ("студетн", "студент", "транспозиция"),
    ("диплмо", "диплом", "транспозиция"),
    ("сдеалть", "сделать", "транспозиция"),
    ("зделать", "сделать", "приставка_з_с"),
    ("беспалтно", "бесплатно", "транспозиция"),
    ("севодня", "сегодня", "фонетическая_замена"),
    ("кагда", "когда", "безударная_гласная"),
]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_mb() -> float:
    if os.name == "nt":
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo
        fn.restype = wintypes.BOOL
        if fn(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 * 1024), 2)
    return 0.0


def measure_build(name: str, builder_fn):
    rss_before = get_rss_mb()
    t0 = time.perf_counter()
    obj = builder_fn()
    elapsed_s = round(time.perf_counter() - t0, 3)
    rss_after = get_rss_mb()
    delta_mb = round(max(0.0, rss_after - rss_before), 2)
    print(f"[{name}] build={elapsed_s}s, delta_RSS={delta_mb} MB (total RSS={rss_after} MB)", flush=True)
    return obj, elapsed_s, delta_mb


def main():
    os.makedirs(os.path.join(BACKEND_DIR, "benchmarks"), exist_ok=True)
    print("Загрузка лексикона...", flush=True)
    t0 = time.perf_counter()
    lex = load_lexicon()
    print(
        f"Лексикон загружен: {lex.vocab_size} норм. форм ({len(lex.words)} слов) "
        f"за {time.perf_counter() - t0:.2f} с, RSS={get_rss_mb()} MB",
        flush=True,
    )

    vocab_all = list(lex.norm_to_forms.keys())
    freq_sorted = sorted(vocab_all, key=lambda w: lex.frequencies.get(w, 0), reverse=True)
    vocab_100k = freq_sorted[:100_000]

    results = []

    # 1. Baseline: Wagner-Fischer (курсовая)
    t0 = time.perf_counter()
    wf_top1 = 0
    wf_top3 = 0
    for bad, gold, _ in TEST_CASES:
        cands = baseline_wf.find_correction_candidates(bad, baseline_wf.BASE_DICTIONARY, max_distance=2, top_k=3)
        cands_norm = [normalize_yo(c) for c in cands]
        gold_norm = normalize_yo(gold)
        if cands_norm and cands_norm[0] == gold_norm:
            wf_top1 += 1
        if gold_norm in cands_norm:
            wf_top3 += 1
    wf_ms = (time.perf_counter() - t0) * 1000
    print(f"[Baseline WF] query_total={wf_ms:.2f} ms, top1={wf_top1}/{len(TEST_CASES)}", flush=True)
    results.append({
        "method": "Wagner-Fischer (Baseline)",
        "vocab_size": len(baseline_wf.BASE_DICTIONARY),
        "build_time_s": 0.0,
        "delta_ram_mb": 0.0,
        "query_total_ms": round(wf_ms, 2),
        "avg_ms_per_word": round(wf_ms / len(TEST_CASES), 3),
        "top1_acc": round(wf_top1 / len(TEST_CASES), 4),
        "top3_acc": round(wf_top3 / len(TEST_CASES), 4),
    })

    # 2. BK-Tree на 100k слов
    bk_100k, bk_build_s, bk_ram = measure_build("BKTree-100k", lambda: BKTree().build(vocab_100k))
    bk_checker = LexicalSpellChecker(lexicon=lex, index_type="bktree", index=bk_100k)

    t0 = time.perf_counter()
    bk_top1 = 0
    bk_top3 = 0
    for bad, gold, _ in TEST_CASES:
        ranked = bk_checker.rank_candidates(bad, max_distance=2, top_k=3)
        cands_norm = [normalize_yo(c.word) for c in ranked]
        gold_norm = normalize_yo(gold)
        if cands_norm and cands_norm[0] == gold_norm:
            bk_top1 += 1
        if gold_norm in cands_norm:
            bk_top3 += 1
    bk_ms = (time.perf_counter() - t0) * 1000
    print(f"[BKTree-100k] query_total={bk_ms:.2f} ms, top1={bk_top1}/{len(TEST_CASES)}", flush=True)
    results.append({
        "method": "BK-Tree + Noisy Channel (100k)",
        "vocab_size": len(vocab_100k),
        "build_time_s": bk_build_s,
        "delta_ram_mb": bk_ram,
        "query_total_ms": round(bk_ms, 2),
        "avg_ms_per_word": round(bk_ms / len(TEST_CASES), 3),
        "top1_acc": round(bk_top1 / len(TEST_CASES), 4),
        "top3_acc": round(bk_top3 / len(TEST_CASES), 4),
    })

    # 3. SymSpell (100k для честного сравнения 1-в-1 с BK-деревом)
    sym_100k, sym100_build_s, sym100_ram = measure_build(
        "SymSpell-100k",
        lambda: SymSpellIndex(max_distance=2, prefix_length=7).build(vocab_100k),
    )
    sym100_checker = LexicalSpellChecker(lexicon=lex, index_type="symspell", index=sym_100k)
    t0 = time.perf_counter()
    s100_top1 = 0
    s100_top3 = 0
    for bad, gold, _ in TEST_CASES:
        ranked = sym100_checker.rank_candidates(bad, max_distance=2, top_k=3)
        cands_norm = [normalize_yo(c.word) for c in ranked]
        gold_norm = normalize_yo(gold)
        if cands_norm and cands_norm[0] == gold_norm:
            s100_top1 += 1
        if gold_norm in cands_norm:
            s100_top3 += 1
    s100_ms = (time.perf_counter() - t0) * 1000
    print(f"[SymSpell-100k] query_total={s100_ms:.2f} ms, top1={s100_top1}/{len(TEST_CASES)}", flush=True)
    results.append({
        "method": "SymSpell + Noisy Channel (100k)",
        "vocab_size": len(vocab_100k),
        "build_time_s": sym100_build_s,
        "delta_ram_mb": sym100_ram,
        "query_total_ms": round(s100_ms, 2),
        "avg_ms_per_word": round(s100_ms / len(TEST_CASES), 3),
        "top1_acc": round(s100_top1 / len(TEST_CASES), 4),
        "top3_acc": round(s100_top3 / len(TEST_CASES), 4),
    })

    # 4. SymSpell на полном словаре (~1.44M норм. форм)
    sym_full, sym_build_s, sym_ram = measure_build(
        "SymSpell-Full",
        lambda: SymSpellIndex(max_distance=2, prefix_length=7).build(vocab_all),
    )
    sym_checker = LexicalSpellChecker(lexicon=lex, index_type="symspell", index=sym_full)

    t0 = time.perf_counter()
    sym_top1 = 0
    sym_top3 = 0
    misses = []
    for bad, gold, err_cls in TEST_CASES:
        ranked = sym_checker.rank_candidates(bad, max_distance=2, top_k=3)
        cands_norm = [normalize_yo(c.word) for c in ranked]
        gold_norm = normalize_yo(gold)
        if cands_norm and cands_norm[0] == gold_norm:
            sym_top1 += 1
        else:
            misses.append((bad, gold, err_cls, [c.word for c in ranked]))
        if gold_norm in cands_norm:
            sym_top3 += 1
    sym_ms = (time.perf_counter() - t0) * 1000
    print(f"[SymSpell-Full] query_total={sym_ms:.2f} ms, top1={sym_top1}/{len(TEST_CASES)}", flush=True)
    results.append({
        "method": "SymSpell + Noisy Channel (Full)",
        "vocab_size": len(vocab_all),
        "build_time_s": sym_build_s,
        "delta_ram_mb": sym_ram,
        "query_total_ms": round(sym_ms, 2),
        "avg_ms_per_word": round(sym_ms / len(TEST_CASES), 3),
        "top1_acc": round(sym_top1 / len(TEST_CASES), 4),
        "top3_acc": round(sym_top3 / len(TEST_CASES), 4),
    })

    print("\n=== ИТОГОВАЯ ТАБЛИЦА БЕНЧМАРКА ===", flush=True)
    for row in results:
        print(row, flush=True)
    if misses:
        print("\nПромахи SymSpell-Full Top-1:", flush=True)
        for m in misses:
            print(" ", m, flush=True)

    out_csv = os.path.join(BACKEND_DIR, "benchmarks", "lexical_index_benchmark.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    out_json = os.path.join(BACKEND_DIR, "benchmarks", "lexical_index_benchmark.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nСохранено в {out_csv}", flush=True)


if __name__ == "__main__":
    main()
