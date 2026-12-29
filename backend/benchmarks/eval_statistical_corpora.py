"""Большой бенчмарк статистико-морфологических режимов на открытых русских корпусах.

Корпуса:
1. MultidomainGold — Strategic Documents (250 текстов, включая чистые без ошибок)
2. MultidomainGold — News (245 текстов)
3. RUSpellRU (500 реальных текстов из SpellRuEval)
4. SynTagRus-Dev + реалистичный синтетический шум (200 предложений, опечатки + грамматика)

Сравнивает:
- Baseline курсовой (Wagner-Fischer из levenshtein.py)
- Fast (SymSpell + взвешенный Дамерау — Левенштейн)
- Stats (SymSpell + N-граммная модель Кнезера — Нея + pymorphy3)
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
from typing import Callable, Dict, List, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from benchmarks.metrics import apply_errors_to_text, evaluate_predictions
from benchmarks.synthetic_noise import corrupt_sentence
from core.dictionary import load_lexicon
from core.ngram_lm import KneserNeyLM
from core.spell_engine import LexicalSpellChecker
from core.statistical_pipeline import StatisticalPipeline
from core.symspell_index import SymSpellIndex
import levenshtein as baseline_wf

BENCH_DATA_DIR = os.path.join(BACKEND_DIR, "data", "benchmarks")
CORPORA_DIR = os.path.join(BACKEND_DIR, "data", "corpora")
CACHE_PATH = os.path.join(BACKEND_DIR, "cache", "symspell_ru.pkl")
LM_CACHE_PATH = os.path.join(BACKEND_DIR, "cache", "kn_trigram_lm.pkl")


def load_hf_json_pairs(filename: str, limit: int | None = None) -> List[Tuple[str, str]]:
    path = os.path.join(BENCH_DATA_DIR, filename)
    pairs: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            src = obj["source"].lstrip("\ufeff").strip()
            gold = obj["correction"].lstrip("\ufeff").strip()
            if src and gold:
                pairs.append((src, gold))
                if limit and len(pairs) >= limit:
                    break
    return pairs


def load_syntagrus_synthetic(limit: int = 200, seed: int = 42) -> List[Tuple[str, str]]:
    dev_path = os.path.join(CORPORA_DIR, "ru_syntagrus-ud-dev.conllu")
    clean_sents: List[str] = []
    with open(dev_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("# text = "):
                s = line[len("# text = "):].strip()
                if 35 <= len(s) <= 180 and any("а" <= ch <= "я" for ch in s.lower()):
                    clean_sents.append(s)

    rng = random.Random(seed)
    chosen = rng.sample(clean_sents, min(limit, len(clean_sents)))
    pairs: List[Tuple[str, str]] = []
    for gold in chosen:
        src, _ = corrupt_sentence(gold, rng, typo_prob=0.14, grammar_prob=0.45)
        pairs.append((src, gold))
    return pairs


def run_mode_on_dataset(
    dataset_name: str,
    pairs: List[Tuple[str, str]],
    mode_name: str,
    runner_fn: Callable[[str], List[Dict]],
) -> Dict:
    eval_triples: List[Tuple[str, str, str]] = []
    t0 = time.perf_counter()
    for src, gold in pairs:
        errs = runner_fn(src)
        pred = apply_errors_to_text(src, errs)
        eval_triples.append((src, pred, gold))
    elapsed_ms = (time.perf_counter() - t0) * 1000

    m = evaluate_predictions(eval_triples, normalize_yo_flag=True)
    m["dataset"] = dataset_name
    m["mode"] = mode_name
    m["total_ms"] = round(elapsed_ms, 1)
    m["ms_per_1k_words"] = round(elapsed_ms * 1000.0 / max(1, m["total_words"]), 2)
    return m


def main():
    print("Загрузка моделей (SymSpell + Kneser-Ney)...", flush=True)
    lex = load_lexicon()
    sym = SymSpellIndex.load_cache(CACHE_PATH)
    lm = KneserNeyLM.load(LM_CACHE_PATH)
    checker = LexicalSpellChecker(lexicon=lex, index_type="symspell", index=sym)
    stats_pipe = StatisticalPipeline(lexical_checker=checker, lm=lm)

    datasets = {
        "MultidomainGold_Strategic": load_hf_json_pairs("mg_strategic_test.json"),
        "MultidomainGold_News": load_hf_json_pairs("mg_news_test.json"),
        "RUSpellRU_500": load_hf_json_pairs("ruspellru_test.json", limit=500),
        "SynTagRus_Synthetic_200": load_syntagrus_synthetic(limit=200),
    }

    rows: List[Dict] = []
    for ds_name, pairs in datasets.items():
        print(f"\n=== Датасет: {ds_name} ({len(pairs)} примеров) ===", flush=True)

        # Baseline Wagner-Fischer запускаем на подвыборке 30 для оценки скорости/качества
        wf_pairs = pairs[:30]
        res_wf = run_mode_on_dataset(
            f"{ds_name} (n={len(wf_pairs)})",
            wf_pairs,
            "Baseline (Wagner-Fischer)",
            lambda txt: baseline_wf.check_text_spelling(txt),
        )
        print(" ", res_wf["mode"], f"F0.5={res_wf['f0_5']}, P={res_wf['precision']}, R={res_wf['recall']}, ms/1k={res_wf['ms_per_1k_words']}", flush=True)
        rows.append(res_wf)

        res_fast = run_mode_on_dataset(
            ds_name,
            pairs,
            "Fast (SymSpell + Weighted DL)",
            lambda txt: checker.check_text(txt, top_k=5),
        )
        print(" ", res_fast["mode"], f"F0.5={res_fast['f0_5']}, P={res_fast['precision']}, R={res_fast['recall']}, ms/1k={res_fast['ms_per_1k_words']}", flush=True)
        rows.append(res_fast)

        res_stats = run_mode_on_dataset(
            ds_name,
            pairs,
            "Stats (SymSpell + Kneser-Ney + pymorphy3)",
            lambda txt: stats_pipe.analyze_text(txt, enable_morphology=True, top_k=5)["errors"],
        )
        print(" ", res_stats["mode"], f"F0.5={res_stats['f0_5']}, P={res_stats['precision']}, R={res_stats['recall']}, ms/1k={res_stats['ms_per_1k_words']}", flush=True)
        rows.append(res_stats)

    out_csv = os.path.join(BACKEND_DIR, "benchmarks", "statistical_corpora_results.csv")
    fieldnames = [
        "dataset", "mode", "samples", "total_words", "tp", "fp", "fn",
        "precision", "recall", "f1", "f0_5", "exact_match", "wer_before",
        "wer_after", "total_ms", "ms_per_1k_words",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    out_json = os.path.join(BACKEND_DIR, "benchmarks", "statistical_corpora_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"\nСохранено в {out_csv}", flush=True)


if __name__ == "__main__":
    main()
