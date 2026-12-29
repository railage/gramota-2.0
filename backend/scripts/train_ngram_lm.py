"""Загрузка открытого русского корпуса UD_Russian-SynTagRus и обучение N-граммной модели Кнезера — Нея.

Сохраняет:
- скачанные файлы корпуса в backend/data/corpora/
- обученную модель в backend/cache/kn_trigram_lm.pkl
- отчёт об обучении и перплексии на отложенной выборке dev в backend/benchmarks/ngram_lm_eval.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import urllib.request
from typing import List

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from core.ngram_lm import KneserNeyLM, tokenize_for_lm

CORPUS_DIR = os.path.join(BACKEND_DIR, "data", "corpora")
CACHE_PATH = os.path.join(BACKEND_DIR, "cache", "kn_trigram_lm.pkl")
EVAL_PATH = os.path.join(BACKEND_DIR, "benchmarks", "ngram_lm_eval.json")

SYNTAGRUS_FILES = {
    "ru_syntagrus-ud-train-a.conllu": "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-SynTagRus/master/ru_syntagrus-ud-train-a.conllu",
    "ru_syntagrus-ud-train-b.conllu": "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-SynTagRus/master/ru_syntagrus-ud-train-b.conllu",
    "ru_syntagrus-ud-train-c.conllu": "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-SynTagRus/master/ru_syntagrus-ud-train-c.conllu",
    "ru_syntagrus-ud-dev.conllu": "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-SynTagRus/master/ru_syntagrus-ud-dev.conllu",
}


def download_if_missing(filename: str, url: str) -> str:
    os.makedirs(CORPUS_DIR, exist_ok=True)
    dst = os.path.join(CORPUS_DIR, filename)
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        print(f"[OK] Уже скачан: {filename} ({os.path.getsize(dst) // 1024} КБ)", flush=True)
        return dst
    print(f"[DL] Скачиваю {filename}...", flush=True)
    urllib.request.urlretrieve(url, dst)
    print(f"[OK] Скачано: {filename} ({os.path.getsize(dst) // 1024} КБ)", flush=True)
    return dst


def extract_conllu_sentences(path: str) -> List[List[str]]:
    sentences: List[List[str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("# text = "):
                raw = line[len("# text = "):].strip()
                toks = tokenize_for_lm(raw)
                if len(toks) >= 2:
                    sentences.append(toks)
    return sentences


def evaluate_perplexity(lm: KneserNeyLM, dev_sentences: List[List[str]]) -> dict:
    total_log_p = 0.0
    total_words = 0
    oov_words = 0
    for sent in dev_sentences:
        lp, _ = lm.sentence_stats(sent)
        total_log_p += lp
        total_words += len(sent) + 1  # с учётом <EOS>
        for t in sent:
            if lm._id(t) == 0:
                oov_words += 1

    corpus_pp = math.exp(min(30.0, -total_log_p / max(1, total_words)))
    return {
        "dev_sentences": len(dev_sentences),
        "dev_tokens": total_words,
        "oov_rate": round(oov_words / max(1, total_words), 4),
        "kneser_ney_perplexity": round(corpus_pp, 2),
    }


def main():
    t0 = time.perf_counter()
    train_paths = []
    for fname in ("ru_syntagrus-ud-train-a.conllu", "ru_syntagrus-ud-train-b.conllu", "ru_syntagrus-ud-train-c.conllu"):
        train_paths.append(download_if_missing(fname, SYNTAGRUS_FILES[fname]))
    dev_path = download_if_missing("ru_syntagrus-ud-dev.conllu", SYNTAGRUS_FILES["ru_syntagrus-ud-dev.conllu"])

    train_sents: List[List[str]] = []
    for p in train_paths:
        sents = extract_conllu_sentences(p)
        print(f"  {os.path.basename(p)}: {len(sents)} предложений", flush=True)
        train_sents.extend(sents)

    dev_sents = extract_conllu_sentences(dev_path)
    print(f"Итого train: {len(train_sents)} предложений; dev: {len(dev_sents)} предложений", flush=True)

    t_train = time.perf_counter()
    lm = KneserNeyLM(min_unigram_freq=1, min_trigram_freq=1).train(train_sents)
    train_sec = round(time.perf_counter() - t_train, 2)
    print(
        f"Обучено за {train_sec} с | vocab={lm.vocab_size} | tokens={lm.total_tokens} | "
        f"bigrams={len(lm.bi_counts)} | trigrams={len(lm.tri_counts)} | "
        f"D2={lm.d2:.3f}, D3={lm.d3:.3f}",
        flush=True,
    )

    dev_metrics = evaluate_perplexity(lm, dev_sents)
    print("Метрики на dev:", dev_metrics, flush=True)

    lm.save(CACHE_PATH)
    cache_mb = round(os.path.getsize(CACHE_PATH) / (1024 * 1024), 2)
    print(f"Модель сохранена: {CACHE_PATH} ({cache_mb} МБ), общее время {time.perf_counter() - t0:.2f} с", flush=True)

    os.makedirs(os.path.dirname(EVAL_PATH), exist_ok=True)
    report = {
        "corpus": "UD_Russian-SynTagRus (train-a + train-b + train-c)",
        "train_sentences": lm.sentences_count,
        "train_tokens": lm.total_tokens,
        "vocab_size": lm.vocab_size,
        "unique_bigrams": len(lm.bi_counts),
        "unique_trigrams": len(lm.tri_counts),
        "discount_d2": round(lm.d2, 4),
        "discount_d3": round(lm.d3, 4),
        "train_time_s": train_sec,
        "model_size_mb": cache_mb,
        **dev_metrics,
    }
    with open(EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
