"""Сравнительное исследование разнородных локальных моделей на Gramota-Eval-80.

Модели (все работают автономно на ноутбуке с 8 ГБ ОЗУ):
1. Статистико-морфологический контур (SymSpell + ЙЦУКЕН + Kneser-Ney + pymorphy3)
2. SAGE FredT5-distilled-95M (специализированная русская Seq2Seq-модель на CPU)
3. qwen2.5:1.5b (компактная LLM через Ollama, 1.5B)
4. gemma2:2b (альтернативное семейство LLM от Google через Ollama, 2B)
5. qwen2.5:3b (старшая локальная LLM через Ollama, 3B)

Для каждой нейросети фиксируются:
- Сырое качество без Diff-барьера (Raw)
- Качество после анти-галлюцинационного Diff-барьера (+ Diff)
- Качество в гибридном маршрутизаторе R(S) >= tau (порог tau и оптимальная связка)
- Средняя задержка на 1000 слов и число отклонённых барьером правок.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import sys
import time
from typing import Dict, List, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from benchmarks.metrics import apply_errors_to_text, evaluate_predictions
from core.dictionary import expand_whitelist_morphology, load_lexicon
from core.diff_guardrails import extract_validated_diff_edits, strip_llm_chatter
from core.hybrid_router import RouterConfig, _merge_errors, compute_routing_score
from core.ngram_lm import KneserNeyLM
from core.ollama_client import OllamaCorrector
from core.sage_client import SAGE_MODEL_ALIAS, SageCorrector
from core.spell_engine import LexicalSpellChecker
from core.statistical_pipeline import StatisticalPipeline
from core.symspell_index import SymSpellIndex

BENCH_DATA_DIR = os.path.join(BACKEND_DIR, "data", "benchmarks")
CACHE_PATH = os.path.join(BACKEND_DIR, "cache", "symspell_ru.pkl")
LM_CACHE_PATH = os.path.join(BACKEND_DIR, "cache", "kn_trigram_lm.pkl")


def _load_json(path: str, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def _save_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    eval80_path = os.path.join(BENCH_DATA_DIR, "gramota_eval_80.json")
    items = _load_json(eval80_path, [])
    if not items:
        raise FileNotFoundError(f"Не найден {eval80_path}")

    multimodel_cache_path = os.path.join(BENCH_DATA_DIR, "multimodel_responses_eval80.json")
    all_responses: Dict[str, Dict[str, Dict]] = _load_json(multimodel_cache_path, {})

    # Переносим кэш qwen2.5:1.5b из прошлого прогона, если ещё не перенесён
    legacy_qwen15 = _load_json(os.path.join(BENCH_DATA_DIR, "raw_llm_responses_eval80.json"), {})
    if legacy_qwen15 and "qwen2.5:1.5b" not in all_responses:
        all_responses["qwen2.5:1.5b"] = {
            k: {"response": v["response"], "ms": v.get("llm_ms", 0.0)}
            for k, v in legacy_qwen15.items()
        }
        _save_json(multimodel_cache_path, all_responses)

    print("Загрузка словаря, SymSpell и Kneser-Ney LM...", flush=True)
    lex = load_lexicon()
    sym = SymSpellIndex.load_cache(CACHE_PATH)
    lm = KneserNeyLM.load(LM_CACHE_PATH)
    checker = LexicalSpellChecker(lexicon=lex, index_type="symspell", index=sym)
    stats_pipe = StatisticalPipeline(lexical_checker=checker, lm=lm)
    cfg = RouterConfig()
    wl_exp = expand_whitelist_morphology(set())

    # 1. Предрасчёт улучшенного статистического контура
    stats_cache = []
    t_stats_total = 0.0
    for it in items:
        src = it["source"]
        t0 = time.perf_counter()
        st = stats_pipe.analyze_text(src, enable_morphology=True, top_k=5)
        st_ms = (time.perf_counter() - t0) * 1000
        t_stats_total += st_ms
        diags = st["sentence_diagnostics"]
        for d in diags:
            s_errs = [e for e in st["errors"] if e["start"] >= d["start"] and e["end"] <= d["end"]]
            r_score, _ = compute_routing_score(d, s_errs, cfg)
            d["routing_score"] = r_score
        stats_cache.append({
            "bucket": it["bucket"],
            "source": src,
            "gold": it["gold"],
            "errors": st["errors"],
            "diags": diags,
            "ms": st_ms,
        })

    unique_sents = []
    seen_s = set()
    for sc in stats_cache:
        for d in sc["diags"]:
            if d["text"] not in seen_s:
                seen_s.add(d["text"])
                unique_sents.append(d["text"])
    print(f"Уникальных предложений в Gramota-Eval-80: {len(unique_sents)}", flush=True)

    # 2. Сбор предсказаний по всем нейросетевым моделям (с поочерёдной выгрузкой памяти)
    sage = SageCorrector()
    ollama = OllamaCorrector(timeout_sec=45.0)
    installed_ollama = ollama.list_models()
    print(f"Доступные генеративные модели Ollama: {installed_ollama}", flush=True)

    models_queue: List[Tuple[str, object]] = []
    if sage.is_available():
        models_queue.append((SAGE_MODEL_ALIAS, sage))
    for m_name in ("qwen2.5:1.5b", "gemma2:2b", "qwen2.5:3b"):
        if m_name in installed_ollama or m_name in all_responses:
            models_queue.append((m_name, ollama))

    for model_name, client in models_queue:
        model_map = all_responses.setdefault(model_name, {})
        missing = [s for s in unique_sents if s not in model_map]
        if not missing:
            print(f"[SKIP] {model_name}: все {len(unique_sents)} предложений уже закэшированы.", flush=True)
            continue

        print(f"\n[RUN ] Запуск модели {model_name} ({len(missing)} новых предложений)...", flush=True)
        # Прогрев модели
        client.correct_sentence("Привет, мир!", model=model_name, use_cache=False)

        for idx, sent in enumerate(missing, 1):
            t0 = time.perf_counter()
            res = client.correct_sentence(sent, model=model_name, use_cache=False)
            dt_ms = round((time.perf_counter() - t0) * 1000, 1)
            resp_txt = res["response"] if res["ok"] else ""
            model_map[sent] = {"response": resp_txt, "ms": dt_ms}
            if idx % 10 == 0 or idx == len(missing):
                _save_json(multimodel_cache_path, all_responses)
                print(f"  {model_name}: {idx}/{len(missing)} ({dt_ms:.0f} мс)", flush=True)

        # Освобождаем ОЗУ перед следующей моделью (критично при 8 ГБ RAM)
        if model_name == SAGE_MODEL_ALIAS:
            sage._nn_model = None
            sage._tokenizer = None
            gc.collect()
        elif hasattr(client, "unload_model"):
            client.unload_model(model_name)
            time.sleep(1.5)

    # 3. Оценка всех конфигураций
    summary_rows: List[Dict] = []

    def record(name: str, family: str, triples: List[Tuple[str, str, str]], total_ms: float, routed_pct: float, rejected_cnt: int):
        m = evaluate_predictions(triples, normalize_yo_flag=True)
        row = {
            "system": name,
            "family": family,
            "samples": m["samples"],
            "total_words": m["total_words"],
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "f0_5": m["f0_5"],
            "exact_match": m["exact_match"],
            "wer_before": m["wer_before"],
            "wer_after": m["wer_after"],
            "ms_per_1k_words": round(total_ms * 1000.0 / max(1, m["total_words"]), 1),
            "routed_pct": round(routed_pct, 1),
            "rejected_by_guardrails": rejected_cnt,
        }
        summary_rows.append(row)
        print(
            f"[{name:34s}] F0.5={row['f0_5']:.4f} | P={row['precision']:.4f} | "
            f"R={row['recall']:.4f} | TP={row['tp']:2d} FP={row['fp']:2d} | {row['ms_per_1k_words']:8.1f} ms/1k",
            flush=True,
        )

    stats_triples = [
        (sc["source"], apply_errors_to_text(sc["source"], sc["errors"]), sc["gold"])
        for sc in stats_cache
    ]
    record("Stats v2 (SymSpell+KN+Morph+Split)", "statistical", stats_triples, t_stats_total, 0.0, 0)

    total_sents_all = sum(len(sc["diags"]) for sc in stats_cache)

    for model_name, _ in models_queue:
        model_map = all_responses.get(model_name, {})
        if not model_map:
            continue

        # 3a) Raw без Diff-барьера
        raw_triples = []
        raw_total_ms = 0.0
        guard_triples = []
        rej_pure = 0

        # Собираем edits на все предложения для Diff и гибрида
        sent_strict_map: Dict[str, Tuple[bool, List[Dict], float]] = {}
        for sc in stats_cache:
            raw_parts = []
            cursor = 0
            src = sc["source"]
            g_edits = []

            for d in sc["diags"]:
                stxt = d["text"]
                rec = model_map.get(stxt, {"response": stxt, "ms": 0.0})
                dt_ms = float(rec.get("ms", 0.0))
                raw_total_ms += dt_ms
                raw_resp = rec.get("response", "")
                cleaned = strip_llm_chatter(raw_resp, stxt) if raw_resp else stxt

                raw_parts.append(src[cursor:d["start"]])
                raw_parts.append(cleaned or stxt)
                cursor = d["end"]

                diff_res = extract_validated_diff_edits(
                    original_sentence=stxt,
                    llm_raw_response=raw_resp,
                    sentence_offset=d["start"],
                    expanded_whitelist=wl_exp,
                    max_drift_ratio=cfg.max_drift_ratio,
                    strict_guardrails=True,
                )
                if not diff_res["accepted"]:
                    rej_pure += 1
                edits = diff_res["edits"] if diff_res["accepted"] else []
                g_edits.extend(edits)
                sent_strict_map[f"{id(sc)}_{d['sentence_idx']}"] = (diff_res["accepted"], edits, dt_ms)

            raw_parts.append(src[cursor:])
            raw_triples.append((src, "".join(raw_parts), sc["gold"]))
            guard_triples.append((src, apply_errors_to_text(src, g_edits), sc["gold"]))

        record(f"Raw {model_name}", "neural_raw", raw_triples, raw_total_ms, 100.0, 0)
        record(f"Diff {model_name}", "neural_diff", guard_triples, raw_total_ms, 100.0, rej_pure)

        # 3b) Гибрид Stats v2 + модель при нескольких порогах tau
        for tau in (0.0, 0.75, 1.4, 2.0):
            hyb_triples = []
            hyb_ms = t_stats_total
            routed_cnt = 0
            rej_hyb = 0
            for sc in stats_cache:
                llm_edits = []
                for d in sc["diags"]:
                    if d["routing_score"] >= tau:
                        routed_cnt += 1
                        acc, edits, dt_ms = sent_strict_map[f"{id(sc)}_{d['sentence_idx']}"]
                        hyb_ms += dt_ms
                        if not acc:
                            rej_hyb += 1
                        llm_edits.extend(edits)
                merged = _merge_errors(sc["errors"], llm_edits)
                hyb_triples.append((sc["source"], apply_errors_to_text(sc["source"], merged), sc["gold"]))
            record(
                f"Hybrid+{model_name} (tau={tau})",
                "hybrid",
                hyb_triples,
                hyb_ms,
                100.0 * routed_cnt / max(1, total_sents_all),
                rej_hyb,
            )

    out_json = os.path.join(BACKEND_DIR, "benchmarks", "multimodel_study_results.json")
    out_csv = os.path.join(BACKEND_DIR, "benchmarks", "multimodel_study_results.csv")
    _save_json(out_json, summary_rows)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nГотово! Результаты сохранены в {out_json}", flush=True)


if __name__ == "__main__":
    main()
