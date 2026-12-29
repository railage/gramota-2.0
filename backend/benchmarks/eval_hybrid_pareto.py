"""Эксперимент B: Ablation Study, оценка Diff-барьера и построение Парето-фронта маршрутизатора.

Формирует стратифицированный бенчмарк Gramota-Eval-80 (80 предложений из 4 источников):
1. 20 чистых официальных предложений (MultidomainGold Strategic, контроль ложных срабатываний)
2. 20 предложений с реальными опечатками (RUSpellRU / MultidomainGold News)
3. 20 сложных примеров грамматики и орфографии из LORuGEC (Spelling + Grammar + Punctuation)
4. 20 предложений с комбинированными ошибками (SynTagRus-Dev + синтетический шум)

Сравнивает:
- Baseline (Wagner-Fischer)
- Fast (SymSpell + взвеш. Дамерау — Левенштейн)
- Stats (SymSpell + Kneser-Ney LM + pymorphy3)
- Pure LLM без Diff-барьера (сырой ответ qwen2.5:1.5b)
- Pure LLM + Diff-барьер
- Hybrid при различных порогах маршрутизации tau ∈ {0.0, 0.4, 0.6, 0.75, 1.0, 1.4, 2.0, 99.0}
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from benchmarks.metrics import apply_errors_to_text, detokenize_ru, evaluate_predictions
from benchmarks.synthetic_noise import corrupt_sentence
from core.dictionary import expand_whitelist_morphology, load_lexicon
from core.diff_guardrails import extract_validated_diff_edits, strip_llm_chatter
from core.hybrid_router import RouterConfig, _merge_errors, compute_routing_score
from core.ngram_lm import KneserNeyLM
from core.ollama_client import OllamaCorrector
from core.spell_engine import LexicalSpellChecker
from core.statistical_pipeline import StatisticalPipeline
from core.symspell_index import SymSpellIndex
import levenshtein as baseline_wf

BENCH_DATA_DIR = os.path.join(BACKEND_DIR, "data", "benchmarks")
CORPORA_DIR = os.path.join(BACKEND_DIR, "data", "corpora")
CACHE_PATH = os.path.join(BACKEND_DIR, "cache", "symspell_ru.pkl")
LM_CACHE_PATH = os.path.join(BACKEND_DIR, "cache", "kn_trigram_lm.pkl")


def _load_lorugec_rows() -> List[Dict]:
    xlsx_path = os.path.join(BENCH_DATA_DIR, "lorugec.xlsx")
    with zipfile.ZipFile(xlsx_path) as z:
        ss = []
        t = ET.fromstring(z.read("xl/sharedStrings.xml"))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        for si in t.findall("s:si", ns):
            ss.append("".join(x.text or "" for x in si.findall(".//s:t", ns)))
        sh = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        rows = []
        for row in sh.findall(".//s:row", ns)[1:]:
            vals = []
            for c in row.findall("s:c", ns):
                v = c.find("s:v", ns)
                vals.append(ss[int(v.text)] if (v is not None and c.attrib.get("t") == "s") else (v.text if v is not None else ""))
            if len(vals) > 6 and vals[5] and vals[6] and "/" not in vals[6]:
                rows.append({
                    "section": vals[3],
                    "source": detokenize_ru(vals[5]),
                    "gold": detokenize_ru(vals[6]),
                })
        return rows


def build_or_load_eval80(seed: int = 2026) -> List[Dict]:
    out_path = os.path.join(BENCH_DATA_DIR, "gramota_eval_80.json")
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)

    rng = random.Random(seed)
    items: List[Dict] = []

    # 1. 20 чистых официальных предложений (strategic_documents)
    with open(os.path.join(BENCH_DATA_DIR, "mg_strategic_test.json"), encoding="utf-8") as f:
        strat = [json.loads(ln) for ln in f if ln.strip()]
    clean_strat = [
        x for x in strat
        if x["source"] == x["correction"] and 35 <= len(x["source"]) <= 150
    ]
    for x in rng.sample(clean_strat, 20):
        items.append({"bucket": "clean_strategic", "source": x["source"], "gold": x["correction"]})

    # 2. 20 реальных предложений с опечатками (RUSpellRU)
    with open(os.path.join(BENCH_DATA_DIR, "ruspellru_test.json"), encoding="utf-8") as f:
        ruspell = [json.loads(ln) for ln in f if ln.strip()]
    err_ruspell = [
        x for x in ruspell
        if x["source"].lstrip("\ufeff") != x["correction"].lstrip("\ufeff")
        and 30 <= len(x["source"]) <= 140
    ]
    for x in rng.sample(err_ruspell, 20):
        items.append({
            "bucket": "real_typos_ruspell",
            "source": x["source"].lstrip("\ufeff").strip(),
            "gold": x["correction"].lstrip("\ufeff").strip(),
        })

    # 3. 20 примеров LORuGEC (10 Grammar + 5 Spelling + 5 Punctuation)
    loru = _load_lorugec_rows()
    loru_grm = [x for x in loru if x["section"] == "Grammar" and 30 <= len(x["source"]) <= 140]
    loru_spl = [x for x in loru if x["section"] == "Spelling" and 30 <= len(x["source"]) <= 140]
    loru_pun = [x for x in loru if x["section"] == "Punctuation" and 30 <= len(x["source"]) <= 140]
    for x in rng.sample(loru_grm, min(10, len(loru_grm))):
        items.append({"bucket": "lorugec_grammar", "source": x["source"], "gold": x["gold"]})
    for x in rng.sample(loru_spl, min(5, len(loru_spl))):
        items.append({"bucket": "lorugec_spelling", "source": x["source"], "gold": x["gold"]})
    for x in rng.sample(loru_pun, min(5, len(loru_pun))):
        items.append({"bucket": "lorugec_punctuation", "source": x["source"], "gold": x["gold"]})

    # 4. 20 предложений SynTagRus-Dev с комбинированным шумом (опечатки + грамматика)
    dev_path = os.path.join(CORPORA_DIR, "ru_syntagrus-ud-dev.conllu")
    clean_dev = []
    with open(dev_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# text = "):
                s = line[len("# text = "):].strip()
                if 40 <= len(s) <= 130 and any("а" <= ch <= "я" for ch in s.lower()):
                    clean_dev.append(s)
    for gold in rng.sample(clean_dev, 20):
        src, _ = corrupt_sentence(gold, rng, typo_prob=0.16, grammar_prob=0.65)
        items.append({"bucket": "syntagrus_synthetic", "source": src, "gold": gold})

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    return items


def main():
    items = build_or_load_eval80()
    print(f"Бенчмарк Gramota-Eval-80 загружен: {len(items)} примеров", flush=True)

    lex = load_lexicon()
    sym = SymSpellIndex.load_cache(CACHE_PATH)
    lm = KneserNeyLM.load(LM_CACHE_PATH)
    checker = LexicalSpellChecker(lexicon=lex, index_type="symspell", index=sym)
    stats_pipe = StatisticalPipeline(lexical_checker=checker, lm=lm)
    ollama = OllamaCorrector(timeout_sec=30.0)
    cfg = RouterConfig()

    # Предрасчёт для каждого предложения: Baseline WF, Fast, Stats (+routing_score), LLM (raw + soft/strict diff)
    raw_llm_cache_file = os.path.join(BENCH_DATA_DIR, "raw_llm_responses_eval80.json")
    saved_llm = {}
    if os.path.exists(raw_llm_cache_file):
        with open(raw_llm_cache_file, "r", encoding="utf-8") as f:
            saved_llm = json.load(f)

    if not saved_llm and not ollama.is_available():
        raise RuntimeError("Ollama недоступна на localhost:11434 — запустите Ollama перед экспериментом!")

    if not saved_llm:
        ollama.correct_sentence("Привет, мир!", use_cache=False)

    per_item_cache = []
    t_wf_total = 0.0
    t_fast_total = 0.0
    t_stats_total = 0.0
    new_llm_records = dict(saved_llm)

    for idx, item in enumerate(items, 1):
        src = item["source"]
        gold = item["gold"]

        # 1. Baseline WF
        t0 = time.perf_counter()
        wf_errs = baseline_wf.check_text_spelling(src)
        t_wf_total += (time.perf_counter() - t0) * 1000
        wf_pred = apply_errors_to_text(src, wf_errs)

        # 2. Fast (SymSpell)
        t0 = time.perf_counter()
        fast_errs = checker.check_text(src, top_k=5)
        t_fast_total += (time.perf_counter() - t0) * 1000
        fast_pred = apply_errors_to_text(src, fast_errs)

        # 3. Stats (SymSpell + Kneser-Ney + pymorphy3)
        t0 = time.perf_counter()
        st_res = stats_pipe.analyze_text(src, enable_morphology=True, top_k=5)
        st_ms = (time.perf_counter() - t0) * 1000
        t_stats_total += st_ms
        st_errs = st_res["errors"]
        st_pred = apply_errors_to_text(src, st_errs)

        sent_infos = []
        wl_exp = expand_whitelist_morphology(set())
        for d in st_res["sentence_diagnostics"]:
            s_errs = [e for e in st_errs if e["start"] >= d["start"] and e["end"] <= d["end"]]
            r_score, _ = compute_routing_score(d, s_errs, cfg)

            sent_txt = d["text"]
            if sent_txt in saved_llm:
                raw_resp = saved_llm[sent_txt]["response"]
                llm_ms = saved_llm[sent_txt]["llm_ms"]
            else:
                tl0 = time.perf_counter()
                llm_res = ollama.correct_sentence(sent_txt, use_cache=False)
                llm_ms = (time.perf_counter() - tl0) * 1000
                raw_resp = llm_res["response"] if llm_res["ok"] else ""
                new_llm_records[sent_txt] = {"response": raw_resp, "llm_ms": llm_ms}

            raw_cleaned = strip_llm_chatter(raw_resp, sent_txt) if raw_resp else sent_txt
            soft_res = extract_validated_diff_edits(
                original_sentence=sent_txt,
                llm_raw_response=raw_resp,
                sentence_offset=d["start"],
                expanded_whitelist=wl_exp,
                max_drift_ratio=0.42,
                strict_guardrails=False,
            )
            strict_res = extract_validated_diff_edits(
                original_sentence=sent_txt,
                llm_raw_response=raw_resp,
                sentence_offset=d["start"],
                expanded_whitelist=wl_exp,
                max_drift_ratio=cfg.max_drift_ratio,
                strict_guardrails=True,
            )
            sent_infos.append({
                "diag": d,
                "routing_score": r_score,
                "llm_ms": llm_ms,
                "raw_text": raw_cleaned or sent_txt,
                "soft_accepted": soft_res["accepted"],
                "soft_edits": soft_res["edits"] if soft_res["accepted"] else [],
                "diff_accepted": strict_res["accepted"],
                "llm_edits": strict_res["edits"] if strict_res["accepted"] else [],
            })

        per_item_cache.append({
            "bucket": item["bucket"],
            "source": src,
            "gold": gold,
            "wf_pred": wf_pred,
            "fast_pred": fast_pred,
            "stats_pred": st_pred,
            "stats_errs": st_errs,
            "stats_ms": st_ms,
            "sent_infos": sent_infos,
        })
        if idx % 10 == 0 or idx == len(items):
            print(f"  Обработано {idx}/{len(items)} примеров...", flush=True)

    if len(new_llm_records) > len(saved_llm):
        with open(raw_llm_cache_file, "w", encoding="utf-8") as f:
            json.dump(new_llm_records, f, ensure_ascii=False, indent=2)

    summary_rows: List[Dict] = []

    def add_summary(label: str, triples: List[Tuple[str, str, str]], total_ms: float, routed_sents: int, total_sents: int, rejected_cnt: int = 0):
        m = evaluate_predictions(triples, normalize_yo_flag=True)
        m["system"] = label
        m["total_ms"] = round(total_ms, 1)
        m["ms_per_1k_words"] = round(total_ms * 1000.0 / max(1, m["total_words"]), 1)
        m["routed_pct"] = round(100.0 * routed_sents / max(1, total_sents), 1)
        m["rejected_by_guardrails"] = rejected_cnt
        summary_rows.append(m)
        print(
            f"[{label:36s}] F0.5={m['f0_5']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f} | "
            f"WER={m['wer_before']:.4f}->{m['wer_after']:.4f} | {m['ms_per_1k_words']} ms/1k | routed={m['routed_pct']}%",
            flush=True,
        )

    total_sents_all = sum(len(x["sent_infos"]) for x in per_item_cache)

    add_summary("Baseline (Wagner-Fischer)", [(x["source"], x["wf_pred"], x["gold"]) for x in per_item_cache], t_wf_total, 0, total_sents_all)
    add_summary("Fast (SymSpell + Weighted DL)", [(x["source"], x["fast_pred"], x["gold"]) for x in per_item_cache], t_fast_total, 0, total_sents_all)
    add_summary("Stats (SymSpell + KN + pymorphy3)", [(x["source"], x["stats_pred"], x["gold"]) for x in per_item_cache], t_stats_total, 0, total_sents_all)

    # Pure LLM без Diff-барьера
    raw_llm_triples = []
    raw_llm_ms = 0.0
    for x in per_item_cache:
        # Собираем предложения из сырых ответов LLM
        parts = []
        cursor = 0
        src = x["source"]
        for si in x["sent_infos"]:
            s_start, s_end = si["diag"]["start"], si["diag"]["end"]
            parts.append(src[cursor:s_start])
            parts.append(si["raw_text"])
            cursor = s_end
            raw_llm_ms += si["llm_ms"]
        parts.append(src[cursor:])
        raw_llm_triples.append((src, "".join(parts), x["gold"]))
    add_summary("Pure LLM (без Diff-барьера)", raw_llm_triples, raw_llm_ms, total_sents_all, total_sents_all)

    # Pure LLM + мягкий Diff-барьер (до ужесточения)
    soft_llm_triples = []
    soft_rejected_total = 0
    for x in per_item_cache:
        edits = []
        for si in x["sent_infos"]:
            if not si["soft_accepted"]:
                soft_rejected_total += 1
            edits.extend(si["soft_edits"])
        soft_llm_triples.append((x["source"], apply_errors_to_text(x["source"], edits), x["gold"]))
    add_summary("Pure LLM (мягкий Diff)", soft_llm_triples, raw_llm_ms, total_sents_all, total_sents_all, soft_rejected_total)

    # Pure LLM + строгий хирургический Diff-барьер
    guard_llm_triples = []
    rejected_total = 0
    for x in per_item_cache:
        edits = []
        for si in x["sent_infos"]:
            if not si["diff_accepted"]:
                rejected_total += 1
            edits.extend(si["llm_edits"])
        guard_llm_triples.append((x["source"], apply_errors_to_text(x["source"], edits), x["gold"]))
    add_summary("Pure LLM (+ Diff-барьер)", guard_llm_triples, raw_llm_ms, total_sents_all, total_sents_all, rejected_total)

    # Свип порога tau_route для построения Парето-фронта гибридного маршрутизатора
    pareto_rows = []
    for tau in [0.0, 0.4, 0.6, 0.75, 1.0, 1.4, 2.0, 99.0]:
        hyb_triples = []
        hyb_ms = t_stats_total
        routed_cnt = 0
        rej_cnt = 0
        for x in per_item_cache:
            llm_edits = []
            for si in x["sent_infos"]:
                if si["routing_score"] >= tau:
                    routed_cnt += 1
                    hyb_ms += si["llm_ms"]
                    if not si["diff_accepted"]:
                        rej_cnt += 1
                    llm_edits.extend(si["llm_edits"])
            merged = _merge_errors(x["stats_errs"], llm_edits)
            hyb_triples.append((x["source"], apply_errors_to_text(x["source"], merged), x["gold"]))

        label = f"Hybrid (tau={tau})"
        add_summary(label, hyb_triples, hyb_ms, routed_cnt, total_sents_all, rej_cnt)
        pareto_rows.append(summary_rows[-1])

    out_csv = os.path.join(BACKEND_DIR, "benchmarks", "hybrid_ablation_pareto.csv")
    fieldnames = [
        "system", "samples", "total_words", "tp", "fp", "fn",
        "precision", "recall", "f1", "f0_5", "exact_match",
        "wer_before", "wer_after", "total_ms", "ms_per_1k_words",
        "routed_pct", "rejected_by_guardrails",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    out_json = os.path.join(BACKEND_DIR, "benchmarks", "hybrid_ablation_pareto.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, ensure_ascii=False, indent=2)
    print(f"\nСохранено в {out_csv}", flush=True)


if __name__ == "__main__":
    main()
