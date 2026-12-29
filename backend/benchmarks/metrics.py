"""Метрики оценки качества коррекции текста (Precision, Recall, F0.5, WER, Exact Match)."""

from __future__ import annotations

import difflib
import re
from typing import Dict, List, Tuple

from razdel import tokenize as razdel_tokenize

PUNCT_NO_SPACE_BEFORE = re.compile(r"\s+([,.;:!?%)\]}»])")
PUNCT_NO_SPACE_AFTER = re.compile(r"([(\[{«])\s+")


def detokenize_ru(text: str) -> str:
    """Нормализует пробелы перед знаками препинания (для корпусов вроде LORuGEC)."""
    s = PUNCT_NO_SPACE_BEFORE.sub(r"\1", text)
    s = PUNCT_NO_SPACE_AFTER.sub(r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def apply_errors_to_text(text: str, errors: List[Dict]) -> str:
    """Применяет список правок по символьным смещениям (с защитой от пересечений)."""
    ordered = sorted(errors, key=lambda e: (e["start"], e["end"]), reverse=True)
    out = text
    last_start = len(text) + 1
    for err in ordered:
        s = int(err["start"])
        e = int(err["end"])
        if e > last_start or s < 0 or e > len(out):
            continue
        rep = err.get("replacement")
        if rep is None:
            continue
        out = out[:s] + rep + out[e:]
        last_start = s
    return out


def _tokens_for_eval(text: str, normalize_yo_flag: bool = True, ignore_case: bool = False) -> List[str]:
    toks = [t.text for t in razdel_tokenize(text)]
    if normalize_yo_flag:
        toks = [t.replace("ё", "е").replace("Ё", "Е") for t in toks]
    if ignore_case:
        toks = [t.lower() for t in toks]
    return toks


def extract_token_edits(src_toks: List[str], tgt_toks: List[str]) -> set:
    """Возвращает множество минимальных токенных правок (i1, i2, target_tuple)."""
    sm = difflib.SequenceMatcher(None, src_toks, tgt_toks, autojunk=False)
    edits = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            edits.add((i1, i2, tuple(tgt_toks[j1:j2])))
    return edits


def word_edit_distance(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i, wa in enumerate(a, 1):
        curr[0] = i
        for j, wb in enumerate(b, 1):
            cost = 0 if wa == wb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, [0] * (n + 1)
    return prev[n]


def evaluate_predictions(
    pairs: List[Tuple[str, str, str]],
    normalize_yo_flag: bool = True,
) -> Dict:
    """Вычисляет агрегированные метрики по тройкам (source, prediction, gold)."""
    tp = 0
    fp = 0
    fn = 0
    exact_matches = 0
    total_gold_words = 0
    wer_edits_before = 0
    wer_edits_after = 0

    for src, pred, gold in pairs:
        s_toks = _tokens_for_eval(src, normalize_yo_flag=normalize_yo_flag)
        p_toks = _tokens_for_eval(pred, normalize_yo_flag=normalize_yo_flag)
        g_toks = _tokens_for_eval(gold, normalize_yo_flag=normalize_yo_flag)

        gold_edits = extract_token_edits(s_toks, g_toks)
        pred_edits = extract_token_edits(s_toks, p_toks)

        tp += len(gold_edits & pred_edits)
        fp += len(pred_edits - gold_edits)
        fn += len(gold_edits - pred_edits)

        if p_toks == g_toks:
            exact_matches += 1

        total_gold_words += max(1, len(g_toks))
        wer_edits_before += word_edit_distance(s_toks, g_toks)
        wer_edits_after += word_edit_distance(p_toks, g_toks)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    f05 = (1.25 * precision * recall / (0.25 * precision + recall)) if (0.25 * precision + recall) > 0 else 0.0

    n = max(1, len(pairs))
    return {
        "samples": len(pairs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "f0_5": round(f05, 4),
        "exact_match": round(exact_matches / n, 4),
        "wer_before": round(wer_edits_before / max(1, total_gold_words), 4),
        "wer_after": round(wer_edits_after / max(1, total_gold_words), 4),
        "total_words": total_gold_words,
    }
