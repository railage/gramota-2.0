"""Генератор реалистичных синтетических ошибок русского языка (для экспериментов ВКР).

Имитирует 2 крупных класса ошибок:
1. Лексико-орфографические (ЙЦУКЕН-раскладка, фонетические замены, транспозиции,
   пропуск непроизносимых/удвоенных букв).
2. Внутрисловарные грамматические (-тся/-ться, предложное управление,
   рассогласование прилагательного и существительного).
"""

from __future__ import annotations

import random
import re
from typing import Dict, List, Tuple

from core.dictionary import get_morph_analyzer
from core.weighted_distance import YCUKEN_COORDS, keyboard_euclidean_distance

WORD_RE = re.compile(r"[А-Яа-яЁё]+")

# Соседи на клавиатуре ЙЦУКЕН (предвычисляем для быстрого шума)
KEYBOARD_NEIGHBORS: Dict[str, List[str]] = {}
for _ch in YCUKEN_COORDS:
    _neigh = [
        _other for _other in YCUKEN_COORDS
        if _other != _ch and keyboard_euclidean_distance(_ch, _other) <= 1.35
    ]
    if _neigh:
        KEYBOARD_NEIGHBORS[_ch] = _neigh

PHONETIC_SUBS: Dict[str, List[str]] = {
    "о": ["а"], "а": ["о"],
    "е": ["и"], "и": ["е", "ы"],
    "г": ["к"], "к": ["г"],
    "д": ["т"], "т": ["д"],
    "б": ["п"], "п": ["б"],
    "в": ["ф"], "ф": ["в"],
    "з": ["с"], "с": ["з"],
    "ж": ["ш"], "ш": ["ж"],
    "ё": ["о", "е"],
}

PREP_BREAK_CASE = {
    "благодаря": "gent",
    "согласно": "gent",
    "вопреки": "gent",
    "без": "datv",
    "для": "datv",
    "при": "gent",
}


def corrupt_word_typo(word: str, rng: random.Random) -> str:
    """Вносит 1 реалистичную опечатку в русское слово длиной >= 4."""
    low = word.lower()
    if len(low) < 4:
        return word

    mode = rng.choices(
        ["phonetic", "keyboard", "transposition", "delete", "double_drop"],
        weights=[0.30, 0.25, 0.20, 0.15, 0.10],
        k=1,
    )[0]

    out = low
    if mode == "phonetic":
        idxs = [i for i, ch in enumerate(low) if ch in PHONETIC_SUBS and i > 0]
        if idxs:
            idx = rng.choice(idxs)
            rep = rng.choice(PHONETIC_SUBS[low[idx]])
            out = low[:idx] + rep + low[idx + 1:]
    elif mode == "keyboard":
        idxs = [i for i, ch in enumerate(low) if ch in KEYBOARD_NEIGHBORS and i > 0]
        if idxs:
            idx = rng.choice(idxs)
            rep = rng.choice(KEYBOARD_NEIGHBORS[low[idx]])
            out = low[:idx] + rep + low[idx + 1:]
    elif mode == "transposition" and len(low) >= 4:
        idx = rng.randint(1, len(low) - 2)
        out = low[:idx] + low[idx + 1] + low[idx] + low[idx + 2:]
    elif mode == "double_drop":
        doubles = [i for i in range(len(low) - 1) if low[i] == low[i + 1]]
        if doubles:
            idx = rng.choice(doubles)
            out = low[:idx] + low[idx + 1:]
        else:
            idx = rng.randint(1, len(low) - 2)
            out = low[:idx] + low[idx + 1:]
    elif mode == "delete":
        idx = rng.randint(1, len(low) - 2)
        out = low[:idx] + low[idx + 1:]

    if out == low:
        idx = rng.randint(1, len(low) - 2)
        out = low[:idx] + low[idx + 1:]

    if word.istitle():
        return out.capitalize()
    if word.isupper():
        return out.upper()
    return out


def corrupt_sentence(
    clean_sentence: str,
    rng: random.Random,
    typo_prob: float = 0.14,
    grammar_prob: float = 0.45,
) -> Tuple[str, List[str]]:
    """Портит чистое русское предложение и возвращает (corrupted_text, error_tags)."""
    morph = get_morph_analyzer()
    tokens = list(WORD_RE.finditer(clean_sentence))
    if len(tokens) < 3:
        return clean_sentence, []

    replacements: Dict[Tuple[int, int], str] = {}
    tags: List[str] = []

    # 1. Пытаемся внести 1 грамматическую ошибку (если выпало)
    if rng.random() < grammar_prob:
        # 1a. -тся / -ться
        for m in tokens:
            w = m.group(0)
            wl = w.lower()
            if wl.endswith("ться") and len(wl) >= 6:
                alt = w[:-4] + "тся" if not w.isupper() else w[:-4] + "ТСЯ"
                replacements[(m.start(), m.end())] = alt
                tags.append("grammar_tsya")
                break
            if wl.endswith("тся") and len(wl) >= 5:
                alt = w[:-3] + "ться" if not w.isupper() else w[:-3] + "ТЬСЯ"
                replacements[(m.start(), m.end())] = alt
                tags.append("grammar_tsya")
                break

        # 1b. Предложное управление
        if not tags and morph is not None:
            for idx in range(len(tokens) - 1):
                prep = tokens[idx].group(0).lower()
                if prep in PREP_BREAK_CASE:
                    nxt = tokens[idx + 1]
                    p = morph.parse(nxt.group(0).lower())
                    if p and p[0].tag.POS == "NOUN":
                        inf = p[0].inflect({PREP_BREAK_CASE[prep]})
                        if inf and inf.word != nxt.group(0).lower():
                            rep = inf.word.capitalize() if nxt.group(0).istitle() else inf.word
                            replacements[(nxt.start(), nxt.end())] = rep
                            tags.append("grammar_prep")
                            break

    # 2. Вносим опечатки в слова, не затронутые грамматикой
    for m in tokens:
        span = (m.start(), m.end())
        if span in replacements:
            continue
        w = m.group(0)
        if len(w) >= 5 and rng.random() < typo_prob:
            bad = corrupt_word_typo(w, rng)
            if bad != w:
                replacements[span] = bad
                tags.append("typo")

    if not replacements:
        # Гарантируем хотя бы 1 ошибку, если есть длинное слово
        long_toks = [m for m in tokens if len(m.group(0)) >= 5]
        if long_toks:
            chosen = rng.choice(long_toks)
            bad = corrupt_word_typo(chosen.group(0), rng)
            if bad != chosen.group(0):
                replacements[(chosen.start(), chosen.end())] = bad
                tags.append("typo")

    out = clean_sentence
    for (s, e), rep in sorted(replacements.items(), key=lambda x: x[0][0], reverse=True):
        out = out[:s] + rep + out[e:]
    return out, tags
