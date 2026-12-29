"""Анализатор стиля и читаемости русскоязычного текста.

Быстро (<5 мс) находит реальные стилистические шероховатости без нейросети:
1. Близкие повторы одного слова (тавтология по леммам pymorphy3 в соседних фразах).
2. Слишком длинные предложения (> 28 слов), которые трудно читать с первого раза.
3. Речевые штампы и канцеляризмы с готовой короткой заменой.
"""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Dict, List, Optional, Tuple

from razdel import sentenize, tokenize as razdel_tokenize

from .dictionary import get_morph_analyzer, normalize_yo

CYR_WORD_RE = re.compile(r"^[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*$")

STYLE_STOPWORDS = {
    "быть", "мочь", "стать", "весь", "этот", "тот", "такой", "самый", "свой", "один",
    "который", "какой", "наш", "ваш", "они", "она", "оно", "его", "её", "их",
    "меня", "тебя", "себя", "что", "кто", "где", "когда", "если", "чтобы", "потому",
    "также", "очень", "более", "менее", "даже", "только", "уже", "ещё", "еще",
    "после", "перед", "между", "через", "около", "вместо", "кроме", "или", "либо",
    "однако", "причём", "причем", "зато", "поэтому", "значит", "просто", "всегда",
}

CONTENT_POS = {"NOUN", "VERB", "INFN", "ADJF", "ADJS", "PRTF", "PRTS", "ADVB"}

CLICHE_RULES: List[Tuple[re.Pattern, str, str]] = [
    (
        re.compile(r"\bв\s+настоящий\s+момент\s+времени\b", re.IGNORECASE),
        "сейчас",
        "Громоздкий оборот «в настоящий момент времени» проще заменить одним словом «сейчас».",
    ),
    (
        re.compile(r"\bна\s+сегодняшний\s+день\b", re.IGNORECASE),
        "сейчас",
        "Штамп «на сегодняшний день» обычно легче читается как «сейчас» или «сегодня».",
    ),
    (
        re.compile(r"\bв\s+целях\s+осуществления\b", re.IGNORECASE),
        "чтобы",
        "Канцеляризм «в целях осуществления» делает фразу тяжелее — короче сказать «чтобы».",
    ),
    (
        re.compile(r"\bявляется\s+необходимым\b", re.IGNORECASE),
        "нужно",
        "Оборот «является необходимым» можно упростить до «нужно».",
    ),
    (
        re.compile(r"\bосуществлять\s+проверку\b", re.IGNORECASE),
        "проверять",
        "Конструкцию с «осуществлять» лучше заменить прямым глаголом «проверять».",
    ),
    (
        re.compile(r"\bосуществление\s+проверки\b", re.IGNORECASE),
        "проверка",
        "Отглагольное существительное здесь лишнее — короче написать «проверка».",
    ),
    (
        re.compile(r"\bпроводить\s+анализ\b", re.IGNORECASE),
        "анализировать",
        "Связка «проводить анализ» часто тяжелее простого глагола «анализировать».",
    ),
    (
        re.compile(r"\bввиду\s+того\s+что\b", re.IGNORECASE),
        "потому что",
        "Канцелярский союз «ввиду того что» можно заменить живым «потому что».",
    ),
    (
        re.compile(r"\bимеет\s+место\s+быть\b", re.IGNORECASE),
        "встречается",
        "Речевой штамп «имеет место быть» лучше заменить на «встречается» или «происходит».",
    ),
    (
        re.compile(r"\bв\s+обязательном\s+порядке\b", re.IGNORECASE),
        "обязательно",
        "Оборот «в обязательном порядке» проще заменить на «обязательно».",
    ),
    (
        re.compile(r"\bв\s+скором\s+времени\b", re.IGNORECASE),
        "скоро",
        "Выражение «в скором времени» короче написать как «скоро».",
    ),
]


@lru_cache(maxsize=20000)
def _content_lemma(word_lower: str) -> Optional[str]:
    if len(word_lower) < 4:
        return None
    norm = normalize_yo(word_lower)
    if norm in STYLE_STOPWORDS:
        return None
    morph = get_morph_analyzer()
    parsed = morph.parse(word_lower)
    if not parsed:
        return None
    p = parsed[0]
    if p.tag.POS not in CONTENT_POS:
        return None
    lemma = normalize_yo(p.normal_form)
    if len(lemma) < 4 or lemma in STYLE_STOPWORDS:
        return None
    return lemma


def _match_initial_case(source: str, replacement: str) -> str:
    if source[:1].isupper() and replacement:
        return replacement[:1].upper() + replacement[1:]
    return replacement


def analyze_text_style(text: str) -> Dict:
    """Формирует список практичных стилистических советов и метрик текста."""
    if not text or not text.strip():
        return {
            "metrics": {
                "word_count": 0,
                "sentence_count": 0,
                "avg_sentence_len": 0.0,
                "reading_time_sec": 0,
                "repeat_count": 0,
                "long_sentence_count": 0,
                "cliche_count": 0,
            },
            "tips": [],
        }

    sentences = list(sentenize(text))
    tips: List[Dict] = []

    total_words = 0
    long_sentence_count = 0
    repeat_count = 0
    cliche_count = 0

    # История лемм: lemma -> (global_word_idx, sent_idx, original_surface)
    recent_lemmas: Dict[str, Tuple[int, int, str]] = {}
    flagged_repeat_spans = set()
    global_word_idx = 0

    for s_idx, sent in enumerate(sentences):
        sent_words = [t for t in razdel_tokenize(sent.text) if CYR_WORD_RE.match(t.text)]
        wc = len(sent_words)
        total_words += wc

        if wc > 28:
            long_sentence_count += 1
            snippet = sent.text.strip()
            if len(snippet) > 48:
                snippet = snippet[:48].rstrip() + "…"
            tips.append({
                "id": f"long_{s_idx}_{sent.start}",
                "kind": "long_sentence",
                "title": f"Длинное предложение ({wc} слов)",
                "snippet": snippet,
                "start": sent.start,
                "end": sent.stop,
                "replacement": None,
                "message": "Фразы длиннее 25–28 слов тяжело читать с первого раза — попробуйте разбить на два предложения.",
            })

        for tok in sent_words:
            global_word_idx += 1
            lemma = _content_lemma(tok.text.lower())
            if lemma:
                prev = recent_lemmas.get(lemma)
                if prev is not None:
                    prev_idx, prev_s_idx, prev_surface = prev
                    if (s_idx - prev_s_idx) <= 1 and (global_word_idx - prev_idx) <= 22:
                        abs_start = sent.start + tok.start
                        abs_end = sent.start + tok.stop
                        if (abs_start, abs_end) not in flagged_repeat_spans:
                            flagged_repeat_spans.add((abs_start, abs_end))
                            repeat_count += 1
                            if repeat_count <= 6:
                                tips.append({
                                    "id": f"rep_{abs_start}_{abs_end}",
                                    "kind": "repeat",
                                    "title": "Близкий повтор слова",
                                    "snippet": tok.text,
                                    "start": abs_start,
                                    "end": abs_end,
                                    "replacement": None,
                                    "message": f"Слово «{tok.text}» повторяет «{prev_surface}» в том же или соседнем предложении — можно заменить синонимом.",
                                })
                recent_lemmas[lemma] = (global_word_idx, s_idx, tok.text)

    for pattern, rep, msg in CLICHE_RULES:
        for m in pattern.finditer(text):
            cliche_count += 1
            matched = m.group(0)
            clean_rep = _match_initial_case(matched, rep)
            tips.append({
                "id": f"cliche_{m.start()}_{m.end()}",
                "kind": "cliche",
                "title": "Канцеляризм / штамп",
                "snippet": matched,
                "start": m.start(),
                "end": m.end(),
                "replacement": clean_rep,
                "message": msg,
            })

    tips.sort(key=lambda item: item["start"])
    sent_cnt = max(1, len(sentences)) if total_words > 0 else 0
    avg_len = round(total_words / sent_cnt, 1) if sent_cnt else 0.0
    read_sec = max(5, round(total_words / 3.0)) if total_words > 0 else 0

    return {
        "metrics": {
            "word_count": total_words,
            "sentence_count": sent_cnt,
            "avg_sentence_len": avg_len,
            "reading_time_sec": read_sec,
            "repeat_count": repeat_count,
            "long_sentence_count": long_sentence_count,
            "cliche_count": cliche_count,
        },
        "tips": tips,
    }
