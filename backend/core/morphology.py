"""Морфологический анализатор (pymorphy3 + razdel) для поиска грамматических ошибок.

Выявляет внутрисловарные ошибки, невидимые для словарного поиска:
1. Правописание глаголов на «-тся / -ться» (инфинитив vs 3-е лицо).
2. Нарушение падежного управления после предлогов с жёстким управлением
   (благодаря, согласно, вопреки, при, для, без, из-за, через и др.).
3. Рассогласование прилагательных/причастий/местоимений с существительными
   по роду, числу и падежу.
4. Формирование морфологических признаков предложения для гибридного маршрутизатора.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Set, Tuple

from razdel import sentenize, tokenize as razdel_tokenize

from .dictionary import get_morph_analyzer, normalize_yo
from .ngram_lm import KneserNeyLM

CYRILLIC_WORD_RE = re.compile(r"^[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*$")

# Модальные / безличные / фазовые слова перед инфинитивом («-ться»)
INFINITIVE_TRIGGERS: Set[str] = {
    "надо", "нужно", "необходимо", "можно", "нельзя", "пора", "стоит", "следует",
    "хочу", "хочешь", "хочет", "хотим", "хотите", "хотят", "хотелось", "хочется",
    "могу", "можешь", "может", "можем", "можете", "могут", "мог", "могла", "могли",
    "должен", "должна", "должно", "должны", "обязан", "обязана", "обязаны",
    "буду", "будешь", "будет", "будем", "будете", "будут",
    "стану", "станешь", "станет", "станем", "станете", "станут",
    "начал", "начала", "начали", "начинает", "начинают", "перестал", "перестала", "перестали",
    "продолжает", "продолжают", "пытается", "пытаются", "старается", "стараются",
    "боится", "боятся", "любит", "любят", "умеет", "умеют", "собирается", "планирует",
    "готов", "готова", "готовы", "рад", "рада", "рады", "трудно", "легко", "важно", "сложно",
}

# Предлоги с однозначным (или строго доминирующим в деловом/академическом стиле) падежом
PREPOSITION_CASE_MAP: Dict[str, Tuple[Set[str], str]] = {
    "благодаря": ({"datv"}, "дательного"),
    "вопреки": ({"datv"}, "дательного"),
    "согласно": ({"datv"}, "дательного"),
    "наперекор": ({"datv"}, "дательного"),
    "подобно": ({"datv"}, "дательного"),
    "при": ({"loct"}, "предложного"),
    "без": ({"gent"}, "родительного"),
    "безо": ({"gent"}, "родительного"),
    "для": ({"gent"}, "родительного"),
    "ради": ({"gent"}, "родительного"),
    "из-за": ({"gent"}, "родительного"),
    "из-под": ({"gent"}, "родительного"),
    "около": ({"gent"}, "родительного"),
    "вокруг": ({"gent"}, "родительного"),
    "вместо": ({"gent"}, "родительного"),
    "кроме": ({"gent"}, "родительного"),
    "среди": ({"gent"}, "родительного"),
    "после": ({"gent"}, "родительного"),
    "от": ({"gent"}, "родительного"),
    "до": ({"gent"}, "родительного"),
    "через": ({"accs"}, "винительного"),
    "сквозь": ({"accs"}, "винительного"),
    "перед": ({"ablt"}, "творительного"),
    "передо": ({"ablt"}, "творительного"),
    "над": ({"ablt"}, "творительного"),
    "надо": ({"ablt"}, "творительного"),
}

CASE_RU_NAMES = {
    "nomn": "именительный",
    "gent": "родительный",
    "datv": "дательный",
    "accs": "винительный",
    "ablt": "творительный",
    "loct": "предложный",
}

ALL_CASES = ("nomn", "gent", "datv", "accs", "ablt", "loct")

TIME_DURATION_WORDS: Set[str] = {
    "дня", "дней", "недели", "недель", "месяца", "месяцев", "года", "лет",
    "часа", "часов", "минут", "минуты", "секунд", "суток", "века", "веков",
    "времени", "периода", "срока", "семестра", "квартала", "десятилетия",
    "двух", "трех", "четырех", "пяти", "нескольких", "длительного", "долгого",
    "ближайшего", "прошлого", "текущего", "всего",
}


def _match_case_style(source: str, target: str) -> str:
    if source.isupper() and len(source) > 1:
        return target.upper()
    if source.istitle():
        return target.capitalize()
    return target


@dataclass
class TokenSpan:
    text: str
    norm: str
    start: int
    end: int
    is_word: bool


def split_sentences_and_tokens(text: str) -> List[Tuple[int, int, str, List[TokenSpan]]]:
    """Разбивает текст на предложения и токены с точными символьными индексами."""
    result = []
    for sent in sentenize(text):
        tokens: List[TokenSpan] = []
        for tok in razdel_tokenize(sent.text):
            abs_start = sent.start + tok.start
            abs_end = sent.start + tok.stop
            is_w = bool(CYRILLIC_WORD_RE.match(tok.text))
            tokens.append(
                TokenSpan(
                    text=tok.text,
                    norm=normalize_yo(tok.text),
                    start=abs_start,
                    end=abs_end,
                    is_word=is_w,
                )
            )
        result.append((sent.start, sent.stop, sent.text, tokens))
    return result


class MorphologyChecker:
    """Детектор грамматических и морфологических рассогласований."""

    def __init__(self, lm: Optional[KneserNeyLM] = None) -> None:
        self.morph = get_morph_analyzer()
        self.lm = lm

    def _is_noun_or_pronoun(self, word: str) -> bool:
        if not self.morph:
            return False
        return any(p.tag.POS in ("NOUN", "NPRO") for p in self.morph.parse(word)[:4])

    def _possible_cases(self, word: str) -> Set[str]:
        if not self.morph:
            return set()
        cases = set()
        for p in self.morph.parse(word):
            if p.tag.case:
                cases.add(p.tag.case)
        return cases

    def _inflect_to_case(self, word: str, target_cases: Set[str]) -> Optional[str]:
        if not self.morph:
            return None
        for p in self.morph.parse(word):
            if p.tag.POS in ("NOUN", "NPRO", "ADJF", "PRTF"):
                for tc in target_cases:
                    inflected = p.inflect({tc})
                    if inflected:
                        return inflected.word
        return None

    def _check_tsya(
        self,
        tokens: List[TokenSpan],
        word_indices: List[int],
        pos_in_words: int,
    ) -> Optional[Dict]:
        """Проверяет глагол на '-тся / -ться' по триггерам инфинитива и N-граммам."""
        tok_idx = word_indices[pos_in_words]
        tok = tokens[tok_idx]
        w_low = tok.text.lower()
        if not (w_low.endswith("тся") or w_low.endswith("ться")):
            return None
        if len(w_low) < 5:
            return None

        is_inf_form = w_low.endswith("ться")
        alt_word = (w_low[:-4] + "тся") if is_inf_form else (w_low[:-3] + "ться")

        # Убеждаемся, что альтернативная форма вообще существует как глагол
        if self.morph:
            alt_parses = [p for p in self.morph.parse(alt_word) if p.tag.POS in ("VERB", "INFN")]
            if not alt_parses:
                return None

        # Смотрим 1–3 слова слева на триггеры инфинитива
        left_words = [
            tokens[word_indices[k]].norm
            for k in range(max(0, pos_in_words - 3), pos_in_words)
        ]
        has_inf_trigger = any(lw in INFINITIVE_TRIGGERS for lw in left_words)

        # Смотрим подлежащее в именительном падеже слева (без триггера инфинитива)
        has_nomn_subject = False
        if not has_inf_trigger and self.morph and pos_in_words > 0:
            prev_w = tokens[word_indices[pos_in_words - 1]].text.lower()
            prev_parses = self.morph.parse(prev_w)
            if prev_parses and prev_parses[0].tag.POS in ("NOUN", "NPRO"):
                if "nomn" in self._possible_cases(prev_w):
                    # "он/студент делает" -> 3-е лицо (но не "должен/готов")
                    if prev_parses[0].tag.number == "sing" or prev_parses[0].tag.person == "3per":
                        has_nomn_subject = True

        # Если есть явный грамматический триггер
        expected_inf: Optional[bool] = None
        reason = ""
        conf = 0.0

        if has_inf_trigger and not is_inf_form:
            expected_inf = True
            reason = "После модального/безличного слова требуется инфинитив («что делать?» — с «-ться»)."
            conf = 0.92
        elif has_nomn_subject and is_inf_form:
            expected_inf = False
            reason = "При согласованном подлежащем в 3-м лице требуется личная форма («что делает?» — без «ь»)."
            conf = 0.88
        elif self.lm is not None:
            # Статистическая проверка через N-граммную модель Кнезера — Нея
            l2 = tokens[word_indices[pos_in_words - 2]].norm if pos_in_words >= 2 else None
            l1 = tokens[word_indices[pos_in_words - 1]].norm if pos_in_words >= 1 else None
            r1 = tokens[word_indices[pos_in_words + 1]].norm if pos_in_words + 1 < len(word_indices) else None
            r2 = tokens[word_indices[pos_in_words + 2]].norm if pos_in_words + 2 < len(word_indices) else None

            s_cur = self.lm.local_context_score(tok.norm, l2, l1, r1, r2)
            s_alt = self.lm.local_context_score(normalize_yo(alt_word), l2, l1, r1, r2)
            if s_alt - s_cur > 2.2:
                expected_inf = not is_inf_form
                reason = "N-граммная языковая модель указывает на несоответствие формы «-тся/-ться» контексту."
                conf = min(0.9, round(0.65 + (s_alt - s_cur) * 0.05, 3))

        if expected_inf is None:
            return None

        fixed = _match_case_style(tok.text, alt_word)
        return {
            "id": f"morph_tsya_{tok.start}_{tok.end}",
            "word": tok.text,
            "start": tok.start,
            "end": tok.end,
            "type": "grammar",
            "severity": "warning",
            "message": reason,
            "suggestions": [fixed, tok.text],
            "replacement": fixed,
            "rule": "Морфология: правило «-тся / -ться»",
            "confidence": conf,
            "score_gap": round(conf * 4.0, 3),
            "source": "morphology",
        }

    def _check_preposition_government(
        self,
        tokens: List[TokenSpan],
        word_indices: List[int],
        pos_in_words: int,
    ) -> Optional[Dict]:
        """Проверяет падежное управление после предлогов («согласно приказа» -> «согласно приказу»)."""
        if not self.morph or pos_in_words + 1 >= len(word_indices):
            return None

        prep_tok = tokens[word_indices[pos_in_words]]
        prep_norm = prep_tok.norm
        rule_entry = PREPOSITION_CASE_MAP.get(prep_norm)
        if not rule_entry:
            return None

        req_cases, case_ru = rule_entry

        # Ищем зависимое существительное (сразу за предлогом или через 1 прилагательное)
        next1 = tokens[word_indices[pos_in_words + 1]]
        if next1.end - prep_tok.end > 25:
            return None

        p1 = self.morph.parse(next1.text.lower())
        if not p1:
            return None

        target_tok = next1
        # Если сразу после предлога идёт прилагательное/местоимение, а за ним существительное
        if p1[0].tag.POS in ("ADJF", "PRTF", "NUMR") and pos_in_words + 2 < len(word_indices):
            next2 = tokens[word_indices[pos_in_words + 2]]
            p2 = self.morph.parse(next2.text.lower())
            if p2 and p2[0].tag.POS in ("NOUN", "NPRO"):
                # Проверяем падежи и прилагательного, и существительного
                cases1 = self._possible_cases(next1.text.lower())
                cases2 = self._possible_cases(next2.text.lower())
                if (cases1 & req_cases) or (cases2 & req_cases):
                    return None
                target_tok = next2
        else:
            # Исключение: "при этом", "при том" (это ок), а также проверяем все разборы
            if p1[0].tag.POS not in ("NOUN", "NPRO"):
                return None
            cases1 = self._possible_cases(next1.text.lower())
            if not cases1 or (cases1 & req_cases):
                return None

        # Проверяем, что оба слова словарные (иначе pymorphy3 догадывается по суффиксу на опечатках вроде «тулфей»)
        if not (self.morph.word_is_known(target_tok.text.lower()) or self.morph.word_is_known(target_tok.norm)):
            return None

        # Дополнительная защита от омонимии: если хотя бы один разбор имеет нужный падеж, не трогаем
        target_cases = self._possible_cases(target_tok.text.lower())
        if not target_cases or (target_cases & req_cases):
            return None

        fixed_raw = self._inflect_to_case(target_tok.text.lower(), req_cases)
        if not fixed_raw or normalize_yo(fixed_raw) == target_tok.norm:
            return None

        fixed = _match_case_style(target_tok.text, fixed_raw)
        return {
            "id": f"morph_prep_{target_tok.start}_{target_tok.end}",
            "word": target_tok.text,
            "start": target_tok.start,
            "end": target_tok.end,
            "type": "grammar",
            "severity": "warning",
            "message": f"После предлога «{prep_tok.text}» требуется форма {case_ru} падежа: «{fixed}».",
            "suggestions": [fixed, target_tok.text],
            "replacement": fixed,
            "rule": "Морфология: предложное управление",
            "confidence": 0.87,
            "score_gap": 3.5,
            "source": "morphology",
        }

    def _check_adj_noun_agreement(
        self,
        tokens: List[TokenSpan],
        word_indices: List[int],
        pos_in_words: int,
    ) -> Optional[Dict]:
        """Проверяет согласование прилагательного и следующего за ним существительного."""
        if not self.morph or pos_in_words + 1 >= len(word_indices):
            return None

        adj_idx = word_indices[pos_in_words]
        noun_idx = word_indices[pos_in_words + 1]
        # Проверяем, что между ними нет запятой/тире или других знаков
        if noun_idx != adj_idx + 1:
            return None

        adj_tok = tokens[adj_idx]
        noun_tok = tokens[noun_idx]

        # Не проверяем согласование, если одно из слов — несловарная опечатка (её сначала правит SymSpell)
        if not (
            (self.morph.word_is_known(adj_tok.text.lower()) or self.morph.word_is_known(adj_tok.norm))
            and (self.morph.word_is_known(noun_tok.text.lower()) or self.morph.word_is_known(noun_tok.norm))
        ):
            return None

        adj_parses = self.morph.parse(adj_tok.text.lower())
        noun_parses = self.morph.parse(noun_tok.text.lower())
        if not adj_parses or not noun_parses:
            return None

        # Берём только чистые прилагательные (причастия PRTF часто управляют творит./дат. падежом: «занятых обслуживанием»)
        # и исключаем слова с вероятной ролью существительного («у больных гемофилией»)
        if adj_parses[0].tag.POS != "ADJF":
            return None
        if any(p.tag.POS in ("ADVB", "PRED", "PREP", "CONJ", "VERB", "NOUN", "PRTF") and p.score > 0.12 for p in adj_parses):
            return None

        # Исключаем однородные определения в ед. ч. перед существительным во мн. ч.: «экономической и социальной сфер»
        if (
            pos_in_words > 0
            and tokens[word_indices[pos_in_words - 1]].norm in ("и", "или", "либо", "да")
            and noun_parses[0].tag.number == "plur"
            and adj_parses[0].tag.number == "sing"
        ):
            return None

        # Второе слово должно быть уверенным существительным (и не неизменяемым)
        if noun_parses[0].tag.POS != "NOUN":
            return None
        if "Fixd" in noun_parses[0].tag:
            return None
        if any(p.tag.POS in ("VERB", "INFN", "ADVB") and p.score > 0.25 for p in noun_parses):
            return None

        # Собираем множества граммем (gender_or_plur, case) для обоих слов
        adj_feats: Set[Tuple[str, str]] = set()
        for p in adj_parses:
            if p.tag.POS == "ADJF" and p.tag.number and p.tag.case:
                g = "plur" if p.tag.number == "plur" else (p.tag.gender or "unk")
                adj_feats.add((g, p.tag.case))

        noun_feats: Set[Tuple[str, str]] = set()
        for p in noun_parses:
            if p.tag.POS == "NOUN" and p.tag.number and p.tag.case:
                g = "plur" if p.tag.number == "plur" else (p.tag.gender or "unk")
                noun_feats.add((g, p.tag.case))

        if not adj_feats or not noun_feats:
            return None
        if adj_feats & noun_feats:
            return None

        # Пытаемся просклонять прилагательное под первый разбор существительного
        target_noun = noun_parses[0]
        grammemes = {target_noun.tag.number, target_noun.tag.case}
        if target_noun.tag.number == "sing" and target_noun.tag.gender:
            grammemes.add(target_noun.tag.gender)

        inflected = adj_parses[0].inflect(grammemes)
        if not inflected:
            return None
        fixed = _match_case_style(adj_tok.text, inflected.word)
        if normalize_yo(fixed) == adj_tok.norm:
            return None

        return {
            "id": f"morph_agr_{adj_tok.start}_{adj_tok.end}",
            "word": adj_tok.text,
            "start": adj_tok.start,
            "end": adj_tok.end,
            "type": "grammar",
            "severity": "warning",
            "message": (
                f"Нарушено согласование «{adj_tok.text} {noun_tok.text}» по роду, числу или падежу. "
                f"Рекомендуется: «{fixed} {noun_tok.text}»."
            ),
            "suggestions": [fixed, adj_tok.text],
            "replacement": fixed,
            "rule": "Морфология: согласование прилагательного и существительного",
            "confidence": 0.85,
            "score_gap": 3.0,
            "source": "morphology",
        }

    def _check_derived_preposition(
        self,
        tokens: List[TokenSpan],
        word_indices: List[int],
        pos_in_words: int,
    ) -> Optional[Dict]:
        """Проверяет временные предлоги «в течение» / «в продолжение» против «в течении»."""
        if pos_in_words + 2 >= len(word_indices):
            return None
        w0 = tokens[word_indices[pos_in_words]]
        w1 = tokens[word_indices[pos_in_words + 1]]
        w2 = tokens[word_indices[pos_in_words + 2]]
        if w0.norm != "в" or w1.norm not in ("течении", "продолжении"):
            return None
        if w1.start - w0.end > 2 or w2.start - w1.end > 3:
            return None
        if w2.norm not in TIME_DURATION_WORDS:
            return None
        fixed = _match_case_style(w1.text, "течение" if w1.norm == "течении" else "продолжение")
        return {
            "id": f"morph_prep_time_{w1.start}_{w1.end}",
            "word": w1.text,
            "start": w1.start,
            "end": w1.end,
            "type": "grammar",
            "severity": "warning",
            "message": f"Временной производный предлог «в {fixed}» пишется с буквой «е» на конце.",
            "suggestions": [fixed, w1.text],
            "replacement": fixed,
            "rule": "Морфология: производные предлоги времени",
            "confidence": 0.91,
            "score_gap": 4.0,
            "source": "morphology",
        }

    def check_sentence(self, tokens: List[TokenSpan], known_words_only: bool = True) -> List[Dict]:
        """Анализирует одно токенизированное предложение на грамматические ошибки."""
        word_indices = [i for i, t in enumerate(tokens) if t.is_word]
        if not word_indices:
            return []

        findings: List[Dict] = []
        seen_spans: Set[Tuple[int, int]] = set()

        for pos in range(len(word_indices)):
            for checker in (
                self._check_tsya,
                self._check_preposition_government,
                self._check_adj_noun_agreement,
                self._check_derived_preposition,
            ):
                res = checker(tokens, word_indices, pos)
                if res:
                    span = (res["start"], res["end"])
                    if span not in seen_spans:
                        seen_spans.add(span)
                        findings.append(res)

        return findings
