"""Лексический корректор на базе Noisy Channel (SymSpell / BK-дерево + взвешенный Дамерау — Левенштейн)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Set, Tuple

from .bk_tree import BKTree
from .dictionary import (
    INVALID_WORDS,
    Lexicon,
    expand_whitelist_morphology,
    get_morph_analyzer,
    load_lexicon,
    normalize_yo,
)
from .symspell_index import SymSpellIndex
from .weighted_distance import noisy_channel_score

WORD_TOKEN_RE = re.compile(r"[А-Яа-яЁёA-Za-z0-9]+(?:-[А-Яа-яЁёA-Za-z0-9]+)*")
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")

COMPOUND_PREFIXES = (
    "четырех", "сельхоз", "интернет", "высоко", "низко", "псевдо", "мульти",
    "квази", "ультра", "экстра", "онлайн", "офлайн", "видео", "аудио", "радио",
    "электро", "супер", "гипер", "микро", "макро", "транс", "контр", "одно",
    "двух", "трех", "пяти", "много", "мало", "мини", "агро", "авто", "мото",
    "теле", "фото", "кино", "анти", "пост", "полу", "био", "гео", "эко",
    "тур", "веб", "суб", "не",
    "нано", "нейро", "кибер", "медиа", "инфра", "моно", "поли", "гос",
    "спец", "пром", "тепло", "энерго", "авиа", "градо", "нефте", "газо",
    "крипто", "гидро", "термо", "металло",
)


@dataclass
class CandidateDetail:
    word: str
    edit_distance: int
    weighted_distance: float
    log_prior: float
    score: float
    probability: float


def _match_casing(source: str, target: str) -> str:
    if source.isupper() and len(source) > 1:
        return target.upper()
    if source.istitle():
        return target.capitalize()
    return target


class LexicalSpellChecker:
    """Модуль лексической проверки и ранжирования кандидатов по модели зашумлённого канала."""

    def __init__(
        self,
        lexicon: Optional[Lexicon] = None,
        index_type: Literal["symspell", "bktree"] = "symspell",
        max_distance: int = 2,
        beta: float = 6.5,
        prior_weight: float = 0.6,
        index=None,
    ) -> None:
        self.lexicon = lexicon or load_lexicon()
        self.index_type = index_type
        self.max_distance = max_distance
        self.beta = beta
        self.prior_weight = prior_weight

        if index is not None:
            self.index = index
        else:
            vocab = list(self.lexicon.norm_to_forms.keys())
            if index_type == "bktree":
                self.index = BKTree().build(vocab)
            else:
                self.index = SymSpellIndex(max_distance=max_distance, prefix_length=7).build(vocab)

    def rank_candidates(
        self,
        word: str,
        max_distance: Optional[int] = None,
        top_k: int = 5,
    ) -> List[CandidateDetail]:
        """Возвращает отранжированных кандидатов с вероятностями P(w|x)."""
        d_max = self.max_distance if max_distance is None else max_distance
        w_norm = normalize_yo(word)

        raw_hits = self.index.search(w_norm, max_distance=d_max)
        # Если слово длинное и не нашлось кандидатов на d=1..2, можно вернуть пустой список
        scored: List[Tuple[float, str, int, float, float]] = []

        for cand_norm, edit_dist in raw_hits:
            if cand_norm == w_norm or cand_norm in INVALID_WORDS:
                continue
            log_p = self.lexicon.log_prior(cand_norm)
            total_score, w_dist = noisy_channel_score(
                w_norm,
                cand_norm,
                log_prior_prob=log_p,
                beta=self.beta,
                prior_weight=self.prior_weight,
            )
            canonical = self.lexicon.canonical_form(cand_norm)
            scored.append((total_score, canonical, edit_dist, w_dist, log_p))

        scored.sort(key=lambda item: item[0], reverse=True)
        top = scored[:top_k]
        if not top:
            return []

        # Нормировка оценок через softmax (приближённая апостериорная вероятность P(w|x))
        max_s = top[0][0]
        exp_vals = [math.exp(max(-40.0, s - max_s)) for s, *_ in top]
        sum_exp = sum(exp_vals) or 1.0

        results: List[CandidateDetail] = []
        for (total_score, canonical, edit_dist, w_dist, log_p), ev in zip(top, exp_vals):
            results.append(
                CandidateDetail(
                    word=_match_casing(word, canonical),
                    edit_distance=edit_dist,
                    weighted_distance=w_dist,
                    log_prior=round(log_p, 4),
                    score=round(total_score, 4),
                    probability=round(ev / sum_exp, 4),
                )
            )
        return results

    def _is_single_known(self, w_low: str, whitelist: Set[str]) -> bool:
        w_norm = normalize_yo(w_low)
        if w_norm in INVALID_WORDS or w_low in INVALID_WORDS:
            return False
        if w_low in whitelist or w_norm in whitelist:
            return True
        if self.lexicon.contains(w_low):
            return True
        morph = get_morph_analyzer()
        if morph is not None and (morph.word_is_known(w_low) or morph.word_is_known(w_norm)):
            return True
        return False

    def is_known_word(self, token: str, whitelist: Set[str], is_sentence_start: bool = True) -> bool:
        t_low = token.lower()
        t_norm = normalize_yo(t_low)
        if t_norm in INVALID_WORDS or t_low in INVALID_WORDS:
            return False

        # Аббревиатуры верхнего и смешанного регистра (ДОО, НДФЛ, КНИТУ, МФЦ, ДНаТ, мАч)
        upper_cnt = sum(1 for ch in token if ch.isupper())
        if (token.isupper() and 2 <= len(token) <= 8) or (upper_cnt >= 2 and len(token) <= 8):
            return True

        if self._is_single_known(t_low, whitelist):
            return True

        # Продуктивные русские префиксы/сложные основы (одногрупповых, микропредприятий, турпрограммы)
        for pref in COMPOUND_PREFIXES:
            if t_norm.startswith(pref) and len(t_norm) - len(pref) >= 4:
                tail = t_norm[len(pref):]
                if self._is_single_known(tail, whitelist):
                    return True

        # Имена собственные / топонимы с заглавной буквы в середине предложения
        if not is_sentence_start and token[0].isupper() and len(token) >= 3:
            morph = get_morph_analyzer()
            if morph is not None:
                parses = morph.parse(t_low)
                if parses and any(
                    tag in parses[0].tag for tag in ("Surn", "Name", "Patr", "Geox", "Orgn")
                ):
                    return True

        # Для дефисных слов: проверяем части (в т.ч. основы на -о/-е типа "туристско-рекреационной")
        if "-" in t_low:
            parts = [p for p in t_low.split("-") if p]
            if len(parts) >= 2:
                last_ok = self._is_single_known(parts[-1], whitelist)
                if last_ok and all(
                    self._is_single_known(p, whitelist) or (len(p) >= 3 and p.endswith(("о", "е"))) or len(p) >= 4
                    for p in parts[:-1]
                ):
                    return True
        return False

    def check_text(
        self,
        text: str,
        user_whitelist: Optional[Set[str]] = None,
        top_k: int = 5,
    ) -> List[Dict]:
        """Проверяет текст на словарные опечатки и возвращает список ошибок с диагностикой."""
        expanded_wl = expand_whitelist_morphology(user_whitelist or set())
        errors: List[Dict] = []

        matches = list(WORD_TOKEN_RE.finditer(text))
        for idx, match in enumerate(matches):
            token = match.group(0)
            start, end = match.start(), match.end()

            if len(token) <= 1 or token.isdigit():
                continue
            if not CYRILLIC_RE.search(token):
                continue

            prefix_txt = text[max(0, start - 3):start]
            is_sent_start = (idx == 0) or any(p in prefix_txt for p in (".", "!", "?", "\n"))

            if self.is_known_word(token, expanded_wl, is_sentence_start=is_sent_start):
                continue

            ranked = self.rank_candidates(token, top_k=top_k)
            if not ranked:
                continue

            suggestions = [c.word for c in ranked]
            best = suggestions[0]
            if normalize_yo(best.lower()) == normalize_yo(token.lower()):
                continue
            top1_prob = ranked[0].probability
            score_gap = round(ranked[0].score - ranked[1].score, 4) if len(ranked) >= 2 else 10.0

            errors.append({
                "id": f"err_{start}_{end}",
                "word": token,
                "start": start,
                "end": end,
                "type": "spelling",
                "severity": "error",
                "message": (
                    f"Слово «{token}» отсутствует в словаре. "
                    f"Вероятная замена: «{best}» (уверенность {int(top1_prob * 100)}%)."
                ),
                "suggestions": suggestions,
                "replacement": best,
                "rule": f"Noisy Channel ({self.index_type.upper()} + взвеш. Дамерау — Левенштейн)",
                "confidence": top1_prob,
                "score_gap": score_gap,
                "source": "statistical",
                "candidates_meta": [
                    {
                        "word": c.word,
                        "edit_distance": c.edit_distance,
                        "weighted_distance": c.weighted_distance,
                        "log_prior": c.log_prior,
                        "score": c.score,
                        "probability": c.probability,
                    }
                    for c in ranked
                ],
            })

        return errors
