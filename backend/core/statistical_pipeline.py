"""Объединённый статистико-морфологический конвейер коррекции текста (без LLM).

Объединяет 3 слоя:
1. Лексический поиск (SymSpell + взвешенный Дамерау — Левенштейн).
2. Контекстное переранжирование по N-граммной модели Кнезера — Нея P(w | context).
3. Морфологический контроль (pymorphy3 + razdel): -тся/-ться, предложное управление,
   согласование прилагательных и существительных, плюс базовые паронимические проверки.

Также формирует диагностику по каждому предложению (перплексия, уверенность, конфликты)
для последующей маршрутизации в локальную LLM (Ollama).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

from .dictionary import INVALID_WORDS, expand_whitelist_morphology, normalize_yo
from .morphology import MorphologyChecker, TokenSpan, split_sentences_and_tokens
from .ngram_lm import KneserNeyLM
from .spell_engine import LexicalSpellChecker, _match_casing
from .weighted_distance import noisy_channel_score

# Частые словарные смешения (Real-Word Errors), которые проверяются контекстно по N-граммам
CONFUSION_PAIRS: Dict[str, List[str]] = {
    "одеть": ["надеть"],
    "надеть": ["одеть"],
    "компания": ["кампания"],
    "кампания": ["компания"],
    "придел": ["предел"],
    "лиш": ["лишь"],
    "роботу": ["работу"],
    "пробывать": ["пробовать"],
}

# Частые слитные/ошибочные сочетания, требующие раздельного или дефисного написания
SPLIT_WORDS_MAP: Dict[str, Tuple[str, str]] = {
    "безтолку": ("без толку", "Наречное сочетание «без толку» пишется раздельно."),
    "втечение": ("в течение", "Производный предлог «в течение» пишется раздельно."),
    "втечении": ("в течение", "Производный предлог «в течение» пишется раздельно и с «е» на конце."),
    "впродолжение": ("в продолжение", "Производный предлог «в продолжение» пишется раздельно."),
    "впродолжении": ("в продолжение", "Производный предлог «в продолжение» пишется раздельно и с «е» на конце."),
    "взаключение": ("в заключение", "Производный предлог «в заключение» пишется раздельно."),
    "вцелом": ("в целом", "Сочетание «в целом» пишется раздельно."),
    "всвязи": ("в связи", "Сочетание «в связи» пишется раздельно."),
    "вобщем": ("в общем", "Вводное сочетание «в общем» пишется раздельно."),
    "изза": ("из-за", "Предлог «из-за» пишется через дефис."),
    "изпод": ("из-под", "Предлог «из-под» пишется через дефис."),
    "потомучто": ("потому что", "Составной союз «потому что» пишется раздельно."),
    "таккак": ("так как", "Составной союз «так как» пишется раздельно."),
    "какбудто": ("как будто", "Союз «как будто» пишется раздельно."),
    "впринципе": ("в принципе", "Сочетание «в принципе» пишется раздельно."),
}

# Безусловно ошибочные просторечные/устаревшие написания, иногда попадающие в крупные словари
ALWAYS_WARN_WORDS: Dict[str, Tuple[str, str]] = {
    "придти": ("прийти", "Нормативное современное написание глагола — «прийти»."),
    "будующий": ("будущий", "Орфографическая ошибка: пишется «будущий» (без «ю»)."),
    "полуторами": ("полутора", "Числительное «полтора» в косвенных падежах имеет форму «полутора»."),
}


class StatisticalPipeline:
    """Единый статистический конвейер: SymSpell + Kneser-Ney LM + pymorphy3."""

    def __init__(
        self,
        lexical_checker: LexicalSpellChecker,
        lm: Optional[KneserNeyLM] = None,
        context_weight: float = 0.22,
    ) -> None:
        self.lexical = lexical_checker
        self.lm = lm
        self.context_weight = context_weight
        self.morph_checker = MorphologyChecker(lm=lm)

    def _rerank_with_context(
        self,
        typed_word: str,
        tokens: List[TokenSpan],
        word_indices: List[int],
        pos_in_words: int,
        top_k: int = 5,
    ) -> List[Dict]:
        """Ранжирует кандидатов с учётом канала ошибок, униграмм и N-граммного контекста."""
        raw_cands = self.lexical.rank_candidates(typed_word, top_k=max(top_k, 8))
        if not raw_cands:
            return []

        if self.lm is None:
            return [
                {
                    "word": c.word,
                    "edit_distance": c.edit_distance,
                    "weighted_distance": c.weighted_distance,
                    "log_prior": c.log_prior,
                    "context_log_prob": 0.0,
                    "score": c.score,
                    "probability": c.probability,
                }
                for c in raw_cands[:top_k]
            ]

        l2 = tokens[word_indices[pos_in_words - 2]].norm if pos_in_words >= 2 else None
        l1 = tokens[word_indices[pos_in_words - 1]].norm if pos_in_words >= 1 else None
        r1 = tokens[word_indices[pos_in_words + 1]].norm if pos_in_words + 1 < len(word_indices) else None
        r2 = tokens[word_indices[pos_in_words + 2]].norm if pos_in_words + 2 < len(word_indices) else None

        w_norm = normalize_yo(typed_word)
        rescored = []
        for c in raw_cands:
            cand_norm = normalize_yo(c.word)
            base_score, _ = noisy_channel_score(
                w_norm,
                cand_norm,
                log_prior_prob=c.log_prior,
                beta=self.lexical.beta,
                prior_weight=self.lexical.prior_weight,
            )
            ctx_lp = self.lm.local_context_score(cand_norm, l2, l1, r1, r2)
            total = base_score + self.context_weight * ctx_lp
            rescored.append((total, c, round(ctx_lp, 4)))

        rescored.sort(key=lambda item: item[0], reverse=True)
        top = rescored[:top_k]
        max_s = top[0][0]
        exp_vals = [math.exp(max(-40.0, s - max_s)) for s, _, _ in top]
        sum_exp = sum(exp_vals) or 1.0

        return [
            {
                "word": c.word,
                "edit_distance": c.edit_distance,
                "weighted_distance": c.weighted_distance,
                "log_prior": c.log_prior,
                "context_log_prob": ctx_lp,
                "score": round(total, 4),
                "probability": round(ev / sum_exp, 4),
            }
            for (total, c, ctx_lp), ev in zip(top, exp_vals)
        ]

    def _check_paronym_or_norm(
        self,
        tok: TokenSpan,
        tokens: List[TokenSpan],
        word_indices: List[int],
        pos_in_words: int,
    ) -> Optional[Dict]:
        """Проверяет словарные смешения (придти/прийти, одеть/надеть, компания/кампания)."""
        if tok.norm in ALWAYS_WARN_WORDS:
            fixed_base, msg = ALWAYS_WARN_WORDS[tok.norm]
            fixed = _match_casing(tok.text, fixed_base)
            return {
                "id": f"norm_{tok.start}_{tok.end}",
                "word": tok.text,
                "start": tok.start,
                "end": tok.end,
                "type": "grammar" if tok.norm == "полуторами" else "spelling",
                "severity": "warning",
                "message": msg,
                "suggestions": [fixed, tok.text],
                "replacement": fixed,
                "rule": "Орфографическая/грамматическая норма",
                "confidence": 0.96,
                "score_gap": 5.0,
                "source": "statistical",
            }

        if self.lm is None:
            return None

        alts = CONFUSION_PAIRS.get(tok.norm)
        if not alts:
            return None

        l2 = tokens[word_indices[pos_in_words - 2]].norm if pos_in_words >= 2 else None
        l1 = tokens[word_indices[pos_in_words - 1]].norm if pos_in_words >= 1 else None
        r1 = tokens[word_indices[pos_in_words + 1]].norm if pos_in_words + 1 < len(word_indices) else None
        r2 = tokens[word_indices[pos_in_words + 2]].norm if pos_in_words + 2 < len(word_indices) else None

        cur_lp = self.lm.local_context_score(tok.norm, l2, l1, r1, r2)
        best_alt = None
        best_diff = 0.0
        for alt in alts:
            if " " in alt:
                continue
            alt_lp = self.lm.local_context_score(normalize_yo(alt), l2, l1, r1, r2)
            diff = alt_lp - cur_lp
            if diff > best_diff:
                best_diff = diff
                best_alt = alt

        # Строгий порог > 2.8, чтобы не делать ложных срабатываний на допустимых контекстах
        if best_alt and best_diff > 2.8:
            fixed = _match_casing(tok.text, best_alt)
            return {
                "id": f"ctx_{tok.start}_{tok.end}",
                "word": tok.text,
                "start": tok.start,
                "end": tok.end,
                "type": "context",
                "severity": "warning",
                "message": f"Слово «{tok.text}» маловероятно в данном контексте. Возможно, имелось в виду «{fixed}».",
                "suggestions": [fixed, tok.text],
                "replacement": fixed,
                "rule": "N-граммная контекстная модель (Кнезер — Нея)",
                "confidence": min(0.92, round(0.65 + best_diff * 0.05, 3)),
                "score_gap": round(best_diff, 3),
                "source": "ngram",
            }
        return None

    def analyze_text(
        self,
        text: str,
        user_whitelist: Optional[Set[str]] = None,
        enable_morphology: bool = True,
        top_k: int = 5,
    ) -> Dict:
        """Выполняет полный статистико-морфологический анализ текста по предложениям."""
        expanded_wl = expand_whitelist_morphology(user_whitelist or set())
        sentences = split_sentences_and_tokens(text)

        all_errors: List[Dict] = []
        sentence_diagnostics: List[Dict] = []
        seen_spans: Set[Tuple[int, int]] = set()

        for sent_idx, (s_start, s_end, s_text, tokens) in enumerate(sentences):
            word_indices = [i for i, t in enumerate(tokens) if t.is_word]
            sent_oov = 0
            sent_confidences: List[float] = []
            sent_gaps: List[float] = []
            sent_grammar_conflicts = 0

            # 1. Лексический контур + контекстное переранжирование по N-граммам
            for pos_w, tok_idx in enumerate(word_indices):
                tok = tokens[tok_idx]
                if len(tok.text) <= 1 or tok.text.isdigit():
                    continue
                if tok.norm in SPLIT_WORDS_MAP:
                    fixed_base, msg = SPLIT_WORDS_MAP[tok.norm]
                    fixed = _match_casing(tok.text, fixed_base)
                    span = (tok.start, tok.end)
                    if span not in seen_spans:
                        seen_spans.add(span)
                        all_errors.append({
                            "id": f"split_{tok.start}_{tok.end}",
                            "word": tok.text,
                            "start": tok.start,
                            "end": tok.end,
                            "type": "spelling",
                            "severity": "error",
                            "message": msg,
                            "suggestions": [fixed, tok.text],
                            "replacement": fixed,
                            "rule": "Слитное и раздельное написание",
                            "confidence": 0.95,
                            "score_gap": 5.0,
                            "source": "statistical",
                        })
                        sent_confidences.append(0.95)
                        sent_gaps.append(5.0)
                    continue
                if self.lexical.is_known_word(tok.text, expanded_wl, is_sentence_start=(pos_w == 0)):
                    # Словарное слово — проверяем норму и паронимы по N-граммам
                    if enable_morphology:
                        rwe = self._check_paronym_or_norm(tok, tokens, word_indices, pos_w)
                        if rwe and (rwe["start"], rwe["end"]) not in seen_spans:
                            seen_spans.add((rwe["start"], rwe["end"]))
                            all_errors.append(rwe)
                            sent_confidences.append(rwe["confidence"])
                            sent_gaps.append(rwe["score_gap"])
                    continue

                sent_oov += 1
                ranked_meta = self._rerank_with_context(tok.text, tokens, word_indices, pos_w, top_k=top_k)
                if not ranked_meta:
                    continue

                suggestions = [m["word"] for m in ranked_meta]
                best = suggestions[0]
                if normalize_yo(best.lower()) == tok.norm:
                    continue

                top1_prob = ranked_meta[0]["probability"]
                score_gap = round(ranked_meta[0]["score"] - ranked_meta[1]["score"], 4) if len(ranked_meta) >= 2 else 10.0
                sent_confidences.append(top1_prob)
                sent_gaps.append(score_gap)

                span = (tok.start, tok.end)
                if span not in seen_spans:
                    seen_spans.add(span)
                    all_errors.append({
                        "id": f"err_{tok.start}_{tok.end}",
                        "word": tok.text,
                        "start": tok.start,
                        "end": tok.end,
                        "type": "spelling",
                        "severity": "error",
                        "message": (
                            f"Слово «{tok.text}» отсутствует в словаре. "
                            f"Вероятная замена: «{best}» (уверенность {int(top1_prob * 100)}%)."
                        ),
                        "suggestions": suggestions,
                        "replacement": best,
                        "rule": (
                            "Noisy Channel (SymSpell + Kneser-Ney LM)"
                            if self.lm is not None else "Noisy Channel (SymSpell + взвеш. Дамерау — Левенштейн)"
                        ),
                        "confidence": top1_prob,
                        "score_gap": score_gap,
                        "source": "ngram" if self.lm is not None else "statistical",
                        "candidates_meta": ranked_meta,
                    })

            # 2. Морфологический контур (согласование, управление, -тся/-ться)
            if enable_morphology:
                morph_findings = self.morph_checker.check_sentence(tokens)
                for mf in morph_findings:
                    span = (mf["start"], mf["end"])
                    if span not in seen_spans:
                        seen_spans.add(span)
                        all_errors.append(mf)
                        sent_grammar_conflicts += 1
                        sent_confidences.append(mf["confidence"])
                        sent_gaps.append(mf["score_gap"])

            # 3. Расчёт перплексии предложения PP(S) для маршрутизатора
            lm_tokens = [tokens[i].norm for i in word_indices]
            if self.lm is not None and lm_tokens:
                sent_lp, sent_pp = self.lm.sentence_stats(lm_tokens)
            else:
                sent_lp, sent_pp = 0.0, 1.0

            sentence_diagnostics.append({
                "sentence_idx": sent_idx,
                "text": s_text,
                "start": s_start,
                "end": s_end,
                "word_count": len(word_indices),
                "oov_count": sent_oov,
                "grammar_conflicts": sent_grammar_conflicts,
                "min_confidence": round(min(sent_confidences), 4) if sent_confidences else 1.0,
                "min_score_gap": round(min(sent_gaps), 4) if sent_gaps else 10.0,
                "log_prob": sent_lp,
                "perplexity": sent_pp,
            })

        all_errors.sort(key=lambda e: e["start"])
        return {
            "errors": all_errors,
            "sentence_diagnostics": sentence_diagnostics,
        }
