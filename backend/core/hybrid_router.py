"""Адаптивный гибридный маршрутизатор коррекции текста (главный научный модуль ВКР).

Определяет оптимальный вычислительный маршрут для каждого предложения S:
- быстрый статистический контур (SymSpell + N-граммы Кнезера — Нея + pymorphy3);
- либо дообогащение через локальную LLM (Ollama) с последующей Myers Diff-валидацией.

Математический критерий маршрутизации R(S):
    R(S) = w_oov * N_low_conf_oov(S)
         + w_gap * max(0, gap_ref - min_score_gap(S))
         + w_pp  * max(0, ln PP(S) - ln PP_ref)
         + w_grm * grammar_conflicts(S)
         + w_syn * syntax_complexity(S)

Предложение передаётся в LLM тогда и только тогда, когда R(S) >= tau_route.
Варьирование порога tau_route позволяет строить Парето-фронт «качество F0.5 — задержка».
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Dict, List, Literal, Optional, Set, Tuple

from .dictionary import expand_whitelist_morphology
from .diff_guardrails import extract_validated_diff_edits
from .ollama_client import OllamaCorrector
from .sage_client import SAGE_MODEL_ALIAS, SAGE_MODEL_ID, SageCorrector
from .statistical_pipeline import StatisticalPipeline

CLAUSE_MARKERS_RE = re.compile(
    r"\b(?:который|которая|которое|которые|чтобы|потому|поскольку|если|хотя|когда|"
    r"однако|наверное|вероятно|к сожалению|пожалуйста|во-первых|во-вторых)\b",
    re.IGNORECASE,
)

ModeType = Literal["fast", "stats", "llm", "hybrid"]


@dataclass
class RouterConfig:
    """Параметры математической модели маршрутизатора."""

    tau_route: float = 0.75         # порог срабатывания LLM в гибридном режиме
    conf_threshold: float = 0.78    # порог уверенности лексического кандидата
    gap_ref: float = 2.0            # референсный отрыв топ-1 от топ-2
    log_pp_ref: float = 9.0         # референсный ln(Perplexity) предложения
    w_oov: float = 1.2
    w_gap: float = 0.55
    w_pp: float = 0.45
    w_grammar: float = 0.55
    w_syntax: float = 0.85
    max_drift_ratio: float = 0.25


def compute_routing_score(
    sent_diag: Dict,
    sent_errors: List[Dict],
    cfg: RouterConfig,
) -> Tuple[float, List[str]]:
    """Вычисляет критерий неопределённости R(S) и перечень причин маршрутизации."""
    reasons: List[str] = []
    score = 0.0

    low_conf_oov = sum(
        1 for e in sent_errors
        if e.get("type") == "spelling" and (e.get("confidence", 1.0) < cfg.conf_threshold)
    )
    if low_conf_oov > 0:
        score += cfg.w_oov * low_conf_oov
        reasons.append(f"неуверенная_опечатка({low_conf_oov})")

    min_gap = sent_diag.get("min_score_gap", 10.0)
    if sent_errors and min_gap < cfg.gap_ref:
        gap_term = cfg.w_gap * (cfg.gap_ref - min_gap)
        score += gap_term
        reasons.append(f"малый_отрыв_кандидатов({min_gap:.2f})")

    pp = max(1.0, float(sent_diag.get("perplexity", 1.0)))
    log_pp = math.log(pp)
    if log_pp > cfg.log_pp_ref and sent_diag.get("word_count", 0) >= 3:
        pp_term = cfg.w_pp * (log_pp - cfg.log_pp_ref)
        score += pp_term
        reasons.append(f"высокая_перплексия(PP={pp:.0f})")

    grm_cnt = int(sent_diag.get("grammar_conflicts", 0))
    if grm_cnt > 0:
        score += cfg.w_grammar * grm_cnt
        reasons.append(f"морф_конфликт({grm_cnt})")

    # Признак потенциального пропуска запятых / сложного синтаксиса
    s_text = sent_diag.get("text", "")
    word_count = int(sent_diag.get("word_count", 0))
    has_clause_marker = bool(CLAUSE_MARKERS_RE.search(s_text))
    has_comma = "," in s_text
    if has_clause_marker and not has_comma and word_count >= 5:
        score += cfg.w_syntax
        reasons.append("возможный_пропуск_запятой")
    elif word_count >= 12 and not has_comma:
        score += cfg.w_syntax * 0.8
        reasons.append("длинное_предложение_без_запятых")

    return round(score, 4), reasons


def _overlaps(a: Dict, b: Dict) -> bool:
    return not (a["end"] <= b["start"] or b["end"] <= a["start"])


def _merge_errors(stat_errors: List[Dict], llm_errors: List[Dict]) -> List[Dict]:
    """Объединяет правки статистического контура и Diff-валидированные правки LLM."""
    merged = list(stat_errors)
    for le in llm_errors:
        overlapping = [se for se in merged if _overlaps(se, le)]
        if not overlapping:
            # Если статистический контур уже обработал предложение, не позволяем LLM добавлять
            # сомнительные spelling-замены поверх словарных слов с низким доверием — оставляем грамматику и пунктуацию,
            # либо высоковероятные замены
            merged.append(le)
            continue

        # Статистический контур SymSpell + Noisy Channel (даже с conf >= 0.65) значительно точнее 1.5B LLM
        # на опечатках вне словаря, поэтому заменяем только при совсем низкой уверенности (< 0.65)
        if all(se.get("confidence", 1.0) < 0.65 for se in overlapping):
            merged = [se for se in merged if se not in overlapping]
            merged.append(le)

    merged.sort(key=lambda e: e["start"])
    return merged


class HybridCorrectionEngine:
    """Координатор 4 режимов работы платформы Gramota 2.0."""

    def __init__(
        self,
        stats_pipeline: StatisticalPipeline,
        ollama_client: Optional[OllamaCorrector] = None,
        router_config: Optional[RouterConfig] = None,
        sage_client: Optional[SageCorrector] = None,
    ) -> None:
        self.stats = stats_pipeline
        self.ollama = ollama_client or OllamaCorrector()
        self.sage = sage_client
        self.cfg = router_config or RouterConfig()

    def _resolve_neural_backend(self, requested_model: Optional[str]):
        if requested_model in (SAGE_MODEL_ALIAS, SAGE_MODEL_ID) and self.sage is not None:
            return self.sage, SAGE_MODEL_ALIAS
        return self.ollama, requested_model or self.ollama.model

    def process(
        self,
        text: str,
        mode: ModeType = "hybrid",
        user_whitelist: Optional[Set[str]] = None,
        ollama_model: Optional[str] = None,
        tau_route: Optional[float] = None,
        enable_morphology: bool = True,
    ) -> Dict:
        """Выполняет коррекцию текста в одном из 4 режимов: fast / stats / llm / hybrid."""
        final_event = None
        for ev in self.process_stream(
            text=text,
            mode=mode,
            user_whitelist=user_whitelist,
            ollama_model=ollama_model,
            tau_route=tau_route,
            enable_morphology=enable_morphology,
        ):
            if ev["event"] == "done":
                final_event = ev
        assert final_event is not None
        return final_event

    def process_stream(
        self,
        text: str,
        mode: ModeType = "hybrid",
        user_whitelist: Optional[Set[str]] = None,
        ollama_model: Optional[str] = None,
        tau_route: Optional[float] = None,
        enable_morphology: bool = True,
    ):
        """Двухэтапный потоковый генератор: сначала быстрый/статистический этап, затем LLM-прогресс и итог."""
        raw_wl = set(user_whitelist or set())
        expanded_wl = expand_whitelist_morphology(raw_wl)

        if mode == "fast":
            errors = self.stats.lexical.check_text(text, user_whitelist=raw_wl, top_k=5)
            payload = {
                "event": "done",
                "mode": "fast",
                "algorithm": "Быстрый контур (SymSpell + взвеш. Дамерау — Левенштейн)",
                "errors": errors,
                "sentence_diagnostics": [],
                "routing_summary": {
                    "total_sentences": 0,
                    "routed_to_llm": 0,
                    "ollama_used": False,
                    "ollama_available": None,
                },
            }
            yield payload
            return

        # Этап 1: статистический и морфологический анализ (<100 мс)
        stats_res = self.stats.analyze_text(
            text,
            user_whitelist=raw_wl,
            enable_morphology=(enable_morphology and mode != "llm"),
            top_k=5,
        )
        stat_errors: List[Dict] = [] if mode == "llm" else stats_res["errors"]
        diags: List[Dict] = stats_res["sentence_diagnostics"]

        if mode == "stats":
            yield {
                "event": "done",
                "mode": "stats",
                "algorithm": "Статистический контур (SymSpell + N-граммы Кнезера — Нея + pymorphy3)",
                "errors": stat_errors,
                "sentence_diagnostics": diags,
                "routing_summary": {
                    "total_sentences": len(diags),
                    "routed_to_llm": 0,
                    "ollama_used": False,
                    "ollama_available": None,
                },
            }
            return

        active_tau = self.cfg.tau_route if tau_route is None else tau_route
        routed_diags: List[Dict] = []
        for diag in diags:
            s_start, s_end = diag["start"], diag["end"]
            sent_stat_errs = [e for e in stat_errors if e["start"] >= s_start and e["end"] <= s_end]
            r_score, reasons = compute_routing_score(diag, sent_stat_errs, self.cfg)
            should_route = True if mode == "llm" else (r_score >= active_tau)
            diag["routing_score"] = r_score
            diag["routing_reasons"] = reasons if mode == "hybrid" else ["pure_llm_mode"]
            diag["routed_to_llm"] = should_route
            if should_route:
                routed_diags.append(diag)

        # Отправляем мгновенный промежуточный результат 1-го этапа
        yield {
            "event": "stage1_stats",
            "mode": mode,
            "errors": stat_errors,
            "sentence_diagnostics": diags,
            "routed_count": len(routed_diags),
            "total_sentences": len(diags),
        }

        neural_backend, active_model_name = self._resolve_neural_backend(ollama_model)
        ollama_online = neural_backend.is_available()
        llm_errors_all: List[Dict] = []
        llm_called = 0
        rejected_by_guardrails = 0

        for idx, diag in enumerate(routed_diags, 1):
            if not ollama_online:
                diag["llm_status"] = "ollama_offline"
                continue

            llm_called += 1
            res = neural_backend.correct_sentence(diag["text"], model=active_model_name)
            if not res["ok"]:
                diag["llm_status"] = f"error: {res['error']}"
                yield {
                    "event": "llm_progress",
                    "step": idx,
                    "total_routed": len(routed_diags),
                    "sentence_idx": diag["sentence_idx"],
                    "status": diag["llm_status"],
                    "new_edits": [],
                }
                continue

            diff_res = extract_validated_diff_edits(
                original_sentence=diag["text"],
                llm_raw_response=res["response"],
                sentence_offset=diag["start"],
                expanded_whitelist=expanded_wl,
                max_drift_ratio=self.cfg.max_drift_ratio,
            )
            diag["llm_drift_ratio"] = diff_res["drift_ratio"]
            diag["llm_cached"] = res["cached"]
            if not diff_res["accepted"]:
                rejected_by_guardrails += 1
                diag["llm_status"] = f"rejected: {diff_res['rejected_reason']}"
                new_edits = []
            else:
                diag["llm_status"] = "accepted"
                new_edits = diff_res["edits"]
                llm_errors_all.extend(new_edits)

            yield {
                "event": "llm_progress",
                "step": idx,
                "total_routed": len(routed_diags),
                "sentence_idx": diag["sentence_idx"],
                "status": diag["llm_status"],
                "cached": res["cached"],
                "new_edits": new_edits,
            }

        if mode == "llm":
            final_errors = llm_errors_all
            algo_title = f"Нейросетевой контур ({active_model_name} + Diff-барьер)"
        else:
            final_errors = _merge_errors(stat_errors, llm_errors_all)
            algo_title = (
                f"Гибридный маршрутизатор (SymSpell + Kneser-Ney + pymorphy3 + "
                f"{active_model_name})"
            )

        yield {
            "event": "done",
            "mode": mode,
            "algorithm": algo_title,
            "errors": final_errors,
            "sentence_diagnostics": diags,
            "routing_summary": {
                "total_sentences": len(diags),
                "routed_to_llm": len(routed_diags),
                "llm_called": llm_called,
                "rejected_by_guardrails": rejected_by_guardrails,
                "ollama_available": ollama_online,
                "ollama_used": llm_called > 0,
                "neural_model": active_model_name,
                "tau_route": active_tau,
            },
        }
