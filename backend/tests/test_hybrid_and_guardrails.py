"""Юнит-тесты для Diff-валидатора, анти-галлюцинационного барьера и гибридного маршрутизатора."""

import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from core.dictionary import Lexicon, expand_whitelist_morphology
from core.diff_guardrails import extract_validated_diff_edits, strip_llm_chatter
from core.hybrid_router import HybridCorrectionEngine, RouterConfig, compute_routing_score
from core.ngram_lm import KneserNeyLM, tokenize_for_lm
from core.spell_engine import LexicalSpellChecker
from core.statistical_pipeline import StatisticalPipeline
from core.symspell_index import SymSpellIndex


class _MockOllama:
    def __init__(self, responses: dict, online: bool = True):
        self.model = "mock-qwen"
        self.responses = responses
        self.online = online
        self.calls = []

    def is_available(self, check_timeout: float = 1.5) -> bool:
        return self.online

    def list_models(self):
        return [self.model] if self.online else []

    def correct_sentence(self, sentence: str, model=None, use_cache: bool = True):
        self.calls.append(sentence)
        return {
            "ok": True,
            "model": model or self.model,
            "cached": False,
            "response": self.responses.get(sentence, sentence),
            "error": None,
        }


def test_strip_llm_chatter_and_diff_extraction():
    orig = "Если пойдет дождь мы останемся дома и почитаем книгу."
    raw = 'Исправленный вариант: "Если пойдёт дождь, мы останемся дома и почитаем книгу."'
    cleaned = strip_llm_chatter(raw, orig)
    assert cleaned == "Если пойдёт дождь, мы останемся дома и почитаем книгу."

    res = extract_validated_diff_edits(orig, raw, sentence_offset=10)
    assert res["accepted"] is True
    edits = res["edits"]
    assert any(e["type"] == "punctuation" and e["replacement"] == "дождь," for e in edits)
    assert all(e["start"] >= 10 for e in edits)


def test_guardrails_block_hallucination_and_protect_terms():
    orig = "Мы применяем диффеоморфизм для анализа гладких многообразий."
    # 1. Галлюцинация / полное переписывание должно блокироваться по drift_ratio
    hallucinated = "В современном мире математики используют совершенно иные подходы для изучения поверхностей."
    res_bad = extract_validated_diff_edits(orig, hallucinated)
    assert res_bad["accepted"] is False
    assert "excessive_drift" in res_bad["rejected_reason"]

    # 2. Несанкционированная замена защищённого термина должна отфильтровываться
    term_sentence = "Применим теорему к диффеоморфизму на гладкой кривой."
    llm_altered_term = "Применим теорему к гомеоморфизму на гладкой кривой."
    wl = expand_whitelist_morphology({"диффеоморфизм"})
    res_term = extract_validated_diff_edits(term_sentence, llm_altered_term, expanded_whitelist=wl)
    assert res_term["accepted"] is True
    assert all(e["word"].lower() != "диффеоморфизму" for e in res_term["edits"])

    # 3. Строгий хирургический барьер блокирует перефразирование, смену регистра и удаление слов,
    #    но сохраняет грамматические согласования и запятые
    noisy_llm_src = "почему дети имеющих заболевания должны сидеть дома и ждать"
    noisy_llm_out = "Почему дети, имеющие заболевания, должны сидеть домашнюю и ждать"
    res_strict = extract_validated_diff_edits(noisy_llm_src, noisy_llm_out, strict_guardrails=True)
    assert res_strict["accepted"] is True
    assert any(e["word"] == "имеющих" and "имеющие" in e["replacement"] and e["type"] == "grammar" for e in res_strict["edits"])
    assert all(e["word"].lower() != "почему" for e in res_strict["edits"])
    assert all(e["word"].lower() != "дома" for e in res_strict["edits"])


def test_hybrid_router_selective_routing_and_merge():
    corpus = [
        "система работает быстро и надежно",
        "студент пишет дипломную работу",
        "если пойдет дождь мы останемся дома",
    ] * 4
    lm = KneserNeyLM().train([tokenize_for_lm(s) for s in corpus])
    words = [
        "система", "работает", "быстро", "и", "надежно",
        "если", "пойдет", "дождь", "мы", "останемся", "дома",
        "пришел", "студент", "на", "лекцию",
    ]
    lex = Lexicon(
        words=set(words),
        norm_to_forms={w: [w] for w in words},
        frequencies={w: 1000 for w in words},
        total_tokens=20000,
        vocab_size=len(words),
    )
    sym = SymSpellIndex(max_distance=2, prefix_length=7).build(lex.norm_to_forms.keys())
    checker = LexicalSpellChecker(lexicon=lex, index_type="symspell", index=sym)
    pipe = StatisticalPipeline(lexical_checker=checker, lm=lm)

    s1 = "Система работает быстро."
    s2 = "Если пойдет дождь мы останемся дома."
    mock_ollama = _MockOllama({
        s2: "Если пойдёт дождь, мы останемся дома.",
    })
    engine = HybridCorrectionEngine(stats_pipeline=pipe, ollama_client=mock_ollama, router_config=RouterConfig(tau_route=0.6))

    text = f"{s1} {s2}"
    res = engine.process(text, mode="hybrid")
    summary = res["routing_summary"]

    assert summary["total_sentences"] == 2
    assert summary["routed_to_llm"] == 1
    assert mock_ollama.calls == [s2]
    assert any(e["source"] == "llm" and e["type"] == "punctuation" for e in res["errors"])


def test_hybrid_graceful_when_ollama_offline():
    lm = KneserNeyLM().train([tokenize_for_lm("студент пришел на лекцию")])
    words = ["студент", "пришел", "на", "лекцию"]
    lex = Lexicon(
        words=set(words),
        norm_to_forms={w: [w] for w in words},
        frequencies={w: 1000 for w in words},
        total_tokens=5000,
        vocab_size=len(words),
    )
    sym = SymSpellIndex(max_distance=2, prefix_length=7).build(lex.norm_to_forms.keys())
    checker = LexicalSpellChecker(lexicon=lex, index_type="symspell", index=sym)
    pipe = StatisticalPipeline(lexical_checker=checker, lm=lm)

    mock_offline = _MockOllama({}, online=False)
    engine = HybridCorrectionEngine(stats_pipeline=pipe, ollama_client=mock_offline)
    res = engine.process("Студент пришол на лекцию.", mode="hybrid")

    assert res["routing_summary"]["ollama_available"] is False
    assert any(e["word"] == "пришол" and e["replacement"] == "пришел" for e in res["errors"])


def test_improvements_acronyms_split_words_and_sage_routing():
    from core.diff_guardrails import extract_validated_diff_edits
    from core.sage_client import SAGE_MODEL_ALIAS

    words = ["лампы", "структурной", "без", "толку", "полтора", "два", "года", "течение"]
    lex = Lexicon(
        words=set(words),
        norm_to_forms={w: [w] for w in words},
        frequencies={w: 1000 for w in words},
        total_tokens=10000,
        vocab_size=len(words),
    )
    sym = SymSpellIndex(max_distance=2, prefix_length=7).build(lex.norm_to_forms.keys())
    checker = LexicalSpellChecker(lexicon=lex, index_type="symspell", index=sym)
    pipe = StatisticalPipeline(lexical_checker=checker, lm=None)

    # Смешанный регистр ДНаТ и научная приставка нано- не должны помечаться как опечатки
    clean_res = pipe.analyze_text("Установлены ДНаТ лампы и покрытия наноструктурной керамики.")
    assert not any(e["word"] in ("ДНаТ", "наноструктурной") for e in clean_res["errors"])

    # Слитное написание «безтолку», норма «полуторами» и предлог времени «в течении двух года»
    err_res = pipe.analyze_text("Он безтолку работал в течении двух года с полуторами листами.")
    err_map = {e["word"]: e["replacement"] for e in err_res["errors"]}
    assert err_map.get("безтолку") == "без толку"
    assert err_map.get("полуторами") == "полутора"
    assert err_map.get("течении") == "течение"

    # Сокращения с точками вроде «г.г.» защищены Diff-барьером от перефразирования LLM
    abbr_res = extract_validated_diff_edits(
        "В 2003-2005 г.г. бюджет вырос.",
        "В 2003-2005 годах бюджет вырос.",
        strict_guardrails=True,
    )
    assert abbr_res["accepted"] is True
    assert abbr_res["edits"] == []

    # Переключение в гибриде на локальную модель SAGE FredT5
    class _StubSage:
        model = SAGE_MODEL_ALIAS
        def is_available(self): return True
        def correct_sentence(self, sentence, model=None, use_cache=True):
            return {
                "ok": True,
                "model": SAGE_MODEL_ALIAS,
                "cached": False,
                "response": sentence.replace("дождь мы", "дождь, мы"),
                "error": None,
            }

    lm = KneserNeyLM().train([tokenize_for_lm("если пойдет дождь мы останемся дома")] * 3)
    pipe_lm = StatisticalPipeline(lexical_checker=checker, lm=lm)
    engine = HybridCorrectionEngine(
        stats_pipeline=pipe_lm,
        ollama_client=_MockOllama({}, online=True),
        sage_client=_StubSage(),
        router_config=RouterConfig(tau_route=0.0),
    )
    hyb = engine.process("Если пойдет дождь мы останемся.", mode="hybrid", ollama_model=SAGE_MODEL_ALIAS)
    assert hyb["routing_summary"]["neural_model"] == SAGE_MODEL_ALIAS
    assert any(e["source"] == "llm" and "дождь," in e["replacement"] for e in hyb["errors"])
