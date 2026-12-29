"""Юнит-тесты для N-граммной модели Кнезера — Нея и морфологического анализатора."""

import os
import sys
import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from core.dictionary import Lexicon
from core.morphology import MorphologyChecker, split_sentences_and_tokens
from core.ngram_lm import KneserNeyLM, tokenize_for_lm
from core.spell_engine import LexicalSpellChecker
from core.statistical_pipeline import StatisticalPipeline
from core.symspell_index import SymSpellIndex


def _build_toy_lm() -> KneserNeyLM:
    corpus = [
        "студент пришел на лекцию вовремя",
        "студент пришел в университет утром",
        "студент хочет научиться программировать",
        "система учится исправлять ошибки",
        "красивая девушка читает интересную книгу",
        "синее небо светило над городом",
        "согласно приказу ректора занятия начинаются утром",
        "студент пишет дипломную работу",
        "новая система работает быстро и точно",
        "она хочет надеть теплое пальто",
        "он любит одеть ребенка тепло",
    ] * 5
    sents = [tokenize_for_lm(s) for s in corpus]
    return KneserNeyLM().train(sents)


def test_kneser_ney_perplexity_and_persistence(tmp_path):
    lm = _build_toy_lm()
    _, pp_good = lm.sentence_stats(tokenize_for_lm("студент пришел на лекцию"))
    _, pp_bad = lm.sentence_stats(tokenize_for_lm("лекцию пришел вовремя небо студент"))
    assert pp_good < pp_bad

    model_file = tmp_path / "toy_lm.pkl"
    lm.save(str(model_file))
    loaded = KneserNeyLM.load(str(model_file))
    _, pp_loaded = loaded.sentence_stats(tokenize_for_lm("студент пришел на лекцию"))
    assert pp_loaded == pytest.approx(pp_good)


def test_morphology_tsya_preposition_and_agreement():
    lm = _build_toy_lm()
    morph = MorphologyChecker(lm=lm)

    # 1. -тся / -ться
    bad_text = "Студент хочет научится писать код. Система запускаеться быстро."
    sents = split_sentences_and_tokens(bad_text)
    findings = []
    for _, _, _, toks in sents:
        findings.extend(morph.check_sentence(toks))
    by_word = {f["word"]: f["replacement"] for f in findings}
    assert by_word.get("научится") == "научиться"
    assert by_word.get("запускаеться") == "запускается"

    # Нормальный текст не должен давать ложных срабатываний на -тся/-ться
    good_text = "Студент хочет научиться писать код. Система запускается быстро."
    good_findings = []
    for _, _, _, toks in split_sentences_and_tokens(good_text):
        good_findings.extend(morph.check_sentence(toks))
    assert len(good_findings) == 0

    # 2. Предложное управление
    prep_bad = "Согласно приказа ректора пары перенесены."
    prep_findings = []
    for _, _, _, toks in split_sentences_and_tokens(prep_bad):
        prep_findings.extend(morph.check_sentence(toks))
    assert any(f["word"] == "приказа" and f["replacement"] == "приказу" for f in prep_findings)

    prep_good = "Согласно приказу ректора пары перенесены."
    prep_good_findings = []
    for _, _, _, toks in split_sentences_and_tokens(prep_good):
        prep_good_findings.extend(morph.check_sentence(toks))
    assert len(prep_good_findings) == 0

    # 3. Согласование прилагательное + существительное
    agr_bad = "Красивый девушка и синяя небо."
    agr_findings = []
    for _, _, _, toks in split_sentences_and_tokens(agr_bad):
        agr_findings.extend(morph.check_sentence(toks))
    agr_map = {f["word"]: f["replacement"] for f in agr_findings}
    assert agr_map.get("Красивый") == "Красивая"
    assert agr_map.get("синяя") == "Синее" or agr_map.get("синяя") == "синее"


def test_statistical_pipeline_combines_oov_context_and_grammar():
    lm = _build_toy_lm()
    words = [
        "студент", "пришел", "пришёл", "на", "лекцию", "хочет", "научиться", "научится",
        "красивая", "красивый", "девушка", "читает", "книгу", "согласно", "приказу",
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

    text = "Студент пришол на лекцыю и хочет научится. Красивый девушка читает."
    res = pipe.analyze_text(text)
    errors = res["errors"]
    diags = res["sentence_diagnostics"]

    words_err = {e["word"]: e["replacement"] for e in errors}
    assert words_err.get("пришол") in {"пришел", "пришёл"}
    assert words_err.get("лекцыю") == "лекцию"
    assert words_err.get("научится") == "научиться"
    assert words_err.get("Красивый") == "Красивая"
    assert len(diags) == 2
    assert diags[0]["oov_count"] == 2
    assert diags[0]["grammar_conflicts"] == 1
    assert diags[1]["grammar_conflicts"] == 1


def test_style_advisor_repeats_long_sentences_and_cliches():
    from core.style_advisor import analyze_text_style

    sample = (
        "На сегодняшний день система работает стабильно. "
        "Эта система помогает находить повторы и в настоящий момент времени проверяет текст "
        "достаточно быстро даже на обычном офисном ноутбуке без мощной видеокарты и без лишних задержек "
        "при обработке длинных академических или деловых документов большого объёма."
    )
    rep = analyze_text_style(sample)
    kinds = {t["kind"] for t in rep["tips"]}
    assert "repeat" in kinds
    assert "cliche" in kinds
    assert "long_sentence" in kinds
    cliche_reps = {t["snippet"].lower(): t["replacement"] for t in rep["tips"] if t["kind"] == "cliche"}
    assert cliche_reps.get("на сегодняшний день") == "Сейчас"
    assert cliche_reps.get("в настоящий момент времени") == "сейчас"
    assert rep["metrics"]["word_count"] > 30
