"""Юнит-тесты для математического и алгоритмического ядра лексической коррекции."""

import os
import sys
import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from core.bk_tree import BKTree, myers_levenshtein
from core.dictionary import Lexicon, expand_whitelist_morphology
from core.spell_engine import LexicalSpellChecker
from core.symspell_index import SymSpellIndex
from core.weighted_distance import (
    damerau_levenshtein_osa,
    keyboard_euclidean_distance,
    substitution_cost,
    weighted_damerau_levenshtein,
)
from levenshtein import wagner_fischer_distance


def test_myers_levenshtein_matches_wagner_fischer():
    pairs = [
        ("", ""),
        ("привет", "привет"),
        ("привет", "пирвет"),
        ("молоко", "малако"),
        ("солнце", "сонце"),
        ("информатика", "енфарматека"),
        ("здравствуйте", "здраствуйте"),
        ("абвгд", ""),
        ("", "абвгд"),
    ]
    for a, b in pairs:
        assert myers_levenshtein(a, b) == wagner_fischer_distance(a, b)


def test_weighted_distance_models_keyboard_phonetics_and_transpositions():
    # Транспозиция соседних букв дешевле двух обычных замен
    assert weighted_damerau_levenshtein("пирвет", "привет") < 1.0
    assert damerau_levenshtein_osa("пирвет", "привет") == 1

    # Фонетическая пара 'г'/'к' дешевле далёкой замены 'ж'/'ю'
    assert substitution_cost("к", "г") < substitution_cost("ж", "ю")
    assert weighted_damerau_levenshtein("снек", "снег") < weighted_damerau_levenshtein("снеж", "снег")

    # Соседние клавиши на раскладке ЙЦУКЕН ближе, чем клавиши на разных краях клавиатуры
    assert keyboard_euclidean_distance("а", "п") < keyboard_euclidean_distance("й", "ю")
    assert substitution_cost("а", "п") < substitution_cost("й", "ю")


def test_bktree_and_symspell_equivalence_on_small_lexicon():
    words = [
        "привет", "пришел", "пришёл", "лекция", "лекцию", "тетрадь",
        "солнце", "чувство", "здравствуйте", "молоко", "алгоритм",
        "информатика", "программа", "математика", "система", "сегодня",
    ]
    bk = BKTree().build(words)
    sym = SymSpellIndex(max_distance=2, prefix_length=7).build(words)

    queries = ["пирвет", "пришол", "лекцыю", "тетрать", "сонце", "чуство", "инфарматека", "олгоритм"]
    for q in queries:
        bk_hits = {w for w, _ in bk.search(q, max_distance=2)}
        sym_hits = {w for w, _ in sym.search(q, max_distance=2)}
        assert bk_hits, f"BKTree found nothing for {q}"
        assert bk_hits.issubset(sym_hits), f"SymSpell missed BK hits for {q}: {bk_hits - sym_hits}"


def test_noisy_channel_spell_checker_and_morphology_whitelist():
    vocab = [
        "студент", "пришёл", "пришел", "прикол", "на", "лекцию",
        "вовремя", "забыл", "дома", "свою", "тетрадь", "снег", "снёс",
    ]
    lex = Lexicon(
        words=set(vocab),
        norm_to_forms={
            "студент": ["студент"],
            "пришел": ["пришёл", "пришел"],
            "прикол": ["прикол"],
            "на": ["на"],
            "лекцию": ["лекцию"],
            "вовремя": ["вовремя"],
            "забыл": ["забыл"],
            "дома": ["дома"],
            "свою": ["свою"],
            "тетрадь": ["тетрадь"],
            "снег": ["снег"],
            "снес": ["снёс"],
        },
        frequencies={
            "пришел": 15000,
            "прикол": 1200,
            "лекцию": 3000,
            "тетрадь": 2500,
            "снег": 8000,
        },
        total_tokens=50000,
        vocab_size=12,
    )
    checker = LexicalSpellChecker(lexicon=lex, index_type="symspell")
    text = "Студент пришол на лекцыю вовремя, но забыл дома свою тетрать и диплом по диффеоморфизму."
    errors = checker.check_text(text, user_whitelist={"диффеоморфизм"})

    words_found = [e["word"] for e in errors]
    assert "пришол" in words_found
    assert "лекцыю" in words_found
    assert "тетрать" in words_found
    # Защищённый термин в другом падеже не должен считаться ошибкой (если установлен pymorphy3)
    expanded = expand_whitelist_morphology({"диффеоморфизм"})
    if "диффеоморфизму" in expanded:
        assert "диффеоморфизму" not in words_found

    by_word = {e["word"]: e for e in errors}
    assert by_word["пришол"]["replacement"].lower() in {"пришёл", "пришел"}
    assert by_word["лекцыю"]["replacement"] == "лекцию"
    assert by_word["тетрать"]["replacement"] == "тетрадь"


def test_weighted_hushing_and_short_word_penalty_and_cache(tmp_path):
    # "пришол" ближе к "пришел", чем к "пришло" (транспозиция 0.45 vs ш+о->е 0.25)
    assert weighted_damerau_levenshtein("пришол", "пришел") < weighted_damerau_levenshtein("пришол", "пришло")
    # Короткое слово "снек" не должно дешево сваливаться в "не"
    assert weighted_damerau_levenshtein("снек", "снег") < weighted_damerau_levenshtein("снек", "не")

    sym = SymSpellIndex(max_distance=2, prefix_length=7).build(["пришёл", "пришел", "снег", "тетрадь"])
    cache_file = tmp_path / "sym_test.pkl"
    sym.save_cache(str(cache_file))
    loaded = SymSpellIndex.load_cache(str(cache_file))
    hits = {w for w, _ in loaded.search("снек", max_distance=2)}
    assert "снег" in hits

