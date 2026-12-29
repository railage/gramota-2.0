"""Загрузка лексикографической базы, частотного словаря и морфологическое расширение."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DICT_PATH = os.path.join(BACKEND_DIR, "russian_words.txt")
DEFAULT_FREQ_PATH = os.path.join(BACKEND_DIR, "word_frequency.tsv")

# Псевдослова / частые просторечные ошибки, которые не должны считаться нормой
INVALID_WORDS: Set[str] = {
    "сонце", "серце", "чуство", "здраствуй", "здраствуйте", "празник",
    "лесница", "извесный", "чесный", "грусный", "радосный", "позний",
    "пришол", "ушол", "нашол", "пошол", "вышол", "зашол",
    "лекцыю", "тетрать", "абстрактцыю", "информацыя",
    "пагода", "пагоде", "пагоду", "пагодой", "пагоды", "пагодам", "пагодах",
}


def normalize_yo(word: str) -> str:
    return word.lower().replace("ё", "е")


@dataclass
class Lexicon:
    """Хранилище словаря, частот и сглаженных априорных лог-вероятностей P(w)."""

    words: Set[str]                 # оригинальные слова (нижний регистр, с ё)
    norm_to_forms: Dict[str, List[str]]  # ё->е -> список оригинальных форм
    frequencies: Dict[str, int]     # ё->е -> частота в корпусе
    total_tokens: int
    vocab_size: int
    alpha: float = 0.5              # параметр сглаживания Лидстоуна (Джеффриса)

    def contains(self, word: str) -> bool:
        w = word.lower()
        return w in self.words or normalize_yo(w) in self.norm_to_forms

    def log_prior(self, word: str) -> float:
        """Возвращает log P(w) со сглаживанием Лидстоуна."""
        w_norm = normalize_yo(word)
        freq = self.frequencies.get(w_norm, 0)
        denom = self.total_tokens + self.alpha * max(1, self.vocab_size)
        return math.log((freq + self.alpha) / denom)

    def canonical_form(self, word_norm: str) -> str:
        """Возвращает предпочтительную словарную форму (приоритет формам с 'ё' и большей частотой)."""
        forms = self.norm_to_forms.get(word_norm)
        if not forms:
            return word_norm
        if len(forms) == 1:
            return forms[0]
        # Если среди форм есть вариант с 'ё', отдаём предпочтение ему
        yo_forms = [f for f in forms if "ё" in f]
        return yo_forms[0] if yo_forms else forms[0]


def load_lexicon(
    dict_path: str = DEFAULT_DICT_PATH,
    freq_path: str = DEFAULT_FREQ_PATH,
    include_latin: bool = False,
) -> Lexicon:
    """Загружает словарь словоформ и частотный словарь в структуру Lexicon."""
    frequencies: Dict[str, int] = {}
    total_tokens = 0

    if os.path.exists(freq_path):
        with open(freq_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                w_norm = normalize_yo(parts[0].strip())
                if not w_norm or w_norm in INVALID_WORDS:
                    continue
                try:
                    freq = int(parts[1])
                except ValueError:
                    continue
                if w_norm not in frequencies or freq > frequencies[w_norm]:
                    frequencies[w_norm] = freq
                total_tokens += freq

    words: Set[str] = set()
    norm_to_forms: Dict[str, List[str]] = {}

    if os.path.exists(dict_path):
        with open(dict_path, "r", encoding="utf-8") as f:
            for line in f:
                w = line.strip().lower()
                if not w or w in INVALID_WORDS:
                    continue
                w_norm = normalize_yo(w)
                if w_norm in INVALID_WORDS:
                    continue
                if not include_latin and not any("а" <= ch <= "я" or ch == "ё" for ch in w):
                    continue
                words.add(w)
                bucket = norm_to_forms.setdefault(w_norm, [])
                if w not in bucket:
                    bucket.append(w)

    # Гарантируем, что высокочастотные слова из частотника также есть в словаре
    for w_norm, freq in frequencies.items():
        if w_norm not in norm_to_forms and freq >= 10 and w_norm not in INVALID_WORDS:
            if include_latin or any("а" <= ch <= "я" or ch == "ё" for ch in w_norm):
                words.add(w_norm)
                norm_to_forms[w_norm] = [w_norm]

    if total_tokens == 0:
        total_tokens = max(1, len(norm_to_forms))

    return Lexicon(
        words=words,
        norm_to_forms=norm_to_forms,
        frequencies=frequencies,
        total_tokens=total_tokens,
        vocab_size=len(norm_to_forms),
    )


_MORPH_ANALYZER = None


def get_morph_analyzer():
    """Ленивая загрузка морфологического анализатора pymorphy3."""
    global _MORPH_ANALYZER
    if _MORPH_ANALYZER is None:
        try:
            import pymorphy3
            _MORPH_ANALYZER = pymorphy3.MorphAnalyzer()
        except Exception:
            _MORPH_ANALYZER = False
    return _MORPH_ANALYZER if _MORPH_ANALYZER is not False else None


def expand_whitelist_morphology(terms: Iterable[str]) -> Set[str]:
    """Расширяет пользовательский словарь терминов на все падежные/числовые словоформы."""
    expanded: Set[str] = set()
    morph = get_morph_analyzer()

    for raw in terms:
        term = raw.strip().lower()
        if not term:
            continue
        expanded.add(term)
        expanded.add(normalize_yo(term))

        if morph is not None and any("а" <= ch <= "я" or ch == "ё" for ch in term):
            parses = morph.parse(term)
            if parses:
                for form in parses[0].lexeme:
                    w = form.word.lower()
                    expanded.add(w)
                    expanded.add(normalize_yo(w))

    return expanded
