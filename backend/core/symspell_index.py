"""Реализация SymSpell (Symmetric Delete Spelling Correction) с оптимизацией памяти.

Вместо хранения 2-символьных удалений для всех 1,5 млн длинных слов целиком,
используется префиксная индексация длины prefix_length (по умолчанию 7):
индекс удалений строится только по уникальным префиксам, что радикально экономит ОЗУ
при сохранении полноты поиска для всех слов на расстоянии редактирования <= max_distance.
"""

from __future__ import annotations

from array import array
from typing import Dict, Iterable, List, Set, Tuple

from .weighted_distance import damerau_levenshtein_osa


def _generate_deletes(word: str, max_distance: int) -> Set[str]:
    """Генерирует все строки, получаемые удалением от 1 до max_distance символов."""
    deletes: Set[str] = set()
    queue: List[str] = [word]
    for _ in range(max_distance):
        next_queue: List[str] = []
        for item in queue:
            if len(item) <= 1:
                continue
            for i in range(len(item)):
                d = item[:i] + item[i + 1:]
                if d not in deletes:
                    deletes.add(d)
                    next_queue.append(d)
        queue = next_queue
        if not queue:
            break
    return deletes


class SymSpellIndex:
    """Быстрый сублинейный индекс SymSpell с префиксным сжатием для русского словаря."""

    def __init__(self, max_distance: int = 2, prefix_length: int = 7) -> None:
        self.max_distance = max_distance
        self.prefix_length = prefix_length
        self.words: List[str] = []
        self.word_set: Set[str] = set()
        # prefix -> array('I', [word_id, ...])
        self.prefix_to_word_ids: Dict[str, array] = {}
        # delete_key -> список уникальных префиксов, из которых получается этот ключ
        self.deletes: Dict[str, List[str]] = {}
        self.indexed_prefixes: Set[str] = set()

    @property
    def size(self) -> int:
        return len(self.words)

    def _prefix(self, word: str) -> str:
        return word[: self.prefix_length] if len(word) > self.prefix_length else word

    def add(self, word: str) -> None:
        if not word or word in self.word_set:
            return
        word_id = len(self.words)
        self.words.append(word)
        self.word_set.add(word)

        pref = self._prefix(word)
        arr = self.prefix_to_word_ids.get(pref)
        if arr is None:
            self.prefix_to_word_ids[pref] = array("I", [word_id])
        else:
            arr.append(word_id)

        if pref not in self.indexed_prefixes:
            self.indexed_prefixes.add(pref)
            # Сохраняем сам префикс как ключ нулевого удаления и его 1..d удаления
            self.deletes.setdefault(pref, []).append(pref)
            for del_str in _generate_deletes(pref, self.max_distance):
                self.deletes.setdefault(del_str, []).append(pref)

    def build(self, words: Iterable[str]) -> "SymSpellIndex":
        for w in words:
            self.add(w)
        return self

    def save_cache(self, path: str) -> None:
        import os
        import pickle
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "max_distance": self.max_distance,
                    "prefix_length": self.prefix_length,
                    "words": self.words,
                    "word_set": self.word_set,
                    "prefix_to_word_ids": self.prefix_to_word_ids,
                    "deletes": self.deletes,
                    "indexed_prefixes": self.indexed_prefixes,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    @classmethod
    def load_cache(cls, path: str) -> "SymSpellIndex":
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(max_distance=data["max_distance"], prefix_length=data["prefix_length"])
        obj.words = data["words"]
        obj.word_set = data["word_set"]
        obj.prefix_to_word_ids = data["prefix_to_word_ids"]
        obj.deletes = data["deletes"]
        obj.indexed_prefixes = data["indexed_prefixes"]
        return obj

    def search(self, query: str, max_distance: int | None = None) -> List[Tuple[str, int]]:
        """Возвращает список (word, damerau_levenshtein_distance) в пределах max_distance."""
        d_max = self.max_distance if max_distance is None else min(max_distance, self.max_distance)
        q_len = len(query)
        if q_len == 0:
            return []

        q_pref = self._prefix(query)
        query_keys = {q_pref}
        if d_max > 0:
            query_keys.update(_generate_deletes(q_pref, d_max))

        candidate_prefixes: Set[str] = set()
        for key in query_keys:
            prefs = self.deletes.get(key)
            if prefs:
                candidate_prefixes.update(prefs)

        results: List[Tuple[str, int]] = []
        min_len = max(1, q_len - d_max)
        max_len = q_len + d_max

        for pref in candidate_prefixes:
            word_ids = self.prefix_to_word_ids.get(pref)
            if not word_ids:
                continue
            for wid in word_ids:
                cand = self.words[wid]
                c_len = len(cand)
                if c_len < min_len or c_len > max_len:
                    continue
                dist = damerau_levenshtein_osa(query, cand)
                if dist <= d_max:
                    results.append((cand, dist))

        return results
