"""Реализация метрического BK-дерева (Burkhard-Keller Tree) для поиска кандидатов.

Использует истинное расстояние Левенштейна (удовлетворяет неравенству треугольника),
с битово-параллельным алгоритмом Майерса для ускорения вычисления расстояния,
а затем ранжирует найденные кандидаты по модели зашумлённого канала.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


def myers_levenshtein(s1: str, s2: str) -> int:
    """Точное расстояние Левенштейна через битово-параллельный алгоритм Майерса.

    Удовлетворяет аксиомам метрики (включая неравенство треугольника),
    что гарантирует корректность отсечения ветвей в BK-дереве.
    """
    if s1 == s2:
        return 0
    m, n = len(s1), len(s2)
    if m == 0:
        return n
    if n == 0:
        return m
    if m < n:
        s1, s2 = s2, s1
        m, n = n, m

    # Битовые маски позиций символов для строки s1 (pattern)
    peq: Dict[str, int] = {}
    for i, ch in enumerate(s1):
        peq[ch] = peq.get(ch, 0) | (1 << i)

    mask = (1 << m) - 1
    pv = mask
    mv = 0
    score = m
    high_bit = 1 << (m - 1)

    for ch in s2:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh

        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1

        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv

    return score


@dataclass(slots=True)
class BKNode:
    word: str
    children: Dict[int, "BKNode"] = field(default_factory=dict)


class BKTree:
    """Метрическое дерево Буркхарда — Келлера."""

    def __init__(self) -> None:
        self.root: Optional[BKNode] = None
        self.size: int = 0

    def add(self, word: str) -> None:
        if self.root is None:
            self.root = BKNode(word=word)
            self.size = 1
            return

        node = self.root
        while True:
            dist = myers_levenshtein(word, node.word)
            if dist == 0:
                return
            child = node.children.get(dist)
            if child is None:
                node.children[dist] = BKNode(word=word)
                self.size += 1
                return
            node = child

    def build(self, words) -> "BKTree":
        for w in words:
            self.add(w)
        return self

    def search(self, query: str, max_distance: int = 2) -> List[Tuple[str, int]]:
        """Ищет все слова в дереве на расстоянии Левенштейна <= max_distance."""
        if self.root is None:
            return []

        results: List[Tuple[str, int]] = []
        stack: List[BKNode] = [self.root]

        while stack:
            node = stack.pop()
            dist = myers_levenshtein(query, node.word)
            if dist <= max_distance:
                results.append((node.word, dist))

            low = dist - max_distance
            high = dist + max_distance
            for edge_dist, child in node.children.items():
                if low <= edge_dist <= high:
                    stack.append(child)

        return results
