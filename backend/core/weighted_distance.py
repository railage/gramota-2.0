"""Взвешенное расстояние Дамерау — Левенштейна и модель зашумлённого канала P(x|w).

Учитывает:
1. Евклидово расстояние между клавишами русской раскладки ЙЦУКЕН.
2. Фонетические замены русского языка (звонкие/глухие согласные, безударные гласные).
3. Транспозиции соседних символов (опечатки быстрого набора).
4. Пропуски/лишние буквы для непроизносимых согласных, удвоений и мягкого знака.
"""

from __future__ import annotations

import math
from typing import Dict, Set, Tuple

# Координаты клавиш стандартной русской раскладки ЙЦУКЕН (с учётом сдвига рядов)
YCUKEN_COORDS: Dict[str, Tuple[float, float]] = {
    # Верхний цифровой/буквенный ряд
    "ё": (0.0, 0.0),
    # Ряд ЙЦУКЕН
    "й": (1.5, 1.0), "ц": (2.5, 1.0), "у": (3.5, 1.0), "к": (4.5, 1.0),
    "е": (5.5, 1.0), "н": (6.5, 1.0), "г": (7.5, 1.0), "ш": (8.5, 1.0),
    "щ": (9.5, 1.0), "з": (10.5, 1.0), "х": (11.5, 1.0), "ъ": (12.5, 1.0),
    # Ряд ФЫВА
    "ф": (1.75, 2.0), "ы": (2.75, 2.0), "в": (3.75, 2.0), "а": (4.75, 2.0),
    "п": (5.75, 2.0), "р": (6.75, 2.0), "о": (7.75, 2.0), "л": (8.75, 2.0),
    "д": (9.75, 2.0), "ж": (10.75, 2.0), "э": (11.75, 2.0),
    # Ряд ЯЧСМ
    "я": (2.25, 3.0), "ч": (3.25, 3.0), "с": (4.25, 3.0), "м": (5.25, 3.0),
    "и": (6.25, 3.0), "т": (7.25, 3.0), "ь": (8.25, 3.0), "б": (9.25, 3.0),
    "ю": (10.25, 3.0),
}

# Фонетические пары (симметричные)
PHONETIC_CONSONANT_PAIRS: Set[Tuple[str, str]] = {
    ("б", "п"), ("п", "б"),
    ("в", "ф"), ("ф", "в"),
    ("г", "к"), ("к", "г"),
    ("д", "т"), ("т", "д"),
    ("ж", "ш"), ("ш", "ж"),
    ("з", "с"), ("с", "з"),
    ("ш", "щ"), ("щ", "ш"),
    ("ч", "щ"), ("щ", "ч"),
    ("г", "х"), ("х", "г"),
}

PHONETIC_VOWEL_PAIRS: Set[Tuple[str, str]] = {
    ("а", "о"), ("о", "а"),
    ("е", "и"), ("и", "е"),
    ("я", "е"), ("е", "я"),
    ("я", "и"), ("и", "я"),
    ("ы", "и"), ("и", "ы"),
    ("у", "ю"), ("ю", "у"),
    ("о", "ё"), ("ё", "о"),
    ("э", "е"), ("е", "э"),
}

SILENT_CANDIDATES: Set[str] = set("лдтвьяъ")


def keyboard_euclidean_distance(c1: str, c2: str) -> float:
    """Евклидово расстояние между двумя символами на раскладке ЙЦУКЕН."""
    p1 = YCUKEN_COORDS.get(c1)
    p2 = YCUKEN_COORDS.get(c2)
    if p1 is None or p2 is None:
        return 10.0
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _build_sub_cost_table() -> Dict[Tuple[str, str], float]:
    """Предвычисляет матрицу стоимостей замен символов c_sub(a, b) ∈ [0, 1]."""
    alphabet = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    table: Dict[Tuple[str, str], float] = {}
    for a in alphabet:
        for b in alphabet:
            if a == b:
                table[(a, b)] = 0.0
                continue
            if {a, b} == {"е", "ё"}:
                table[(a, b)] = 0.05
                continue

            cost = 1.0
            if (a, b) in PHONETIC_CONSONANT_PAIRS:
                cost = min(cost, 0.38)
            elif (a, b) in PHONETIC_VOWEL_PAIRS:
                cost = min(cost, 0.42)

            kb_dist = keyboard_euclidean_distance(a, b)
            if kb_dist <= 1.65:
                # Плавная стоимость соседних клавиш от ~0.42 (сосед слева/справа) до ~0.72 (диагональ)
                kb_cost = 0.25 + 0.28 * kb_dist
                cost = min(cost, round(kb_cost, 3))

            table[(a, b)] = cost
    return table


SUB_COST_TABLE: Dict[Tuple[str, str], float] = _build_sub_cost_table()


def substitution_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return SUB_COST_TABLE.get((a, b), 1.0)


def damerau_levenshtein_osa(s1: str, s2: str) -> int:
    """Невзвешенное ограниченное расстояние Дамерау — Левенштейна (OSA)."""
    m, n = len(s1), len(s2)
    if s1 == s2:
        return 0
    if m == 0:
        return n
    if n == 0:
        return m

    prev2 = None
    prev = list(range(n + 1))
    curr = [0] * (n + 1)

    for i in range(1, m + 1):
        curr[0] = i
        c1 = s1[i - 1]
        for j in range(1, n + 1):
            c2 = s2[j - 1]
            cost = 0 if c1 == c2 else 1
            best = min(
                prev[j] + 1,       # удаление
                curr[j - 1] + 1,   # вставка
                prev[j - 1] + cost # замена
            )
            if i > 1 and j > 1 and c1 == s2[j - 2] and s1[i - 2] == c2:
                transp = prev2[j - 2] + 1
                if transp < best:
                    best = transp
            curr[j] = best
        prev2, prev, curr = prev, curr, [0] * (n + 1)

    return prev[n]


def weighted_damerau_levenshtein(
    typed: str,
    target: str,
    transposition_cost: float = 0.45,
) -> float:
    """Взвешенное расстояние Дамерау — Левенштейна d_W(typed, target).

    Матрица весов отражает модель ошибок набора и орфографии русского языка.
    """
    if typed == target:
        return 0.0
    m, n = len(typed), len(target)
    if m == 0:
        return float(n)
    if n == 0:
        return float(m)

    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        ch = typed[i - 1]
        # Пропуск удвоения или лишняя мягкая/непроизносимая буква обходится чуть дешевле
        del_c = 0.55 if (i > 1 and ch == typed[i - 2]) or ch in ("ь", "ъ") else 1.0
        dp[i][0] = dp[i - 1][0] + del_c

    for j in range(1, n + 1):
        ch = target[j - 1]
        ins_c = 0.55 if (j > 1 and ch == target[j - 2]) or ch in SILENT_CANDIDATES else 1.0
        dp[0][j] = dp[0][j - 1] + ins_c

    # Транспозиции, удвоения и непроизносимые уже учтены; учтём «о» вместо «ё» после шипящих (пришол -> пришел/пришёл)
    for i in range(1, m + 1):
        c1 = typed[i - 1]
        prev_typed = typed[i - 2] if i > 1 else ""
        for j in range(1, n + 1):
            c2 = target[j - 1]

            # Удаление лишнего символа c1 из typed
            del_cost = 0.52 if (i > 1 and c1 == typed[i - 2]) or c1 in ("ь", "ъ") else 0.95
            # Вставка пропущенного символа c2 из target
            ins_cost = 0.52 if (j > 1 and c2 == target[j - 2]) or c2 in SILENT_CANDIDATES else 0.95
            # Взвешенная замена
            sub_cost = substitution_cost(c1, c2)
            # Частая русская ошибка: о/е(ё) после шипящих ж, ш, ч, щ (пришол -> пришёл, жолтый -> жёлтый)
            if c1 == "о" and c2 == "е" and prev_typed in ("ж", "ш", "ч", "щ"):
                sub_cost = min(sub_cost, 0.25)

            best = min(
                dp[i - 1][j] + del_cost,
                dp[i][j - 1] + ins_cost,
                dp[i - 1][j - 1] + sub_cost,
            )

            # Транспозиция соседних букв
            if i > 1 and j > 1 and c1 == target[j - 2] and typed[i - 2] == c2:
                best = min(best, dp[i - 2][j - 2] + transposition_cost)

            dp[i][j] = best

    result = dp[m][n]
    # Штраф за сильное укорочение коротких слов (чтобы 'снек' не превращалось в сверхчастотный предлог 'не')
    if m <= 5 and n <= m - 2:
        result += 0.9 * (m - n - 1)

    return round(result, 4)


def noisy_channel_score(
    typed_norm: str,
    candidate_norm: str,
    log_prior_prob: float,
    beta: float = 6.5,
    prior_weight: float = 0.6,
) -> Tuple[float, float]:
    """Вычисляет оценку модели зашумлённого канала:
    Score(w | x) = -beta * d_W(x, w) + lambda * log P(w)

    Возвращает (total_score, weighted_dist).
    """
    w_dist = weighted_damerau_levenshtein(typed_norm, candidate_norm)
    log_likelihood = -beta * w_dist
    total = log_likelihood + prior_weight * log_prior_prob
    return total, w_dist
