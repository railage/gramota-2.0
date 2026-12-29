"""Статистическая N-граммная языковая модель (биграммы и триграммы) со сглаживанием Кнезера — Нея.

Реализует:
- упаковку ID токенов в 63-битные целые числа для экономии ОЗУ на 8 ГБ ноутбуке;
- автоматическую оценку параметров дисконтирования D_2, D_3 по формуле Нея: D = n1 / (n1 + 2*n2);
- интерполированное сглаживание Кнезера — Нея для P(w_i | w_{i-2}, w_{i-1});
- расчёт лог-вероятности предложения и перплексии PP(S) для контекстного ранжирования и маршрутизатора.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import os
import pickle
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .dictionary import normalize_yo

UNK_ID = 0
BOS_ID = 1
EOS_ID = 2

_BITS = 21
_MASK = (1 << _BITS) - 1

TOKEN_RE = re.compile(r"[а-яёa-z0-9]+(?:-[а-яёa-z0-9]+)*", re.IGNORECASE)


def _pack2(a: int, b: int) -> int:
    return (a << _BITS) | b


def _pack3(a: int, b: int, c: int) -> int:
    return (a << (2 * _BITS)) | (b << _BITS) | c


def tokenize_for_lm(text: str) -> List[str]:
    """Токенизация текста для языковой модели (нижний регистр, нормализация ё->е)."""
    return [normalize_yo(m.group(0)) for m in TOKEN_RE.finditer(text)]


class KneserNeyLM:
    """Триграммная языковая модель с интерполированным сглаживанием Кнезера — Нея."""

    def __init__(self, min_unigram_freq: int = 1, min_trigram_freq: int = 1) -> None:
        self.min_unigram_freq = min_unigram_freq
        self.min_trigram_freq = min_trigram_freq

        self.token_to_id: Dict[str, int] = {"<UNK>": UNK_ID, "<BOS>": BOS_ID, "<EOS>": EOS_ID}
        self.id_to_token: List[str] = ["<UNK>", "<BOS>", "<EOS>"]

        self.uni_counts: Dict[int, int] = {}
        self.bi_counts: Dict[int, int] = {}
        self.tri_counts: Dict[int, int] = {}

        # Статистики для сглаживания Кнезера — Нея
        self.cont_left: Dict[int, int] = {}          # N_{1+}(*, w)
        self.total_bigram_types: int = 1              # sum_w N_{1+}(*, w)
        self.bi_right_distinct: Dict[int, int] = {}  # N_{1+}(u, *)
        self.tri_right_distinct: Dict[int, int] = {} # N_{1+}(u, v, *)

        self.d2: float = 0.75
        self.d3: float = 0.75
        self.total_tokens: int = 0
        self.sentences_count: int = 0

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def _get_or_add_id(self, tok: str) -> int:
        tid = self.token_to_id.get(tok)
        if tid is None:
            tid = len(self.id_to_token)
            self.token_to_id[tok] = tid
            self.id_to_token.append(tok)
        return tid

    def _id(self, tok: str) -> int:
        return self.token_to_id.get(normalize_yo(tok), UNK_ID)

    @staticmethod
    def _estimate_discount(counts: Iterable[int], default: float = 0.75) -> float:
        n1 = 0
        n2 = 0
        for c in counts:
            if c == 1:
                n1 += 1
            elif c == 2:
                n2 += 1
        if n1 == 0 and n2 == 0:
            return default
        d = n1 / (n1 + 2.0 * n2) if (n1 + 2 * n2) > 0 else default
        return min(0.95, max(0.1, d))

    def train(self, sentences: Iterable[Sequence[str]]) -> "KneserNeyLM":
        """Обучает модель на последовательности предложений (списков токенов)."""
        # Первый проход: фильтрация редких униграмм при необходимости
        raw_sentences: List[List[str]] = []
        raw_uni: Counter = Counter()
        for sent in sentences:
            tokens = [normalize_yo(t) for t in sent if t]
            if not tokens:
                continue
            raw_sentences.append(tokens)
            raw_uni.update(tokens)

        self.sentences_count = len(raw_sentences)
        if self.min_unigram_freq > 1:
            for tok, cnt in raw_uni.items():
                if cnt >= self.min_unigram_freq:
                    self._get_or_add_id(tok)
        else:
            for tok in raw_uni:
                self._get_or_add_id(tok)

        uni: Dict[int, int] = defaultdict(int)
        bi: Dict[int, int] = defaultdict(int)
        tri: Dict[int, int] = defaultdict(int)

        total_toks = 0
        for tokens in raw_sentences:
            seq = [BOS_ID, BOS_ID] + [self.token_to_id.get(t, UNK_ID) for t in tokens] + [EOS_ID]
            total_toks += len(tokens)
            for idx in range(1, len(seq)):
                w = seq[idx]
                u = seq[idx - 1]
                uni[u] += 1
                bi[_pack2(u, w)] += 1
                if idx >= 2:
                    uu = seq[idx - 2]
                    tri[_pack3(uu, u, w)] += 1
            uni[EOS_ID] += 1

        if self.min_trigram_freq > 1:
            tri = {k: v for k, v in tri.items() if v >= self.min_trigram_freq}

        self.uni_counts = dict(uni)
        self.bi_counts = dict(bi)
        self.tri_counts = dict(tri)
        self.total_tokens = max(1, total_toks)

        # Оценка дисконтов Нея по статистике частот 1 и 2
        self.d2 = self._estimate_discount(self.bi_counts.values())
        self.d3 = self._estimate_discount(self.tri_counts.values())

        # Вычисление continuation counts для сглаживания Кнезера — Нея
        cont_left: Dict[int, int] = defaultdict(int)
        bi_right: Dict[int, int] = defaultdict(int)
        for packed2 in self.bi_counts:
            u = (packed2 >> _BITS) & _MASK
            w = packed2 & _MASK
            bi_right[u] += 1
            cont_left[w] += 1

        tri_right: Dict[int, int] = defaultdict(int)
        for packed3 in self.tri_counts:
            uv = packed3 >> _BITS
            tri_right[uv] += 1

        self.cont_left = dict(cont_left)
        self.bi_right_distinct = dict(bi_right)
        self.tri_right_distinct = dict(tri_right)
        self.total_bigram_types = max(1, sum(self.cont_left.values()))
        return self

    def prob_continuation(self, w_id: int) -> float:
        """Вероятность продолжения P_cont(w) с защитой от нуля для <UNK>."""
        c_left = self.cont_left.get(w_id, 0)
        # Небольшое сглаживание по словарю, чтобы неизвестные слова не давали log(0)
        return (c_left + 0.05) / (self.total_bigram_types + 0.05 * max(1, self.vocab_size))

    def prob_bigram(self, u_id: int, w_id: int) -> float:
        """Интерполированная вероятность Кнезера — Нея P_KN(w | u)."""
        c_u = self.uni_counts.get(u_id, 0)
        if c_u == 0:
            return self.prob_continuation(w_id)

        c_uw = self.bi_counts.get(_pack2(u_id, w_id), 0)
        n1_plus = self.bi_right_distinct.get(u_id, 0)

        first_term = max(c_uw - self.d2, 0.0) / c_u
        backoff_weight = (self.d2 * n1_plus) / c_u
        return first_term + backoff_weight * self.prob_continuation(w_id)

    def prob_trigram(self, uu_id: int, u_id: int, w_id: int) -> float:
        """Интерполированная вероятность Кнезера — Нея P_KN(w | uu, u)."""
        packed_uv = _pack2(uu_id, u_id)
        c_uv = self.bi_counts.get(packed_uv, 0)
        p_bi = self.prob_bigram(u_id, w_id)
        if c_uv == 0:
            return p_bi

        c_uvw = self.tri_counts.get(_pack3(uu_id, u_id, w_id), 0)
        n1_plus = self.tri_right_distinct.get(packed_uv, 0)

        first_term = max(c_uvw - self.d3, 0.0) / c_uv
        backoff_weight = (self.d3 * n1_plus) / c_uv
        return first_term + backoff_weight * p_bi

    def log_prob_word(self, w: str, left2: Optional[str] = None, left1: Optional[str] = None) -> float:
        w_id = self._id(w)
        u_id = BOS_ID if left1 is None else self._id(left1)
        uu_id = BOS_ID if left2 is None else self._id(left2)
        p = self.prob_trigram(uu_id, u_id, w_id)
        return math.log(max(p, 1e-12))

    def sentence_stats(self, tokens: Sequence[str]) -> Tuple[float, float]:
        """Возвращает (log_prob, perplexity) для последовательности токенов предложения."""
        if not tokens:
            return 0.0, 1.0
        ids = [BOS_ID, BOS_ID] + [self._id(t) for t in tokens] + [EOS_ID]
        log_p_sum = 0.0
        count = 0
        for idx in range(2, len(ids)):
            p = self.prob_trigram(ids[idx - 2], ids[idx - 1], ids[idx])
            log_p_sum += math.log(max(p, 1e-12))
            count += 1
        avg_neg_log_p = -log_p_sum / max(1, count)
        perplexity = math.exp(min(30.0, avg_neg_log_p))
        return round(log_p_sum, 4), round(perplexity, 2)

    def local_context_score(
        self,
        candidate: str,
        left2: Optional[str],
        left1: Optional[str],
        right1: Optional[str],
        right2: Optional[str],
    ) -> float:
        """Двусторонний контекстный скор log P(w|left) + log P(right1|left1,w) + log P(right2|w,right1)."""
        score = self.log_prob_word(candidate, left2=left2, left1=left1)
        if right1 is not None:
            score += self.log_prob_word(right1, left2=left1, left1=candidate)
        if right2 is not None and right1 is not None:
            score += self.log_prob_word(right2, left2=candidate, left1=right1)
        return score

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str) -> "KneserNeyLM":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls()
        obj.__dict__.update(state)
        return obj
