"""Токенный Diff-валидатор (выравнивание последовательностей) и анти-галлюцинационный барьер.

Назначение:
1. Очистка ответа локальной LLM от служебных фраз-обёрток («Вот исправленный текст: ...»).
2. Вычисление оптимального выравнивания токенов (edit script: equal / replace / insert / delete)
   между исходным предложением и ответом LLM с сохранением точных символьных смещений.
3. Анти-галлюцинационные барьеры:
   - отбраковка ответа при превышении порога лексического дрейфа rho_drift (переписывание смысла);
   - морфологическая защита терминов из пользовательского словаря;
   - классификация каждой извлечённой правки (spelling / grammar / punctuation / context).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Set, Tuple

from razdel import tokenize as razdel_tokenize

from .dictionary import get_morph_analyzer, normalize_yo
from .weighted_distance import damerau_levenshtein_osa

PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)
WORD_ONLY_RE = re.compile(r"[А-Яа-яЁёA-Za-z0-9]")


@dataclass
class SpanToken:
    text: str
    start: int
    end: int


def strip_llm_chatter(raw_response: str, original_sentence: str) -> str:
    """Удаляет частые служебные преамбулы и лишние кавычки из ответа компактной LLM."""
    text = raw_response.strip()
    if not text:
        return ""

    # Удаляем префиксы вроде "Исправленный вариант:", "Ответ:", "Вот исправленный текст:"
    text = re.sub(
        r"^(?:исправленн(?:ый|ое)\s+(?:вариант|предложение|текст)|ответ|результат|вывод)\s*[:\-—]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

    # Берём первую непустую строку, если модель дописала пояснение со следующей строки
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        text = lines[0]

    # Снимаем обрамляющие кавычки, если их не было в исходнике
    if len(text) >= 2 and (
        (text[0] == '"' and text[-1] == '"' and not original_sentence.startswith('"'))
        or (text[0] == "«" and text[-1] == "»" and not original_sentence.startswith("«"))
    ):
        text = text[1:-1].strip()

    # Снимаем ошибочно добавленную моделью точку в конце, если в исходном фрагменте её не было
    if original_sentence and original_sentence[-1] not in ".!?;:" and text.endswith("."):
        text = text[:-1].rstrip()

    return text


def _tokenize_with_spans(text: str) -> List[SpanToken]:
    return [SpanToken(text=t.text, start=t.start, end=t.stop) for t in razdel_tokenize(text)]


def align_tokens_dp(
    orig: List[SpanToken],
    corr: List[SpanToken],
) -> List[Tuple[str, int, int, int, int]]:
    """Вычисляет минимальный скрипт редактирования на уровне токенов (DP-выравнивание).

    Возвращает сгруппированные чанки (op, i1, i2, j1, j2), где:
    op ∈ {'equal', 'replace', 'delete', 'insert'}.
    """
    m, n = len(orig), len(corr)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    back = [[""] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = i
        back[i][0] = "D"
    for j in range(1, n + 1):
        dp[0][j] = j
        back[0][j] = "I"

    for i in range(1, m + 1):
        o_txt = orig[i - 1].text
        for j in range(1, n + 1):
            c_txt = corr[j - 1].text
            if o_txt == c_txt:
                dp[i][j] = dp[i - 1][j - 1]
                back[i][j] = "E"
            else:
                # Чуть поощряем замену похожих слов вместо пары delete+insert
                sub_cost = dp[i - 1][j - 1] + 1
                del_cost = dp[i - 1][j] + 1
                ins_cost = dp[i][j - 1] + 1
                if sub_cost <= del_cost and sub_cost <= ins_cost:
                    dp[i][j] = sub_cost
                    back[i][j] = "R"
                elif del_cost <= ins_cost:
                    dp[i][j] = del_cost
                    back[i][j] = "D"
                else:
                    dp[i][j] = ins_cost
                    back[i][j] = "I"

    # Восстановление пути
    raw_ops: List[Tuple[str, int, int, int, int]] = []
    i, j = m, n
    while i > 0 or j > 0:
        step = back[i][j]
        if step in ("E", "R"):
            op = "equal" if step == "E" else "replace"
            raw_ops.append((op, i - 1, i, j - 1, j))
            i -= 1
            j -= 1
        elif step == "D":
            raw_ops.append(("delete", i - 1, i, j, j))
            i -= 1
        else:
            raw_ops.append(("insert", i, i, j - 1, j))
            j -= 1
    raw_ops.reverse()

    # Схлопываем соседние не-equal операции, НЕ смешивая слова и чистую пунктуацию
    grouped: List[Tuple[str, int, int, int, int]] = []
    for op, i1, i2, j1, j2 in raw_ops:
        if op == "equal":
            continue
        cur_is_punct = (
            all(PUNCT_ONLY_RE.match(orig[k].text) for k in range(i1, i2))
            and all(PUNCT_ONLY_RE.match(corr[k].text) for k in range(j1, j2))
        )
        if grouped:
            prev_op, pi1, pi2, pj1, pj2 = grouped[-1]
            prev_is_punct = (
                all(PUNCT_ONLY_RE.match(orig[k].text) for k in range(pi1, pi2))
                and all(PUNCT_ONLY_RE.match(corr[k].text) for k in range(pj1, pj2))
            )
            if pi2 == i1 and pj2 == j1 and prev_is_punct == cur_is_punct:
                grouped[-1] = ("replace", pi1, i2, pj1, j2)
                continue
        grouped.append((op, i1, i2, j1, j2))
    return grouped


def _classify_edit(orig_slice: str, corr_slice: str) -> Tuple[str, str]:
    """Классифицирует правку: punctuation / capitalization / grammar / spelling / context."""
    o_has_word = bool(WORD_ONLY_RE.search(orig_slice))
    c_has_word = bool(WORD_ONLY_RE.search(corr_slice))

    if not o_has_word and not c_has_word:
        return "punctuation", "Пунктуация (LLM + Diff-контроль)"

    # Если добавился/удалился только знак препинания у слова (например, "программировать" -> "программировать,")
    o_clean = re.sub(r"[^\wа-яёА-ЯЁ-]", "", orig_slice)
    c_clean = re.sub(r"[^\wа-яёА-ЯЁ-]", "", corr_slice)
    if o_clean == c_clean and orig_slice != corr_slice:
        return "punctuation", "Пунктуация (LLM + Diff-контроль)"

    # Только изменение регистра (например, "почему" -> "Почему", "тулы" -> "Тулы")
    if o_clean.lower() == c_clean.lower() and orig_slice != corr_slice:
        return "capitalization", "Регистр символов (LLM + Diff-контроль)"

    # Если лемма совпадает (например, "приказа" -> "приказу", "сложный" -> "сложную") -> грамматика
    morph = get_morph_analyzer()
    if morph is not None and o_clean and c_clean and " " not in o_clean and " " not in c_clean:
        p_o = morph.parse(o_clean.lower())
        p_c = morph.parse(c_clean.lower())
        if p_o and p_c:
            lemmas_o = {p.normal_form for p in p_o[:3]}
            lemmas_c = {p.normal_form for p in p_c[:3]}
            if lemmas_o & lemmas_c:
                return "grammar", "Грамматика и согласование (LLM + Diff-контроль)"

        if damerau_levenshtein_osa(normalize_yo(o_clean.lower()), normalize_yo(c_clean.lower())) <= 2:
            return "spelling", "Орфография (LLM + Diff-контроль)"

    return "context", "Контекстная / синтаксическая правка (LLM + Diff-контроль)"


def extract_validated_diff_edits(
    original_sentence: str,
    llm_raw_response: str,
    sentence_offset: int = 0,
    expanded_whitelist: Optional[Set[str]] = None,
    max_drift_ratio: float = 0.25,
    strict_guardrails: bool = True,
) -> Dict:
    """Извлекает безопасные точечные правки из ответа LLM с проверкой на галлюцинации.

    При strict_guardrails=True (по умолчанию для компактных моделей 1.5B-3B) дополнительно
    блокируются: перефразирования (context с разными леммами), удаления слов, смены
    регистра, правки пунктуации в конце предложения (; -> .) и многословные перестановки.
    """
    wl = expanded_whitelist or set()
    cleaned = strip_llm_chatter(llm_raw_response, original_sentence)
    if not cleaned:
        return {
            "accepted": False,
            "rejected_reason": "empty_response",
            "drift_ratio": 1.0,
            "cleaned_response": "",
            "edits": [],
        }

    if cleaned == original_sentence:
        return {
            "accepted": True,
            "rejected_reason": None,
            "drift_ratio": 0.0,
            "cleaned_response": cleaned,
            "edits": [],
        }

    # 1. Контроль символьного дрейфа (защита от перефразирования и обрыва текста)
    char_dist = damerau_levenshtein_osa(original_sentence.lower(), cleaned.lower())
    drift_ratio = round(char_dist / max(1, len(original_sentence)), 4)
    if drift_ratio > max_drift_ratio:
        return {
            "accepted": False,
            "rejected_reason": f"excessive_drift ({drift_ratio:.2f} > {max_drift_ratio})",
            "drift_ratio": drift_ratio,
            "cleaned_response": cleaned,
            "edits": [],
        }

    orig_tokens = _tokenize_with_spans(original_sentence)
    corr_tokens = _tokenize_with_spans(cleaned)
    if abs(len(corr_tokens) - len(orig_tokens)) > max(3, int(0.25 * len(orig_tokens))):
        return {
            "accepted": False,
            "rejected_reason": "token_count_mismatch",
            "drift_ratio": drift_ratio,
            "cleaned_response": cleaned,
            "edits": [],
        }

    # 2. Токенное выравнивание
    chunks = align_tokens_dp(orig_tokens, corr_tokens)
    edits: List[Dict] = []

    for op, i1, i2, j1, j2 in chunks:
        if i1 < i2:
            span_start = orig_tokens[i1].start
            span_end = orig_tokens[i2 - 1].end
            orig_slice = original_sentence[span_start:span_end]
        else:
            # Чистая вставка (например, запятой после предыдущего токена)
            if i1 > 0:
                prev_tok = orig_tokens[i1 - 1]
                span_start = prev_tok.start
                span_end = prev_tok.end
                orig_slice = original_sentence[span_start:span_end]
            elif orig_tokens:
                span_start = orig_tokens[0].start
                span_end = orig_tokens[0].end
                orig_slice = original_sentence[span_start:span_end]
            else:
                continue

        corr_slice = (
            cleaned[corr_tokens[j1].start:corr_tokens[j2 - 1].end]
            if j1 < j2 else ""
        )
        # Если вставка привязана к предыдущему токену (например, запятая), включаем его в replacement
        if i1 == i2 and i1 > 0 and j1 < j2:
            corr_slice = f"{orig_slice}{corr_slice}" if PUNCT_ONLY_RE.match(corr_slice) else f"{orig_slice} {corr_slice}"

        # Игнорируем чисто пробельные/ё-изменения без смысла
        if orig_slice == corr_slice:
            continue
        if normalize_yo(orig_slice) == normalize_yo(corr_slice):
            continue

        # 3. Защита терминов из пользовательского словаря
        protected_hit = False
        for k in range(i1, i2):
            tok_low = orig_tokens[k].text.lower()
            if tok_low in wl or normalize_yo(tok_low) in wl:
                protected_hit = True
                break
        if protected_hit:
            continue

        err_type, rule_name = _classify_edit(orig_slice, corr_slice)

        # 4. Строгий хирургический барьер (отсекает перефразирования и выдумки компактной LLM)
        if strict_guardrails:
            # Блокируем удаление слов целиком и многословные перестановки (>2 токенов)
            if not corr_slice or (i2 - i1) > 2 or (j2 - j1) > 2:
                continue
            # Не трогаем числа (например, "115" -> "11,5")
            if any(ch.isdigit() for ch in orig_slice) or any(ch.isdigit() for ch in corr_slice):
                continue
            # Защита сокращений с точками ("г.г.", "т.д.", "тыс.руб.", "т.п.")
            if re.search(r"[А-Яа-яЁё]\.[А-Яа-яЁё]|\b(?:г\.г|т\.д|т\.п|т\.ч|т\.е|руб|тыс|млн|млрд)\.", orig_slice, re.IGNORECASE):
                continue
            # Блокируем замену слов на совершенно другие леммы ('дома' -> 'домашнюю', 'осушествлению' -> 'освобождению')
            if err_type == "context":
                continue
            # Блокируем смену регистра ('почему' -> 'Почему', 'тулы' -> 'Тулы')
            if err_type == "capitalization":
                continue
            # В пунктуации разрешаем только расстановку/снятие запятой в оформленном предложении (со знаком конца),
            # запрещая подмену тире/кавычек/точки с запятой
            if err_type == "punctuation":
                if span_end >= len(original_sentence) - 1:
                    continue
                if any(ch in orig_slice or ch in corr_slice for ch in (";", ":", "-", "—", '"', "«", "»")):
                    continue
                if ("," not in orig_slice) and ("," not in corr_slice):
                    continue
                # Не навязываем запятые в неформатированных строках без знаков препинания (чат/заметки)
                if not original_sentence.rstrip().endswith((".", "!", "?", ";", ":")):
                    continue
            # Если слово уже есть в морфологическом словаре, не позволяем LLM менять его как опечатку (только грамматика)
            if err_type == "spelling":
                morph = get_morph_analyzer()
                o_clean = re.sub(r"[^\wа-яёА-ЯЁ-]", "", orig_slice).lower()
                if morph is not None and o_clean and morph.word_is_known(o_clean):
                    continue

        abs_start = sentence_offset + span_start
        abs_end = sentence_offset + span_end

        if not corr_slice:
            msg = f"Локальная LLM предлагает удалить лишний фрагмент «{orig_slice}»."
        else:
            msg = f"Локальная LLM предлагает заменить «{orig_slice}» на «{corr_slice}»."

        edits.append({
            "id": f"llm_{abs_start}_{abs_end}",
            "word": orig_slice,
            "start": abs_start,
            "end": abs_end,
            "type": err_type,
            "severity": "warning" if err_type in ("punctuation", "context") else "error",
            "message": msg,
            "suggestions": [corr_slice, orig_slice] if corr_slice else ["", orig_slice],
            "replacement": corr_slice,
            "rule": rule_name,
            "confidence": 0.78,
            "score_gap": 2.0,
            "source": "llm",
        })

    return {
        "accepted": True,
        "rejected_reason": None,
        "drift_ratio": drift_ratio,
        "cleaned_response": cleaned,
        "edits": edits,
    }
