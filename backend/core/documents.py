"""Парсинг и экспорт документов (.docx, .pdf, .txt, .md) + метрики читаемости текста."""

from __future__ import annotations

from dataclasses import dataclass
import io
import re
from typing import Dict, List, Optional, Tuple

import docx
from docx.shared import Pt, Mm, RGBColor
import pypdf
from razdel import sentenize

VOWELS_RE = re.compile(r"[аеёиоуыэюяaeiouy]", re.IGNORECASE)
WORD_RE = re.compile(r"[А-Яа-яЁёA-Za-z]+(?:-[А-Яа-яЁёA-Za-z]+)*")


@dataclass
class ParsedParagraph:
    index: int
    text: str
    start: int
    end: int


@dataclass
class ParsedDocument:
    filename: str
    ext: str
    raw_text: str
    paragraphs: List[ParsedParagraph]
    readability: Dict


def compute_readability_ru(text: str) -> Dict:
    """Вычисляет статистику и индекс удобочитаемости Флеша для русского языка (Оборнева, 2006).

    FRE_RU = 206.835 - 1.3 * ASL - 60.1 * ASW
    """
    words = WORD_RE.findall(text)
    sents = [s.text for s in sentenize(text) if s.text.strip()]
    word_count = len(words)
    sent_count = max(1, len(sents))

    if word_count == 0:
        return {
            "char_count": len(text),
            "word_count": 0,
            "sentence_count": 0,
            "avg_sentence_len": 0.0,
            "avg_syllables_per_word": 0.0,
            "flesch_reading_ease_ru": 0.0,
            "readability_label": "Нет текста",
        }

    total_syllables = sum(max(1, len(VOWELS_RE.findall(w))) for w in words)
    asl = word_count / sent_count
    asw = total_syllables / word_count
    fre = 206.835 - 1.3 * asl - 60.1 * asw
    fre_clamped = round(max(0.0, min(100.0, fre)), 2)

    if fre_clamped >= 70:
        label = "Легко читается"
    elif fre_clamped >= 50:
        label = "Стандартный деловой/учебный стиль"
    elif fre_clamped >= 30:
        label = "Сложный академический/научный текст"
    else:
        label = "Очень тяжёлый синтаксис"

    return {
        "char_count": len(text),
        "word_count": word_count,
        "sentence_count": len(sents),
        "avg_sentence_len": round(asl, 2),
        "avg_syllables_per_word": round(asw, 2),
        "flesch_reading_ease_ru": fre_clamped,
        "readability_label": label,
    }


def _decode_text_bytes(raw_bytes: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1251", "utf-16"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def _build_paragraphs_from_list(raw_paras: List[str]) -> Tuple[str, List[ParsedParagraph]]:
    paragraphs: List[ParsedParagraph] = []
    parts: List[str] = []
    cursor = 0
    for idx, p_text in enumerate(raw_paras):
        clean = p_text.rstrip("\r\n")
        if parts:
            cursor += 2  # "\n\n"
        start = cursor
        end = start + len(clean)
        parts.append(clean)
        paragraphs.append(ParsedParagraph(index=idx, text=clean, start=start, end=end))
        cursor = end
    return "\n\n".join(parts), paragraphs


def parse_document_bytes(file_bytes: bytes, filename: str) -> ParsedDocument:
    """Извлекает текст и структуру абзацев из .docx, .pdf, .txt или .md."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt"
    raw_paras: List[str] = []

    if ext == "docx":
        doc_obj = docx.Document(io.BytesIO(file_bytes))
        for p in doc_obj.paragraphs:
            txt = p.text.strip()
            if txt:
                raw_paras.append(txt)
    elif ext == "pdf":
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        for page in reader.pages:
            page_txt = (page.extract_text() or "").strip()
            if not page_txt:
                continue
            # Склеиваем переносы с дефисом и нормализуем мягкие разрывы строк
            page_txt = re.sub(r"-\s*\n\s*", "", page_txt)
            blocks = re.split(r"\n\s*\n", page_txt)
            for b in blocks:
                cleaned = re.sub(r"\s*\n\s*", " ", b).strip()
                if cleaned:
                    raw_paras.append(cleaned)
    elif ext in ("txt", "md", "csv", "log"):
        decoded = _decode_text_bytes(file_bytes)
        blocks = re.split(r"\r?\n\s*\r?\n", decoded)
        for b in blocks:
            cleaned = b.strip()
            if cleaned:
                raw_paras.append(cleaned)
    else:
        raise ValueError(f"Неподдерживаемый формат файла: .{ext}. Разрешены: .docx, .pdf, .txt, .md")

    raw_text, paragraphs = _build_paragraphs_from_list(raw_paras)
    readability = compute_readability_ru(raw_text)
    return ParsedDocument(
        filename=filename,
        ext=ext,
        raw_text=raw_text,
        paragraphs=paragraphs,
        readability=readability,
    )


def _replace_paragraph_text_preserving_style(paragraph, new_text: str) -> None:
    """Обновляет текст параграфа Word, сохраняя его базовый шрифт и стиль первого run."""
    if not paragraph.runs:
        paragraph.text = new_text
        return

    first_run = paragraph.runs[0]
    first_run.text = new_text
    for extra_run in paragraph.runs[1:]:
        extra_run.text = ""


def export_corrected_docx(
    corrected_text: str,
    template_bytes: Optional[bytes] = None,
) -> bytes:
    """Экспортирует исправленный текст в .docx (с сохранением стилей шаблона, если он был загружен)."""
    new_paras = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", corrected_text) if p.strip()]
    if not new_paras and corrected_text.strip():
        new_paras = [corrected_text.strip()]

    if template_bytes:
        try:
            doc_obj = docx.Document(io.BytesIO(template_bytes))
            non_empty = [p for p in doc_obj.paragraphs if p.text.strip()]
            if len(non_empty) == len(new_paras) and len(non_empty) > 0:
                for p_obj, updated_txt in zip(non_empty, new_paras):
                    if p_obj.text.strip() != updated_txt:
                        _replace_paragraph_text_preserving_style(p_obj, updated_txt)
                out = io.BytesIO()
                doc_obj.save(out)
                return out.getvalue()
        except Exception:
            pass

    # Fallback: чистый ГОСТ-оформленный документ
    out_doc = docx.Document()
    sec = out_doc.sections[0]
    sec.top_margin = Mm(20)
    sec.bottom_margin = Mm(20)
    sec.left_margin = Mm(30)
    sec.right_margin = Mm(15)

    for para_txt in new_paras:
        p = out_doc.add_paragraph(para_txt)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(6)
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(14)

    out = io.BytesIO()
    out_doc.save(out)
    return out.getvalue()


def generate_correction_report_docx(
    filename: str,
    original_text: str,
    corrected_text: str,
    errors: List[Dict],
    algorithm: str = "",
) -> bytes:
    """Генерирует подробный .docx-отчёт о проверке и всех найденных ошибках."""
    doc_obj = docx.Document()
    sec = doc_obj.sections[0]
    sec.top_margin = Mm(20)
    sec.bottom_margin = Mm(20)
    sec.left_margin = Mm(25)
    sec.right_margin = Mm(15)

    title = doc_obj.add_paragraph()
    r_title = title.add_run(f"Отчёт лингвистической проверки: {filename}")
    r_title.bold = True
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(15)
    r_title.font.color.rgb = RGBColor(20, 48, 88)

    stats_before = compute_readability_ru(original_text)
    stats_after = compute_readability_ru(corrected_text)

    meta_lines = [
        f"Движок анализа: {algorithm or 'Гибридная система Gramota'}",
        f"Объём документа: {stats_before['word_count']} слов, {stats_before['sentence_count']} предложений",
        f"Найдено замечаний: {len(errors)}",
        f"Индекс читаемости (Флеш RU): до правки — {stats_before['flesch_reading_ease_ru']} ({stats_before['readability_label']}); "
        f"после правки — {stats_after['flesch_reading_ease_ru']}",
    ]
    for line in meta_lines:
        p = doc_obj.add_paragraph(line)
        p.paragraph_format.space_after = Pt(3)
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(12)

    if errors:
        h = doc_obj.add_paragraph()
        rh = h.add_run("Таблица найденных ошибок и рекомендаций")
        rh.bold = True
        rh.font.name = "Times New Roman"
        rh.font.size = Pt(13)

        tbl = doc_obj.add_table(rows=len(errors) + 1, cols=5)
        tbl.style = "Table Grid"
        headers = ["№", "Исходный фрагмент", "Рекомендация", "Тип / источник", "Пояснение"]
        for j, ht in enumerate(headers):
            cell = tbl.rows[0].cells[j]
            cell.paragraphs[0].text = ht
            for r in cell.paragraphs[0].runs:
                r.bold = True
                r.font.name = "Times New Roman"
                r.font.size = Pt(10.5)

        for idx, err in enumerate(errors, 1):
            row = tbl.rows[idx]
            vals = [
                str(idx),
                str(err.get("word", "")),
                str(err.get("replacement", "")),
                f"{err.get('type', '')} ({err.get('source', '')})",
                str(err.get("message", "")),
            ]
            for j, v in enumerate(vals):
                row.cells[j].text = v
                for r in row.cells[j].paragraphs[0].runs:
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(10)

    out = io.BytesIO()
    doc_obj.save(out)
    return out.getvalue()
