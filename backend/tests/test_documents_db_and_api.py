"""Тесты для работы с документами (.docx/.txt), расширенной БД SQLite, профилей, SSE и API."""

import io
import json
import os
import sys

import docx
from fastapi.testclient import TestClient
import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import database
from core.documents import (
    compute_readability_ru,
    export_corrected_docx,
    generate_correction_report_docx,
    parse_document_bytes,
)


def _make_sample_docx_bytes(paragraphs) -> bytes:
    d = docx.Document()
    for p_txt in paragraphs:
        p = d.add_paragraph(p_txt)
        for r in p.runs:
            r.font.name = "Times New Roman"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_parse_and_export_docx_preserves_structure_and_generates_report():
    raw_bytes = _make_sample_docx_bytes([
        "Глава 1. Введение",
        "Студент пришол на лекцыю вовремя и хочет научится.",
    ])
    parsed = parse_document_bytes(raw_bytes, "глава1.docx")
    assert parsed.ext == "docx"
    assert len(parsed.paragraphs) == 2
    assert "пришол" in parsed.raw_text
    assert parsed.readability["word_count"] == 10
    assert parsed.readability["flesch_reading_ease_ru"] > 0

    corrected_txt = "Глава 1. Введение\n\nСтудент пришёл на лекцию вовремя и хочет научиться."
    exported_bytes = export_corrected_docx(corrected_txt, template_bytes=raw_bytes)
    exported_doc = docx.Document(io.BytesIO(exported_bytes))
    assert [p.text for p in exported_doc.paragraphs if p.text.strip()] == [
        "Глава 1. Введение",
        "Студент пришёл на лекцию вовремя и хочет научиться.",
    ]
    assert exported_doc.paragraphs[1].runs[0].font.name == "Times New Roman"

    report_bytes = generate_correction_report_docx(
        filename="глава1.docx",
        original_text=parsed.raw_text,
        corrected_text=corrected_txt,
        errors=[{
            "word": "пришол",
            "replacement": "пришёл",
            "type": "spelling",
            "source": "ngram",
            "message": "Опечатка",
        }],
        algorithm="Hybrid",
    )
    report_doc = docx.Document(io.BytesIO(report_bytes))
    assert len(report_doc.tables) == 1
    assert report_doc.tables[0].rows[1].cells[1].text == "пришол"


def test_database_profiles_cache_documents_and_analytics(tmp_path, monkeypatch):
    test_db = str(tmp_path / "test_gramota.db")
    monkeypatch.setattr(database, "DB_PATH", test_db)
    database.init_db()

    profiles = database.get_profiles()
    slugs = {p["slug"] for p in profiles}
    assert {"academic", "business", "free"}.issubset(slugs)

    # Персистентный кэш LLM
    assert database.get_llm_cache("qwen2.5:1.5b", "Привет мир") is None
    database.set_llm_cache("qwen2.5:1.5b", "Привет мир", "Привет, мир.")
    assert database.get_llm_cache("qwen2.5:1.5b", "Привет мир") == "Привет, мир."

    # Пользователь + PBKDF2 пароль
    user = database.register_or_login_user("test@kntu.ru", password="secret", full_name="Тест")
    assert user["email"] == "test@kntu.ru"
    same_user = database.register_or_login_user("test@kntu.ru", password="secret")
    assert same_user["id"] == user["id"]
    with pytest.raises(ValueError):
        database.register_or_login_user("test@kntu.ru", password="wrong")

    # Документ и ревизия
    doc_id = database.save_document(
        user_id=user["id"],
        filename="vkr.docx",
        file_ext="docx",
        file_size_bytes=1200,
        raw_text="Студент пришол на лекцыю.",
        paragraphs=[{"index": 0, "text": "Студент пришол на лекцыю.", "start": 0, "end": 25}],
        readability=compute_readability_ru("Студент пришол на лекцыю."),
        original_blob=None,
        profile_slug="academic",
    )
    rev = database.save_document_revision(doc_id, "Студент пришёл на лекцию.", accepted_count=2)
    assert rev == 2

    # Сессия + фиксация решений + аналитика
    sid = database.save_check_session(
        user_id=user["id"],
        raw_text="Студент пришол на лекцыю.",
        mode="hybrid",
        exec_time_ms=12.5,
        errors=[
            {"word": "пришол", "replacement": "пришёл", "type": "spelling", "source": "ngram", "start": 8, "end": 14},
            {"word": "лекцыю", "replacement": "лекцию", "type": "spelling", "source": "ngram", "start": 18, "end": 24},
        ],
        document_id=doc_id,
        profile_slug="academic",
        routing_summary={"total_sentences": 1, "routed_to_llm": 0},
    )
    updated = database.update_error_decisions(sid, [
        {"start": 8, "end": 14, "accepted": True},
        {"start": 18, "end": 24, "accepted": False},
    ])
    assert updated == 2

    analytics = database.get_analytics(user["id"])
    assert analytics["total_sessions"] == 1
    assert analytics["accepted_errors"] == 1
    assert analytics["rejected_errors"] == 1
    assert analytics["llm_offload_savings_pct"] == 100.0


def test_fastapi_endpoints_upload_stream_export_and_analytics(tmp_path, monkeypatch):
    import main

    test_db = str(tmp_path / "api_test.db")
    monkeypatch.setattr(database, "DB_PATH", test_db)
    database.init_db()

    # Подменяем Ollama офлайн-клиентом, чтобы SSE и hybrid-тест были детерминированными и быстрыми
    class _StubOllama:
        model = "stub-qwen"
        def is_available(self, check_timeout=1.5): return True
        def list_models(self): return ["stub-qwen"]
        def correct_sentence(self, sentence, model=None, use_cache=True):
            return {
                "ok": True,
                "model": "stub-qwen",
                "cached": False,
                "response": sentence.replace("дождь мы", "дождь, мы"),
                "error": None,
            }

    monkeypatch.setattr(main.HYBRID_ENGINE, "ollama", _StubOllama())
    client = TestClient(main.app)

    # 1. Профили
    r_prof = client.get("/api/profiles")
    assert r_prof.status_code == 200
    assert len(r_prof.json()["profiles"]) >= 3

    # 2. Загрузка .docx с кириллическим именем
    raw_docx = _make_sample_docx_bytes(["Если пойдет дождь мы останемся дома и почитаем про КНИТУ."])
    r_up = client.post(
        "/api/documents/upload",
        files={"file": ("тест_документ.docx", raw_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"user_id": "1", "profile_slug": "academic"},
    )
    assert r_up.status_code == 200
    doc_id = r_up.json()["document_id"]
    assert "КНИТУ" in r_up.json()["raw_text"]

    # 3. SSE-стрим проверки
    with client.stream(
        "POST",
        "/api/check/stream",
        json={"text": r_up.json()["raw_text"], "mode": "hybrid", "profile_slug": "academic", "document_id": doc_id},
    ) as resp:
        assert resp.status_code == 200
        events = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

    event_names = [e["event"] for e in events]
    assert "stage1_stats" in event_names
    assert event_names[-1] == "done"
    done_ev = events[-1]
    assert done_ev["session_id"] is not None
    assert any(err["type"] == "punctuation" and err["source"] == "llm" for err in done_ev["errors"])

    # 4. Экспорт исправленного .docx и .docx-отчёта
    r_exp = client.post(
        f"/api/documents/{doc_id}/export",
        json={"corrected_text": "Если пойдет дождь, мы останемся дома и почитаем про КНИТУ.", "session_id": done_ev["session_id"]},
    )
    assert r_exp.status_code == 200
    assert len(r_exp.content) > 1000

    r_rep = client.post(
        f"/api/documents/{doc_id}/report",
        json={
            "original_text": r_up.json()["raw_text"],
            "corrected_text": "Если пойдет дождь, мы останемся дома и почитаем про КНИТУ.",
            "errors": done_ev["errors"],
            "algorithm": done_ev["algorithm"],
        },
    )
    assert r_rep.status_code == 200
    assert len(r_rep.content) > 1000

    # 5. Аналитика
    r_an = client.get("/api/analytics?user_id=1")
    assert r_an.status_code == 200
    assert r_an.json()["total_sessions"] == 1
