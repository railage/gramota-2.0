# Главный REST API сервер на FastAPI для проверки текстов и работы с историей/словарем
import json
from typing import Dict, List, Optional
from urllib.parse import quote
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

import sys
import os
import time
sys.path.append(os.path.dirname(__file__))

# Импортируем новое математико-алгоритмическое ядро (SymSpell + Noisy Channel)
from core.dictionary import load_lexicon
from core.documents import (
    compute_readability_ru,
    export_corrected_docx,
    generate_correction_report_docx,
    parse_document_bytes,
)
from core.hybrid_router import HybridCorrectionEngine, RouterConfig
from core.ngram_lm import KneserNeyLM
from core.ollama_client import OllamaCorrector
from core.sage_client import SAGE_MODEL_ALIAS, SageCorrector
from core.symspell_index import SymSpellIndex
from core.spell_engine import LexicalSpellChecker
from core.statistical_pipeline import StatisticalPipeline
from core.style_advisor import analyze_text_style

# Импортируем методы базы данных SQLite
import database

_ENGINE_T0 = time.perf_counter()
LEXICON = load_lexicon()
CACHE_PATH = os.path.join(os.path.dirname(__file__), "cache", "symspell_ru.pkl")
LM_CACHE_PATH = os.path.join(os.path.dirname(__file__), "cache", "kn_trigram_lm.pkl")

if os.path.exists(CACHE_PATH):
    try:
        SYMSPELL_INDEX = SymSpellIndex.load_cache(CACHE_PATH)
    except Exception:
        SYMSPELL_INDEX = SymSpellIndex(max_distance=2, prefix_length=7).build(LEXICON.norm_to_forms.keys())
        SYMSPELL_INDEX.save_cache(CACHE_PATH)
else:
    SYMSPELL_INDEX = SymSpellIndex(max_distance=2, prefix_length=7).build(LEXICON.norm_to_forms.keys())
    try:
        SYMSPELL_INDEX.save_cache(CACHE_PATH)
    except Exception:
        pass

NGRAM_LM = KneserNeyLM.load(LM_CACHE_PATH) if os.path.exists(LM_CACHE_PATH) else None
SPELL_CHECKER = LexicalSpellChecker(lexicon=LEXICON, index_type="symspell", index=SYMSPELL_INDEX)
STATS_PIPELINE = StatisticalPipeline(lexical_checker=SPELL_CHECKER, lm=NGRAM_LM)
OLLAMA_CLIENT = OllamaCorrector(
    cache_getter=database.get_llm_cache,
    cache_setter=database.set_llm_cache,
)
SAGE_CLIENT = SageCorrector(
    cache_getter=database.get_llm_cache,
    cache_setter=database.set_llm_cache,
)
HYBRID_ENGINE = HybridCorrectionEngine(
    stats_pipeline=STATS_PIPELINE,
    ollama_client=OLLAMA_CLIENT,
    router_config=RouterConfig(),
    sage_client=SAGE_CLIENT,
)
ENGINE_LOAD_MS = round((time.perf_counter() - _ENGINE_T0) * 1000, 1)

# переменная экземпляра веб-приложения FastAPI
app = FastAPI(
    title="Gramota — API гибридной коррекции текстов",
    description="Бэкенд на FastAPI + SQLite: SymSpell, взвешенный Дамерау — Левенштейн, триграммная модель Кнезера — Нея, pymorphy3 и локальные модели SAGE / Ollama.",
    version="1.0.0",
)

# переменная настройки CORS политики для взаимодействия с React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# класс модели входного запроса на проверку текста
class CheckRequest(BaseModel):
    # переменная исходного текста для проверки
    text: str = Field(..., description="Текст, который ввел пользователь для проверки")
    # переменная режима проверки: fast | stats | llm | hybrid
    mode: str = Field(default="hybrid", description="Режим работы: fast, stats, llm, hybrid")
    # переменная персонального словаря исключений
    whitelist: Optional[List[str]] = Field(default=[], description="Список исключений")
    # переменная идентификатора пользователя
    user_id: Optional[int] = Field(default=1, description="ID пользователя")
    # профиль проверки, привязка документа, порог маршрутизатора и модель Ollama
    profile_slug: Optional[str] = Field(default="academic", description="Профиль: academic | business | free")
    document_id: Optional[int] = Field(default=None, description="ID документа из БД")
    tau_route: Optional[float] = Field(default=None, description="Порог маршрутизации в LLM")
    model: Optional[str] = Field(default=None, description="Модель Ollama (например, qwen2.5:1.5b)")


# класс модели описания одной найденной ошибки
class ErrorItem(BaseModel):
    id: str           # переменная уникального ID ошибки
    word: str         # переменная слова с опечаткой
    start: int        # переменная индекса начала слова
    end: int          # переменная индекса конца слова
    type: str         # переменная категории ошибки
    severity: str     # переменная критичности
    message: str      # переменная сообщения пользователю
    suggestions: List[str] # переменная списка предложенных замен
    replacement: str  # переменная лучшего варианта замены
    rule: str         # переменная названия правила
    confidence: Optional[float] = None
    score_gap: Optional[float] = None
    source: Optional[str] = "statistical"


# класс модели итогового ответа проверки
class CheckResponse(BaseModel):
    original_text: str       # переменная исходного текста
    errors_count: int        # переменная количества найденных ошибок
    execution_time_ms: float # переменная времени работы алгоритма в миллисекундах
    algorithm: str           # переменная названия алгоритма
    session_id: Optional[int] = None # переменная ID записи в SQLite
    errors: List[ErrorItem]  # переменная массива карточек ошибок
    sentence_diagnostics: Optional[List[dict]] = None
    routing_summary: Optional[dict] = None
    readability: Optional[dict] = None
    style_report: Optional[dict] = None
    profile_slug: Optional[str] = "academic"


class DecisionItem(BaseModel):
    start: int
    end: int
    accepted: bool


class DecisionsPayload(BaseModel):
    decisions: List[DecisionItem]


class ExportPayload(BaseModel):
    corrected_text: str
    filename: Optional[str] = "document_corrected.docx"
    format: Optional[str] = "docx"
    session_id: Optional[int] = None
    accepted_count: Optional[int] = 0
    rejected_count: Optional[int] = 0


class ReportPayload(BaseModel):
    filename: Optional[str] = "document.docx"
    original_text: str
    corrected_text: str
    algorithm: Optional[str] = ""
    errors: List[Dict] = Field(default=[])


# класс модели для добавления или удаления слова в словаре
class WordPayload(BaseModel):
    word: str
    category: Optional[str] = "термин"
    user_id: Optional[int] = 1


# класс модели запроса авторизации или регистрации пользователя
class AuthPayload(BaseModel):
    email: str
    password: Optional[str] = ""
    name: Optional[str] = ""
    role: Optional[str] = "student"


# функция эндпоинта проверки статуса сервера
@app.get("/")
def root():
    return {
        "service": "Gramota Core Engine",
        "status": "online",
        "database": "SQLite (gramota.db connected)",
        "docs_url": "/docs"
    }


# функция эндпоинта диагностики жизнеспособности ядра и размера словаря
@app.get("/api/health")
def health_check():
    ollama_models = OLLAMA_CLIENT.list_models()
    sage_ok = SAGE_CLIENT.is_available()
    return {
        "status": "healthy",
        "dictionary_size": len(LEXICON.words),
        "normalized_vocab_size": LEXICON.vocab_size,
        "ngram_lm_loaded": NGRAM_LM is not None,
        "ngram_vocab_size": NGRAM_LM.vocab_size if NGRAM_LM else 0,
        "ollama_online": len(ollama_models) > 0 or OLLAMA_CLIENT.is_available(),
        "ollama_models": ollama_models,
        "sage_available": sage_ok,
        "engine_load_ms": ENGINE_LOAD_MS,
        "database_status": "ready",
        "engine": "Hybrid (SymSpell + Weighted DL + Kneser-Ney + pymorphy3 + SAGE-T5 / Ollama)"
    }


@app.get("/api/models")
def get_available_models():
    ollama_list = OLLAMA_CLIENT.list_models()
    sage_ok = SAGE_CLIENT.is_available()

    model_items = []
    preferred_order = ["qwen2.5:3b", "gemma2:2b", "qwen2.5:1.5b"]
    sorted_ollama = sorted(
        ollama_list,
        key=lambda m: preferred_order.index(m) if m in preferred_order else 99,
    )
    nice_labels = {
        "qwen2.5:3b": "Qwen 2.5 3B (рекомендуемая)",
        "gemma2:2b": "Gemma 2 2B (Google LLM, Ollama)",
        "qwen2.5:1.5b": "Qwen 2.5 1.5B (лёгкая LLM, Ollama)",
    }
    for m in sorted_ollama:
        model_items.append({
            "id": m,
            "name": nice_labels.get(m, f"{m} (Ollama)"),
            "backend": "ollama",
        })
        if m == "qwen2.5:3b" and sage_ok:
            model_items.append({
                "id": SAGE_MODEL_ALIAS,
                "name": "SAGE FredT5-95M (быстрая рус. модель на CPU)",
                "backend": "huggingface_cpu",
            })

    if sage_ok and not any(it["id"] == SAGE_MODEL_ALIAS for it in model_items):
        model_items.insert(0, {
            "id": SAGE_MODEL_ALIAS,
            "name": "SAGE FredT5-95M (быстрая рус. модель на CPU)",
            "backend": "huggingface_cpu",
        })

    if "qwen2.5:3b" in sorted_ollama:
        default_id = "qwen2.5:3b"
    elif sorted_ollama:
        default_id = sorted_ollama[0]
    elif sage_ok:
        default_id = SAGE_MODEL_ALIAS
    else:
        default_id = OLLAMA_CLIENT.model

    return {
        "ollama_online": len(sorted_ollama) > 0 or OLLAMA_CLIENT.is_available(),
        "sage_available": sage_ok,
        "default_model": default_id,
        "models": sorted_ollama + ([SAGE_MODEL_ALIAS] if sage_ok else []),
        "items": model_items,
    }


def _prepare_check_context(payload: CheckRequest):
    db_words = database.get_user_dictionary(payload.user_id)
    profile = database.get_profile_by_slug(payload.profile_slug or "academic")
    profile_terms = profile["protected_terms"] if profile else []

    combined_whitelist = (
        set(w.lower() for w in (payload.whitelist or []))
        | set(w.lower() for w in db_words)
        | set(w.lower() for w in profile_terms)
    )

    raw_mode = (payload.mode or "hybrid").lower()
    if raw_mode == "exact":
        effective_mode = "hybrid"
    elif raw_mode in ("fast", "stats", "llm", "hybrid"):
        effective_mode = raw_mode
    else:
        effective_mode = "hybrid"

    tau_route = payload.tau_route if payload.tau_route is not None else (profile["tau_route"] if profile else None)
    enable_morphology = profile["enable_morphology"] if profile else True
    return effective_mode, combined_whitelist, tau_route, enable_morphology, (profile["slug"] if profile else "academic")


def _safe_save_session(payload: CheckRequest, effective_mode: str, profile_slug: str, elapsed_ms: float, result: Dict) -> Optional[int]:
    try:
        return database.save_check_session(
            user_id=payload.user_id,
            raw_text=payload.text,
            mode=effective_mode,
            exec_time_ms=elapsed_ms,
            errors=result["errors"],
            document_id=payload.document_id,
            profile_slug=profile_slug,
            sentence_diagnostics=result.get("sentence_diagnostics"),
            routing_summary=result.get("routing_summary"),
        )
    except Exception as e:
        print(f"Warning: Failed to save session to DB: {e}")
        return None


# функция главного эндпоинта проверки орфографии текста
@app.post("/api/check", response_model=CheckResponse)
def check_text(payload: CheckRequest):
    start_time = time.perf_counter()
    effective_mode, combined_whitelist, tau_route, enable_morphology, profile_slug = _prepare_check_context(payload)

    result = HYBRID_ENGINE.process(
        text=payload.text,
        mode=effective_mode,
        user_whitelist=combined_whitelist,
        ollama_model=payload.model,
        tau_route=tau_route,
        enable_morphology=enable_morphology,
    )
    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    session_id = _safe_save_session(payload, effective_mode, profile_slug, elapsed_ms, result)
    readability = compute_readability_ru(payload.text)
    style_report = analyze_text_style(payload.text)

    return CheckResponse(
        original_text=payload.text,
        errors_count=len(result["errors"]),
        execution_time_ms=elapsed_ms,
        algorithm=result["algorithm"],
        session_id=session_id,
        errors=result["errors"],
        sentence_diagnostics=result["sentence_diagnostics"],
        routing_summary=result["routing_summary"],
        readability=readability,
        style_report=style_report,
        profile_slug=profile_slug,
    )


# двухэтапный потоковый эндпоинт SSE: мгновенная статистика + прогресс LLM
@app.post("/api/check/stream")
def check_text_stream(payload: CheckRequest):
    start_time = time.perf_counter()
    effective_mode, combined_whitelist, tau_route, enable_morphology, profile_slug = _prepare_check_context(payload)
    readability = compute_readability_ru(payload.text)
    style_report = analyze_text_style(payload.text)

    def event_generator():
        for ev in HYBRID_ENGINE.process_stream(
            text=payload.text,
            mode=effective_mode,
            user_whitelist=combined_whitelist,
            ollama_model=payload.model,
            tau_route=tau_route,
            enable_morphology=enable_morphology,
        ):
            if ev["event"] == "done":
                elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
                session_id = _safe_save_session(payload, effective_mode, profile_slug, elapsed_ms, ev)
                ev["execution_time_ms"] = elapsed_ms
                ev["session_id"] = session_id
                ev["readability"] = readability
                ev["style_report"] = style_report
                ev["profile_slug"] = profile_slug
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Профили, документы, экспорт, решения по правкам и аналитика
# ---------------------------------------------------------------------------

@app.get("/api/profiles")
def list_profiles():
    return {"profiles": database.get_profiles()}


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    user_id: int = Form(1),
    profile_slug: str = Form("academic"),
):
    filename = file.filename or "document.txt"
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Загруженный файл пуст.")

    try:
        parsed = parse_document_bytes(raw_bytes, filename)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка чтения документа: {exc}")

    if not parsed.raw_text.strip():
        raise HTTPException(status_code=400, detail="В документе не обнаружен текстовый слой.")

    paragraphs_dicts = [
        {"index": p.index, "text": p.text, "start": p.start, "end": p.end}
        for p in parsed.paragraphs
    ]
    doc_id = database.save_document(
        user_id=user_id,
        filename=parsed.filename,
        file_ext=parsed.ext,
        file_size_bytes=len(raw_bytes),
        raw_text=parsed.raw_text,
        paragraphs=paragraphs_dicts,
        readability=parsed.readability,
        original_blob=raw_bytes if parsed.ext == "docx" else None,
        profile_slug=profile_slug,
    )

    return {
        "status": "success",
        "document_id": doc_id,
        "filename": parsed.filename,
        "file_ext": parsed.ext,
        "paragraphs_count": len(parsed.paragraphs),
        "raw_text": parsed.raw_text,
        "readability": parsed.readability,
        "profile_slug": profile_slug,
    }


@app.get("/api/documents")
def list_documents(user_id: int = 1, limit: int = 30):
    return {"user_id": user_id, "documents": database.get_documents(user_id=user_id, limit=limit)}


@app.get("/api/documents/{doc_id}")
def get_document_detail(doc_id: int):
    doc = database.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Документ не найден")
    doc.pop("original_blob", None)
    return doc


def _attachment_headers(filename: str) -> Dict[str, str]:
    encoded = quote(filename)
    return {"Content-Disposition": f"attachment; filename*=UTF-8''{encoded}"}


@app.post("/api/documents/{doc_id}/export")
def export_document_file(doc_id: int, payload: ExportPayload):
    doc = database.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Документ не найден")

    rev_num = database.save_document_revision(
        document_id=doc_id,
        content_text=payload.corrected_text,
        session_id=payload.session_id,
        accepted_count=payload.accepted_count or 0,
        rejected_count=payload.rejected_count or 0,
    )

    base_name = doc["filename"].rsplit(".", 1)[0]
    fmt = (payload.format or "docx").lower()
    if fmt == "txt":
        out_name = f"{base_name}_corrected_v{rev_num}.txt"
        return Response(
            content=payload.corrected_text.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers=_attachment_headers(out_name),
        )

    docx_bytes = export_corrected_docx(
        corrected_text=payload.corrected_text,
        template_bytes=doc.get("original_blob"),
    )
    out_name = f"{base_name}_corrected_v{rev_num}.docx"
    return Response(
        content=docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers=_attachment_headers(out_name),
    )


@app.post("/api/documents/{doc_id}/report")
def export_document_report(doc_id: int, payload: ReportPayload):
    doc = database.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Документ не найден")

    report_bytes = generate_correction_report_docx(
        filename=doc["filename"],
        original_text=payload.original_text,
        corrected_text=payload.corrected_text,
        errors=payload.errors,
        algorithm=payload.algorithm or "",
    )
    base_name = doc["filename"].rsplit(".", 1)[0]
    return Response(
        content=report_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers=_attachment_headers(f"{base_name}_report.docx"),
    )


@app.post("/api/export/docx")
def export_raw_docx(payload: ExportPayload):
    docx_bytes = export_corrected_docx(corrected_text=payload.corrected_text, template_bytes=None)
    out_name = payload.filename or "gramota_corrected.docx"
    if not out_name.lower().endswith(".docx"):
        out_name += ".docx"
    return Response(
        content=docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers=_attachment_headers(out_name),
    )


@app.post("/api/export/report")
def export_raw_report(payload: ReportPayload):
    report_bytes = generate_correction_report_docx(
        filename=payload.filename or "Текст из редактора",
        original_text=payload.original_text,
        corrected_text=payload.corrected_text,
        errors=payload.errors,
        algorithm=payload.algorithm or "",
    )
    return Response(
        content=report_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers=_attachment_headers("gramota_report.docx"),
    )


@app.post("/api/sessions/{session_id}/decisions")
def save_decisions(session_id: int, payload: DecisionsPayload):
    updated = database.update_error_decisions(
        session_id=session_id,
        decisions=[d.model_dump() for d in payload.decisions],
    )
    return {"status": "success", "session_id": session_id, "updated": updated}


@app.get("/api/analytics")
def get_user_analytics(user_id: int = 1):
    return database.get_analytics(user_id=user_id)


# функция эндпоинта получения журнала истории проверок из SQLite
@app.get("/api/history")
def get_history(user_id: int = 1, limit: int = 50):
    # переменная записей истории из SQLite
    records = database.get_check_sessions(user_id=user_id, limit=limit)
    return {
        "user_id": user_id,
        "count": len(records),
        "history": records
    }


# функция эндпоинта очистки истории проверок в SQLite
@app.delete("/api/history")
def clear_history(user_id: int = 1):
    database.clear_user_sessions(user_id=user_id)
    return {"status": "success", "message": "История проверок очищена"}


# функция эндпоинта получения личного словаря пользователя из SQLite
@app.get("/api/dictionary")
def get_dictionary(user_id: int = 1):
    # переменная списка слов словаря из SQLite
    words = database.get_user_dictionary(user_id=user_id)
    return {
        "user_id": user_id,
        "count": len(words),
        "words": words
    }


# функция эндпоинта добавления нового слова в словарь SQLite
@app.post("/api/dictionary/add")
def add_word(payload: WordPayload):
    success = database.add_to_user_dictionary(
        user_id=payload.user_id,
        word=payload.word,
        category=payload.category
    )
    if not success:
        raise HTTPException(status_code=400, detail="Слово уже существует или недопустимо")
    return {"status": "success", "word": payload.word}


# функция эндпоинта удаления слова из словаря SQLite
@app.delete("/api/dictionary/remove")
def remove_word(payload: WordPayload):
    success = database.remove_from_user_dictionary(
        user_id=payload.user_id,
        word=payload.word
    )
    return {"status": "success", "removed": success}


# функция эндпоинта авторизации и регистрации пользователя в SQLite
@app.post("/api/auth")
def auth_user(payload: AuthPayload):
    try:
        user = database.register_or_login_user(
            email=payload.email,
            password=payload.password or "",
            full_name=payload.name or "",
            role=payload.role or "student"
        )
        return {"status": "success", "user": user}
    except ValueError as ve:
        raise HTTPException(status_code=401, detail=str(ve))


# функция запуска локального веб-сервера Uvicorn
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
