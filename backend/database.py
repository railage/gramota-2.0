"""Расширенная база данных SQLite (gramota.db) для Gramota 2.0.

Таблицы:
1. users              — учётные записи пользователей (с PBKDF2-хэшированием паролей)
2. profiles           — предметные профили проверки (Академический, Деловой, Свободный)
3. user_dictionary    — личные словари терминов и исключений
4. documents          — загруженные документы (.docx, .pdf, .txt, .md) и исходные шаблоны
5. document_revisions — история версий/редакций документов
6. check_sessions     — сессии проверок с метриками маршрутизации и перплексии
7. error_logs         — детализированные карточки ошибок с фиксацией решений пользователя
8. llm_cache          — персистентный кэш ответов локальной LLM (SHA-256 по паре model+sentence)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from typing import Any, Dict, List, Optional

DB_PATH = os.path.join(os.path.dirname(__file__), "gramota.db")

DEFAULT_PROFILES = [
    {
        "slug": "academic",
        "name": "Академический (ВКР и статьи)",
        "description": "Строгий контроль научного стиля, падежного управления и защита терминологии ВКР.",
        "tau_route": 0.75,
        "enable_morphology": 1,
        "protected_terms": [
            "КНИТУ", "ПМИ", "ВКР", "ФГБОУ", "ГОСТ", "ИСУИР",
            "SymSpell", "FastAPI", "React", "Ollama", "pymorphy3", "Парето",
        ],
    },
    {
        "slug": "business",
        "name": "Деловой (договоры и письма)",
        "description": "Повышенный приоритет предложного управления («согласно приказу»), пунктуации и реквизитов.",
        "tau_route": 0.70,
        "enable_morphology": 1,
        "protected_terms": ["ООО", "ПАО", "АО", "ИНН", "КПП", "ОГРН", "ГК", "ТК", "ФЗ"],
    },
    {
        "slug": "free",
        "name": "Свободный (заметки и посты)",
        "description": "Быстрая проверка орфографии и базовой грамматики с минимальным вмешательством LLM.",
        "tau_route": 0.95,
        "enable_morphology": 1,
        "protected_terms": [],
    },
]


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    if not password:
        return "demo_hash"
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    if stored_hash in ("demo_hash", "demo_hash_knrtu") or not password:
        return True
    if not stored_hash.startswith("pbkdf2_sha256$"):
        return hmac.compare_digest(password, stored_hash)
    parts = stored_hash.split("$")
    if len(parts) != 3:
        return False
    _, salt, expected = parts
    candidate = _hash_password(password, salt=salt).split("$")[2]
    return hmac.compare_digest(candidate, expected)


def _ensure_column(cursor: sqlite3.Cursor, table: str, column: str, col_def: str) -> None:
    cursor.execute(f"PRAGMA table_info({table})")
    existing = {row["name"] for row in cursor.fetchall()}
    if column not in existing:
        cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")


def init_db() -> None:
    with get_connection() as conn:
        cursor = conn.cursor()

        # 1. Пользователи
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email VARCHAR(255) UNIQUE NOT NULL,
                password_hash VARCHAR(255) NOT NULL,
                full_name VARCHAR(100),
                role VARCHAR(50) DEFAULT 'student',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                last_login DATETIME
            );
        """)

        # 2. Профили проверки
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                slug VARCHAR(50) UNIQUE NOT NULL,
                name VARCHAR(120) NOT NULL,
                description TEXT,
                tau_route FLOAT DEFAULT 0.75,
                enable_morphology BOOLEAN DEFAULT 1,
                protected_terms_json TEXT DEFAULT '[]'
            );
        """)

        # 3. Личный словарь
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_dictionary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                word VARCHAR(100) NOT NULL,
                category VARCHAR(50) DEFAULT 'термин',
                added_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                UNIQUE(user_id, word)
            );
        """)

        # 4. Документы
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename VARCHAR(255) NOT NULL,
                file_ext VARCHAR(20) NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                raw_text TEXT NOT NULL,
                paragraphs_json TEXT DEFAULT '[]',
                readability_json TEXT DEFAULT '{}',
                original_blob BLOB,
                profile_slug VARCHAR(50) DEFAULT 'academic',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
        """)

        # 5. Сессии проверок
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS check_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                document_id INTEGER,
                profile_slug VARCHAR(50) DEFAULT 'academic',
                raw_text TEXT NOT NULL,
                char_count INTEGER NOT NULL,
                word_count INTEGER NOT NULL,
                mode VARCHAR(20) DEFAULT 'hybrid',
                exec_time_ms FLOAT NOT NULL,
                total_sentences INTEGER DEFAULT 0,
                routed_to_llm INTEGER DEFAULT 0,
                avg_perplexity FLOAT DEFAULT 0.0,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
        """)
        _ensure_column(cursor, "check_sessions", "document_id", "INTEGER")
        _ensure_column(cursor, "check_sessions", "profile_slug", "VARCHAR(50) DEFAULT 'academic'")
        _ensure_column(cursor, "check_sessions", "total_sentences", "INTEGER DEFAULT 0")
        _ensure_column(cursor, "check_sessions", "routed_to_llm", "INTEGER DEFAULT 0")
        _ensure_column(cursor, "check_sessions", "avg_perplexity", "FLOAT DEFAULT 0.0")

        # 6. Ревизии документов
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS document_revisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                session_id INTEGER,
                revision_num INTEGER NOT NULL,
                content_text TEXT NOT NULL,
                accepted_count INTEGER DEFAULT 0,
                rejected_count INTEGER DEFAULT 0,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );
        """)

        # 7. Лог найденных ошибок
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS error_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                wrong_token VARCHAR(100) NOT NULL,
                suggestion VARCHAR(100) NOT NULL,
                error_type VARCHAR(50) DEFAULT 'spelling',
                rule VARCHAR(200) DEFAULT '',
                source VARCHAR(50) DEFAULT 'statistical',
                confidence FLOAT DEFAULT 1.0,
                offset_start INTEGER NOT NULL,
                offset_end INTEGER NOT NULL,
                is_accepted INTEGER DEFAULT 0,
                FOREIGN KEY (session_id) REFERENCES check_sessions(id) ON DELETE CASCADE
            );
        """)
        _ensure_column(cursor, "error_logs", "rule", "VARCHAR(200) DEFAULT ''")
        _ensure_column(cursor, "error_logs", "source", "VARCHAR(50) DEFAULT 'statistical'")
        _ensure_column(cursor, "error_logs", "confidence", "FLOAT DEFAULT 1.0")

        # 8. Персистентный кэш LLM
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key VARCHAR(64) PRIMARY KEY,
                model VARCHAR(80) NOT NULL,
                sentence TEXT NOT NULL,
                response TEXT NOT NULL,
                hits INTEGER DEFAULT 1,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # Заполняем базовые профили
        for prof in DEFAULT_PROFILES:
            cursor.execute("""
                INSERT OR IGNORE INTO profiles (slug, name, description, tau_route, enable_morphology, protected_terms_json)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                prof["slug"],
                prof["name"],
                prof["description"],
                prof["tau_route"],
                prof["enable_morphology"],
                json.dumps(prof["protected_terms"], ensure_ascii=False),
            ))

        # Тестовый пользователь из курсовой (сохраняем обратную совместимость)
        cursor.execute("SELECT id FROM users WHERE email = 'student@knrtu.ru'")
        row = cursor.fetchone()
        if not row:
            cursor.execute("""
                INSERT INTO users (email, password_hash, full_name, role)
                VALUES ('student@knrtu.ru', 'demo_hash_knrtu', 'Студент ПМИ (КНИТУ)', 'student')
            """)
            default_user_id = cursor.lastrowid
            default_words = ["КНИТУ", "ПМИ", "FastAPI", "Левенштейн", "SymSpell", "Ollama", "React"]
            for w in default_words:
                cursor.execute("""
                    INSERT OR IGNORE INTO user_dictionary (user_id, word, category)
                    VALUES (?, ?, 'термин')
                """, (default_user_id, w))

        conn.commit()


# ---------------------------------------------------------------------------
# Профили проверки
# ---------------------------------------------------------------------------

def get_profiles() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM profiles ORDER BY id ASC").fetchall()
        res = []
        for r in rows:
            res.append({
                "id": r["id"],
                "slug": r["slug"],
                "name": r["name"],
                "description": r["description"],
                "tau_route": r["tau_route"],
                "enable_morphology": bool(r["enable_morphology"]),
                "protected_terms": json.loads(r["protected_terms_json"] or "[]"),
            })
        return res


def get_profile_by_slug(slug: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        r = conn.execute("SELECT * FROM profiles WHERE slug = ?", (slug,)).fetchone()
        if not r:
            return None
        return {
            "id": r["id"],
            "slug": r["slug"],
            "name": r["name"],
            "description": r["description"],
            "tau_route": r["tau_route"],
            "enable_morphology": bool(r["enable_morphology"]),
            "protected_terms": json.loads(r["protected_terms_json"] or "[]"),
        }


# ---------------------------------------------------------------------------
# Сессии проверок и решения по ошибкам
# ---------------------------------------------------------------------------

def save_check_session(
    user_id: int,
    raw_text: str,
    mode: str,
    exec_time_ms: float,
    errors: List[Dict[str, Any]],
    document_id: Optional[int] = None,
    profile_slug: str = "academic",
    sentence_diagnostics: Optional[List[Dict[str, Any]]] = None,
    routing_summary: Optional[Dict[str, Any]] = None,
) -> int:
    char_count = len(raw_text)
    word_count = len(raw_text.strip().split()) if raw_text.strip() else 0
    diags = sentence_diagnostics or []
    summary = routing_summary or {}
    total_sents = int(summary.get("total_sentences") or len(diags))
    routed = int(summary.get("routed_to_llm") or 0)
    avg_pp = round(sum(float(d.get("perplexity", 0.0)) for d in diags) / len(diags), 2) if diags else 0.0

    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO check_sessions (
                user_id, document_id, profile_slug, raw_text, char_count, word_count,
                mode, exec_time_ms, total_sentences, routed_to_llm, avg_perplexity, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now', 'localtime'))
        """, (
            user_id, document_id, profile_slug, raw_text, char_count, word_count,
            mode, exec_time_ms, total_sents, routed, avg_pp,
        ))
        session_id = cursor.lastrowid

        for err in errors:
            cursor.execute("""
                INSERT INTO error_logs (
                    session_id, wrong_token, suggestion, error_type, rule, source,
                    confidence, offset_start, offset_end
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                str(err.get("word", ""))[:100],
                str(err.get("replacement", ""))[:100],
                str(err.get("type", "spelling")),
                str(err.get("rule", ""))[:200],
                str(err.get("source", "statistical")),
                float(err.get("confidence", 1.0) or 1.0),
                int(err.get("start", 0)),
                int(err.get("end", 0)),
            ))

        conn.commit()
        return session_id


def get_check_sessions(user_id: int = 1, limit: int = 50) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT
                cs.id, cs.document_id, cs.profile_slug, cs.raw_text, cs.char_count,
                cs.word_count, cs.mode, cs.exec_time_ms, cs.total_sentences,
                cs.routed_to_llm, cs.avg_perplexity, cs.created_at,
                COUNT(el.id) as errors_count
            FROM check_sessions cs
            LEFT JOIN error_logs el ON cs.id = el.session_id
            WHERE cs.user_id = ?
            GROUP BY cs.id
            ORDER BY cs.created_at DESC, cs.id DESC
            LIMIT ?
        """, (user_id, limit))

        return [
            {
                "id": r["id"],
                "document_id": r["document_id"],
                "profile_slug": r["profile_slug"],
                "text": r["raw_text"],
                "chars": r["char_count"],
                "words": r["word_count"],
                "mode": r["mode"],
                "exec_time_ms": r["exec_time_ms"],
                "total_sentences": r["total_sentences"],
                "routed_to_llm": r["routed_to_llm"],
                "avg_perplexity": r["avg_perplexity"],
                "date": r["created_at"],
                "errors_count": r["errors_count"],
            }
            for r in cursor.fetchall()
        ]


def clear_user_sessions(user_id: int = 1) -> None:
    with get_connection() as conn:
        conn.execute("DELETE FROM check_sessions WHERE user_id = ?", (user_id,))
        conn.commit()


def update_error_decisions(session_id: int, decisions: List[Dict[str, Any]]) -> int:
    """Обновляет статус принятия (1) или отклонения (-1) ошибок в сессии."""
    updated = 0
    with get_connection() as conn:
        cursor = conn.cursor()
        for item in decisions:
            status = 1 if item.get("accepted") else -1
            start = item.get("start")
            end = item.get("end")
            if start is not None and end is not None:
                cursor.execute("""
                    UPDATE error_logs SET is_accepted = ?
                    WHERE session_id = ? AND offset_start = ? AND offset_end = ?
                """, (status, session_id, int(start), int(end)))
                updated += cursor.rowcount
        conn.commit()
    return updated


def get_session_errors(session_id: int) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM error_logs WHERE session_id = ? ORDER BY offset_start ASC",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Документы и ревизии
# ---------------------------------------------------------------------------

def save_document(
    user_id: int,
    filename: str,
    file_ext: str,
    file_size_bytes: int,
    raw_text: str,
    paragraphs: List[Dict[str, Any]],
    readability: Dict[str, Any],
    original_blob: Optional[bytes] = None,
    profile_slug: str = "academic",
) -> int:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO documents (
                user_id, filename, file_ext, file_size_bytes, raw_text,
                paragraphs_json, readability_json, original_blob, profile_slug
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            filename,
            file_ext,
            file_size_bytes,
            raw_text,
            json.dumps(paragraphs, ensure_ascii=False),
            json.dumps(readability, ensure_ascii=False),
            original_blob,
            profile_slug,
        ))
        doc_id = cursor.lastrowid
        # Первая базовая ревизия (исходный текст)
        cursor.execute("""
            INSERT INTO document_revisions (document_id, revision_num, content_text)
            VALUES (?, 1, ?)
        """, (doc_id, raw_text))
        conn.commit()
        return doc_id


def get_documents(user_id: int = 1, limit: int = 30) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT d.id, d.filename, d.file_ext, d.file_size_bytes, d.profile_slug,
                   d.readability_json, d.created_at, d.updated_at,
                   COUNT(dr.id) as revisions_count
            FROM documents d
            LEFT JOIN document_revisions dr ON d.id = dr.document_id
            WHERE d.user_id = ?
            GROUP BY d.id
            ORDER BY d.updated_at DESC, d.id DESC
            LIMIT ?
        """, (user_id, limit)).fetchall()
        return [
            {
                "id": r["id"],
                "filename": r["filename"],
                "file_ext": r["file_ext"],
                "file_size_bytes": r["file_size_bytes"],
                "profile_slug": r["profile_slug"],
                "readability": json.loads(r["readability_json"] or "{}"),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "revisions_count": r["revisions_count"],
            }
            for r in rows
        ]


def get_document(doc_id: int) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        r = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not r:
            return None
        revs = conn.execute("""
            SELECT id, session_id, revision_num, accepted_count, rejected_count, created_at
            FROM document_revisions
            WHERE document_id = ?
            ORDER BY revision_num DESC
        """, (doc_id,)).fetchall()
        return {
            "id": r["id"],
            "user_id": r["user_id"],
            "filename": r["filename"],
            "file_ext": r["file_ext"],
            "file_size_bytes": r["file_size_bytes"],
            "raw_text": r["raw_text"],
            "paragraphs": json.loads(r["paragraphs_json"] or "[]"),
            "readability": json.loads(r["readability_json"] or "{}"),
            "original_blob": r["original_blob"],
            "profile_slug": r["profile_slug"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "revisions": [dict(rv) for rv in revs],
        }


def save_document_revision(
    document_id: int,
    content_text: str,
    session_id: Optional[int] = None,
    accepted_count: int = 0,
    rejected_count: int = 0,
) -> int:
    with get_connection() as conn:
        cursor = conn.cursor()
        row = cursor.execute(
            "SELECT COALESCE(MAX(revision_num), 0) AS max_rev FROM document_revisions WHERE document_id = ?",
            (document_id,),
        ).fetchone()
        next_rev = int(row["max_rev"]) + 1
        cursor.execute("""
            INSERT INTO document_revisions (document_id, session_id, revision_num, content_text, accepted_count, rejected_count)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (document_id, session_id, next_rev, content_text, accepted_count, rejected_count))
        cursor.execute(
            "UPDATE documents SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (document_id,),
        )
        conn.commit()
        return next_rev


# ---------------------------------------------------------------------------
# Персистентный кэш LLM
# ---------------------------------------------------------------------------

def _cache_key(model: str, sentence: str) -> str:
    return hashlib.sha256(f"{model}\n{sentence}".encode("utf-8")).hexdigest()


def get_llm_cache(model: str, sentence: str) -> Optional[str]:
    key = _cache_key(model, sentence)
    with get_connection() as conn:
        row = conn.execute("SELECT response FROM llm_cache WHERE cache_key = ?", (key,)).fetchone()
        if row:
            conn.execute("UPDATE llm_cache SET hits = hits + 1 WHERE cache_key = ?", (key,))
            conn.commit()
            return row["response"]
    return None


def set_llm_cache(model: str, sentence: str, response: str) -> None:
    key = _cache_key(model, sentence)
    with get_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO llm_cache (cache_key, model, sentence, response)
            VALUES (?, ?, ?, ?)
        """, (key, model, sentence, response))
        conn.commit()


# ---------------------------------------------------------------------------
# Личный словарь и пользователи
# ---------------------------------------------------------------------------

def get_user_dictionary(user_id: int = 1) -> List[str]:
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT word FROM user_dictionary
            WHERE user_id = ?
            ORDER BY added_at DESC
        """, (user_id,)).fetchall()
        return [row["word"] for row in rows]


def add_to_user_dictionary(user_id: int, word: str, category: str = "термин") -> bool:
    clean_word = word.strip()
    if not clean_word:
        return False
    with get_connection() as conn:
        cursor = conn.cursor()
        try:
            cursor.execute("""
                INSERT OR IGNORE INTO user_dictionary (user_id, word, category)
                VALUES (?, ?, ?)
            """, (user_id, clean_word, category))
            conn.commit()
            return cursor.rowcount > 0
        except sqlite3.Error:
            return False


def remove_from_user_dictionary(user_id: int, word: str) -> bool:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            DELETE FROM user_dictionary
            WHERE user_id = ? AND lower(word) = lower(?)
        """, (user_id, word.strip()))
        conn.commit()
        return cursor.rowcount > 0


def register_or_login_user(
    email: str,
    password: str = "",
    full_name: str = "",
    role: str = "student",
) -> Dict[str, Any]:
    clean_email = email.strip().lower()
    clean_name = full_name.strip() or clean_email.split("@")[0]
    with get_connection() as conn:
        cursor = conn.cursor()
        row = cursor.execute(
            "SELECT id, email, password_hash, full_name, role FROM users WHERE lower(email) = ?",
            (clean_email,),
        ).fetchone()
        if row:
            if password and not _verify_password(password, row["password_hash"]):
                raise ValueError("Неверный пароль")
            cursor.execute("UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?", (row["id"],))
            conn.commit()
            return {
                "id": row["id"],
                "email": row["email"],
                "full_name": row["full_name"],
                "role": row["role"],
            }

        pw_hash = _hash_password(password)
        cursor.execute("""
            INSERT INTO users (email, password_hash, full_name, role, created_at, last_login)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
        """, (clean_email, pw_hash, clean_name, role))
        new_id = cursor.lastrowid
        conn.commit()
        return {
            "id": new_id,
            "email": clean_email,
            "full_name": clean_name,
            "role": role,
        }


# ---------------------------------------------------------------------------
# Аналитика качества и работы маршрутизатора
# ---------------------------------------------------------------------------

def get_analytics(user_id: int = 1) -> Dict[str, Any]:
    with get_connection() as conn:
        sess_row = conn.execute("""
            SELECT
                COUNT(*) AS total_sessions,
                COALESCE(SUM(word_count), 0) AS total_words,
                COALESCE(AVG(exec_time_ms), 0.0) AS avg_exec_time_ms,
                COALESCE(SUM(total_sentences), 0) AS total_sentences,
                COALESCE(SUM(routed_to_llm), 0) AS total_routed_to_llm
            FROM check_sessions
            WHERE user_id = ?
        """, (user_id,)).fetchone()

        by_type = conn.execute("""
            SELECT el.error_type, COUNT(*) AS cnt
            FROM error_logs el
            JOIN check_sessions cs ON cs.id = el.session_id
            WHERE cs.user_id = ?
            GROUP BY el.error_type
        """, (user_id,)).fetchall()

        by_source = conn.execute("""
            SELECT el.source, COUNT(*) AS cnt
            FROM error_logs el
            JOIN check_sessions cs ON cs.id = el.session_id
            WHERE cs.user_id = ?
            GROUP BY el.source
        """, (user_id,)).fetchall()

        decisions_row = conn.execute("""
            SELECT
                SUM(CASE WHEN el.is_accepted = 1 THEN 1 ELSE 0 END) AS accepted,
                SUM(CASE WHEN el.is_accepted = -1 THEN 1 ELSE 0 END) AS rejected,
                COUNT(*) AS total_errors
            FROM error_logs el
            JOIN check_sessions cs ON cs.id = el.session_id
            WHERE cs.user_id = ?
        """, (user_id,)).fetchone()

        total_sents = int(sess_row["total_sentences"] or 0)
        routed_sents = int(sess_row["total_routed_to_llm"] or 0)
        llm_saved_pct = round(100.0 * (1.0 - routed_sents / total_sents), 1) if total_sents > 0 else 0.0

        return {
            "total_sessions": int(sess_row["total_sessions"] or 0),
            "total_words": int(sess_row["total_words"] or 0),
            "avg_exec_time_ms": round(float(sess_row["avg_exec_time_ms"] or 0.0), 2),
            "total_sentences": total_sents,
            "total_routed_to_llm": routed_sents,
            "llm_offload_savings_pct": llm_saved_pct,
            "total_errors": int(decisions_row["total_errors"] or 0),
            "accepted_errors": int(decisions_row["accepted"] or 0),
            "rejected_errors": int(decisions_row["rejected"] or 0),
            "errors_by_type": {r["error_type"]: r["cnt"] for r in by_type},
            "errors_by_source": {r["source"]: r["cnt"] for r in by_source},
        }


init_db()
