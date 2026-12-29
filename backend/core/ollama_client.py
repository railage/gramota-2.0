"""Клиент локальной языковой модели (Ollama) для коррекции сложных предложений.

Поддерживает:
- строгий few-shot промпт, минимизирующий перефразирование у компактных моделей (1.5B–3B);
- проверку доступности сервера Ollama без падения всего API при отключённом демоне;
- in-memory LRU-кэш (и хук для внешнего кэша) по ключу (model, sentence).
"""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Callable, Dict, List, Optional, Tuple
import requests

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

SYSTEM_PROMPT = (
    "Ты — строгий корректор русского языка. "
    "Твоя единственная задача — исправить орфографические, грамматические и пунктуационные ошибки в одном предложении. "
    "ЗАПРЕЩЕНО: перефразировать текст, менять порядок слов, заменять специальные термины, добавлять пояснения или кавычки. "
    "Если ошибок нет, верни предложение полностью без изменений. "
    "Выводи ТОЛЬКО исправленное предложение."
)

FEW_SHOT_EXAMPLES = (
    "Примеры:\n"
    "Вход: Студент пришол на лекцыю и хочет научится писать код.\n"
    "Выход: Студент пришёл на лекцию и хочет научиться писать код.\n"
    "Вход: Согласно приказа ректора, занятия начнутся завтра.\n"
    "Выход: Согласно приказу ректора, занятия начнутся завтра.\n"
    "Вход: Если пойдет дождь мы останемся дома.\n"
    "Выход: Если пойдёт дождь, мы останемся дома.\n"
)


class OllamaCorrector:
    """Обёртка над REST API Ollama для точечной коррекции предложений."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout_sec: float = 45.0,
        cache_getter: Optional[Callable[[str, str], Optional[str]]] = None,
        cache_setter: Optional[Callable[[str, str, str], None]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec
        self._cache: Dict[Tuple[str, str], str] = {}
        self._cache_getter = cache_getter
        self._cache_setter = cache_setter

    def is_available(self, check_timeout: float = 1.5) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=check_timeout)
            return r.status_code == 200
        except Exception:
            return False

    def list_models(self) -> List[str]:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=2.0)
            if r.status_code == 200:
                return [
                    m.get("name", "")
                    for m in r.json().get("models", [])
                    if m.get("name") and "embedding" not in m.get("name", "").lower()
                ]
        except Exception:
            pass
        return []

    def correct_sentence(
        self,
        sentence: str,
        model: Optional[str] = None,
        use_cache: bool = True,
    ) -> Dict:
        """Отправляет одно предложение в Ollama и возвращает словарь результата."""
        active_model = model or self.model
        key = (active_model, sentence)
        if use_cache and key in self._cache:
            return {
                "ok": True,
                "model": active_model,
                "cached": True,
                "response": self._cache[key],
                "error": None,
            }
        if use_cache and self._cache_getter is not None:
            try:
                db_hit = self._cache_getter(active_model, sentence)
                if db_hit:
                    self._cache[key] = db_hit
                    return {
                        "ok": True,
                        "model": active_model,
                        "cached": True,
                        "response": db_hit,
                        "error": None,
                    }
            except Exception:
                pass

        prompt = f"{FEW_SHOT_EXAMPLES}\nВход: {sentence}\nВыход:"
        max_tokens = min(256, max(48, int(len(sentence) * 1.4)))

        try:
            r = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": active_model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": 0.0,
                        "top_p": 0.9,
                        "num_predict": max_tokens,
                    },
                },
                timeout=self.timeout_sec,
            )
            if r.status_code != 200:
                return {
                    "ok": False,
                    "model": active_model,
                    "cached": False,
                    "response": "",
                    "error": f"Ollama HTTP {r.status_code}",
                }
            content = (r.json().get("message", {}) or {}).get("content", "").strip()
            if use_cache and content:
                self._cache[key] = content
                if self._cache_setter is not None:
                    try:
                        self._cache_setter(active_model, sentence, content)
                    except Exception:
                        pass
            return {
                "ok": True,
                "model": active_model,
                "cached": False,
                "response": content,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "model": active_model,
                "cached": False,
                "response": "",
                "error": str(exc),
            }

    def unload_model(self, model: Optional[str] = None) -> None:
        """Выгружает модель из оперативной памяти (важно для систем с 8 ГБ ОЗУ при переключении моделей)."""
        target = model or self.model
        try:
            requests.post(
                f"{self.base_url}/api/chat",
                json={"model": target, "messages": [], "keep_alive": 0},
                timeout=5.0,
            )
        except Exception:
            pass
