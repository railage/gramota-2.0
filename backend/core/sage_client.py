"""Клиент специализированной российской модели коррекции SAGE (FredT5-distilled-95M).

В отличие от универсальных LLM в Ollama, модель ai-forever/sage-fredt5-distilled-95m
специально обучена на русских корпусах опечаток и грамматики (95M параметров),
запускается целиком на CPU и хранится локально в backend/cache/hf.
"""

from __future__ import annotations

import os
import threading
from typing import Callable, Dict, Optional, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_HF_CACHE = os.path.join(BACKEND_DIR, "cache", "hf")
SAGE_MODEL_ID = "ai-forever/sage-fredt5-distilled-95m"
SAGE_MODEL_ALIAS = "sage-fredt5-95m"


class SageCorrector:
    """Ленивая обёртка над T5-моделью коррекции русского текста с кэшированием."""

    def __init__(
        self,
        model_id: str = SAGE_MODEL_ID,
        cache_dir: str = DEFAULT_HF_CACHE,
        cache_getter: Optional[Callable[[str, str], Optional[str]]] = None,
        cache_setter: Optional[Callable[[str, str, str], None]] = None,
    ) -> None:
        self.model_id = model_id
        self.model = SAGE_MODEL_ALIAS
        self.cache_dir = cache_dir
        self._cache: Dict[Tuple[str, str], str] = {}
        self._cache_getter = cache_getter
        self._cache_setter = cache_setter
        self._lock = threading.Lock()
        self._tokenizer = None
        self._nn_model = None
        self._load_failed = False

    def has_local_weights(self) -> bool:
        """Проверяет наличие локально сохранённого кэша модели без загрузки весов в RAM."""
        hub_dir = os.path.join(self.cache_dir, "hub", "models--ai-forever--sage-fredt5-distilled-95m")
        return os.path.isdir(hub_dir)

    def is_available(self) -> bool:
        if self._nn_model is not None:
            return True
        if self._load_failed:
            return False
        if not self.has_local_weights():
            return False
        import importlib.util

        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("transformers") is not None
        )

    def _ensure_loaded(self) -> bool:
        if self._nn_model is not None and self._tokenizer is not None:
            return True
        if self._load_failed:
            return False
        with self._lock:
            if self._nn_model is not None and self._tokenizer is not None:
                return True
            try:
                os.environ.setdefault("HF_HOME", self.cache_dir)
                import torch  # noqa: F401
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                local_only = self.has_local_weights()
                tok = AutoTokenizer.from_pretrained(
                    self.model_id,
                    cache_dir=os.path.join(self.cache_dir, "hub"),
                    local_files_only=local_only,
                )
                mdl = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_id,
                    cache_dir=os.path.join(self.cache_dir, "hub"),
                    local_files_only=local_only,
                )
                mdl.eval()
                self._tokenizer = tok
                self._nn_model = mdl
                return True
            except Exception:
                self._load_failed = True
                return False

    def correct_sentence(
        self,
        sentence: str,
        model: Optional[str] = None,
        use_cache: bool = True,
    ) -> Dict:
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

        if not self._ensure_loaded():
            return {
                "ok": False,
                "model": active_model,
                "cached": False,
                "response": "",
                "error": "Модель sage-fredt5-95m не загружена или отсутствуют зависимости PyTorch/Transformers",
            }

        try:
            import torch

            inputs = self._tokenizer(
                sentence,
                max_length=256,
                truncation=True,
                return_tensors="pt",
            )
            max_new = min(280, max(32, int(inputs["input_ids"].size(1) * 1.45)))
            with torch.inference_mode():
                outputs = self._nn_model.generate(
                    **inputs,
                    max_length=None,
                    max_new_tokens=max_new,
                    use_cache=True,
                )
            content = self._tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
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
