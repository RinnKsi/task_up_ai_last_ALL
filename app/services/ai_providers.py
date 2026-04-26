from __future__ import annotations

import base64
import json
import re
import time
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any
from urllib import request as urllib_request
from urllib.error import HTTPError, URLError

from app.config import settings
from app.services import ai_support as ai_prompts
from app.services.ai_support import ai_timer


class BaseAIProvider(ABC):
    @abstractmethod
    def transcribe_audio(self, audio_bytes: bytes, filename: str, mime_type: str) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def parse_task_draft(self, raw_input: str, source_type: str = "text") -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def decompose_task(self, subject: str, description: str, complexity: str | None = None) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def generate_reminder(
        self,
        *,
        subject: str,
        description: str,
        urgency: str,
        anti_procrastination_mode: str,
        role: str,
        hours_left: int | None = None,
        tone_preference: str | None = None,
        estimated_time: int | None = None,
        history_note: str | None = None,
        quiet_hours: str | None = None,
        verbosity: str | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def generate_progress_insight(self, *, subject: str, status: str, progress_events: list[str]) -> dict[str, Any]:
        raise NotImplementedError

    def generate_progress_summary(self, *, period: str, stats: dict[str, Any]) -> dict[str, Any]:
        return {}

    def generate_smart_plan(self, *, free_window: str, quiet_hours: str, tasks: list[dict[str, Any]]) -> dict[str, Any]:
        return {}

    def generate_focus_support(self, *, stage: str, subject: str, description: str, minutes: int) -> dict[str, Any]:
        return {}

    def teacher_assist(self, *, raw_text: str, due_iso: str | None, class_name: str | None) -> dict[str, Any]:
        return {}

    def parent_insight(self, *, stats: dict[str, Any]) -> dict[str, Any]:
        return {}

    def ocr_image(self, image_bytes: bytes, mime_type: str) -> dict[str, Any]:
        return {}

    def polish_transcript(self, text: str) -> str:
        return text

    def task_help(self, *, subject: str, description: str, question: str) -> dict[str, Any]:
        return {}

    def suggest_homework_ideas(self, *, grade: int, subjects_ru: str, subject_keys: list[str] | None = None) -> dict[str, Any]:
        return {}


class OllamaProvider(BaseAIProvider):
    def transcribe_audio(self, audio_bytes: bytes, filename: str, mime_type: str) -> str | None:
        return None

    def _resolve_model_candidates(self) -> list[str]:
        preferred = (settings.ollama_model or "").strip()
        if preferred:
            return [preferred]
        candidates: list[str] = []
        try:
            req = urllib_request.Request(
                f"{settings.ollama_base_url.rstrip('/')}/api/tags",
                headers={"Content-Type": "application/json"},
                method="GET",
            )
            with urllib_request.urlopen(req, timeout=4) as response:
                body = response.read().decode("utf-8")
            parsed = json.loads(body) if body else {}
            models = parsed.get("models") if isinstance(parsed, dict) else []
            for item in (models or []):
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                if name and name not in candidates:
                    candidates.append(name)
        except Exception:
            pass
        return candidates if candidates else ["gemma3:4b"]

    def _active_model_name(self) -> str:
        return self._resolve_model_candidates()[0]

    @staticmethod
    def _gen_options(
        *,
        num_predict: int | None = None,
        temperature: float = 0.28,
        top_k: int = 32,
    ) -> dict[str, float | int]:
        default_np = max(160, int(settings.ollama_num_predict))
        np = int(num_predict) if num_predict is not None else default_np
        return {"num_predict": np, "temperature": float(temperature), "top_k": int(top_k)}

    def parse_task_draft(self, raw_input: str, source_type: str = "text") -> dict[str, Any]:
        prompt = (
            "Ты школьный AI-ассистент. Верни СТРОГО JSON с ключами: "
            "subject, title, description, due_at, priority, estimated_time, complexity, "
            "recommended_first_step, steps, confidence, tags. "
            "Требования: title должен быть простым и понятным для ученика; "
            "description короткая и четкая; если в тексте есть 'до завтра', 'послезавтра', "
            "'сегодня', 'к 19:00' — рассчитай due_at в ISO-формате локального времени; "
            "estimated_time в минутах (5..180); complexity: easy|medium|hard. "
            f"Текст задания: {raw_input}"
        )
        result = self._request_json(prompt)
        if not result:
            return {}
        return {
            "source_type": source_type,
            "subject": result.get("subject"),
            "description": result.get("description"),
            "due_at": result.get("due_at"),
            "priority": result.get("priority", "medium"),
            "estimated_time": result.get("estimated_time", 25),
            "complexity": result.get("complexity", "medium"),
            "recommended_first_step": result.get("recommended_first_step"),
            "title": result.get("title"),
            "tags": result.get("tags", []),
            "steps": result.get("steps", []),
            "confidence": float(result.get("confidence", 0.72)),
            "model": result.get("model") or self._active_model_name(),
            "raw_input": raw_input,
        }

    def decompose_task(self, subject: str, description: str, complexity: str | None = None) -> dict[str, Any]:
        prompt = (
            "Разбей задачу на 3-7 шагов. Верни JSON: steps (массив строк), confidence. "
            f"Предмет: {subject}. Описание: {description}. Сложность: {complexity or 'unknown'}"
        )
        result = self._request_json(prompt) or {}
        return {
            "steps": result.get("steps", []),
            "confidence": float(result.get("confidence", 0.6)),
            "model": result.get("model") or self._active_model_name(),
        }

    def generate_reminder(
        self,
        *,
        subject: str,
        description: str,
        urgency: str,
        anti_procrastination_mode: str,
        role: str,
        hours_left: int | None = None,
        tone_preference: str | None = None,
        estimated_time: int | None = None,
        history_note: str | None = None,
        quiet_hours: str | None = None,
        verbosity: str | None = None,
    ) -> dict[str, Any]:
        prompt = (
            "Сгенерируй короткое напоминание на русском. Верни JSON: message, tone. "
            f"subject={subject}; description={description}; urgency={urgency}; "
            f"mode={anti_procrastination_mode}; role={role}; hours_left={hours_left}; "
            f"tone_preference={tone_preference}; estimated_time={estimated_time}"
        )
        result = self._request_json(prompt) or {}
        return {
            "message": result.get("message"),
            "tone": result.get("tone", "neutral"),
            "model": result.get("model") or self._active_model_name(),
        }

    def generate_progress_insight(
        self,
        *,
        subject: str,
        status: str,
        progress_events: list[str],
    ) -> dict[str, Any]:
        prompt = (
            "Дай краткий insight по прогрессу ученика. Верни JSON: insight, recommendation. "
            f"subject={subject}; status={status}; events={progress_events}"
        )
        result = self._request_json(prompt) or {}
        return {
            "insight": result.get("insight"),
            "recommendation": result.get("recommendation"),
            "model": result.get("model") or self._active_model_name(),
        }

    def polish_transcript(self, text: str) -> str:
        clean_input = (text or "").strip()
        if not clean_input:
            return ""
        prompt = (
            "Ты редактор распознанной речи школьных заданий. "
            "Исправь пунктуацию и очевидные речевые оговорки, сохраняя исходный смысл. "
            "Не добавляй новых фактов. Верни строго JSON: {\"text\":\"...\"}. "
            f"Текст: {clean_input}"
        )
        result = self._request_json(prompt) or {}
        polished = (result.get("text") or "").strip()
        return polished if polished else clean_input

    def task_help(self, *, subject: str, description: str, question: str) -> dict[str, Any]:
        self.last_chat_error = {"kind": "ok", "message": ""}

        short_desc = (description or "")[:150]
        user_prompt = (
            f"{subject}. {short_desc}. "
            f"Вопрос: {question}. Ответь кратко по-русски."
        )
        text_response = self._request_chat_fast(user_prompt=user_prompt)
        if text_response:
            parsed_steps = self._extract_steps(text_response)
            cleaned_answer = self._strip_steps_from_answer(text_response).strip() or text_response.strip()
            return {
                "answer": cleaned_answer,
                "steps": parsed_steps[:6],
                "confidence": 0.68,
                "model": self._active_model_name(),
            }

        self.last_chat_error = {
            "kind": "unavailable",
            "message": "Ollama не вернул ответ. Проверьте, что сервис запущен и модель загружена.",
        }
        return {
            "answer": "",
            "steps": [],
            "confidence": 0.0,
            "model": self._active_model_name(),
        }

    def _request_chat_fast(self, *, user_prompt: str) -> str | None:
        """Chat request optimised for speed: single user message, low num_predict."""
        timeout = max(10, settings.ollama_timeout)
        for model_name in self._resolve_model_candidates():
            payload = json.dumps(
                {
                    "model": model_name,
                    "stream": False,
                    "options": self._gen_options(num_predict=80, temperature=0.18, top_k=20),
                    "messages": [
                        {"role": "user", "content": user_prompt},
                    ],
                }
            ).encode("utf-8")
            req = urllib_request.Request(
                f"{settings.ollama_base_url.rstrip('/')}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib_request.urlopen(req, timeout=timeout) as response:
                    body = response.read().decode("utf-8")
                parsed = json.loads(body)
                message = parsed.get("message") if isinstance(parsed, dict) else {}
                text = ""
                if isinstance(message, dict):
                    text = str(message.get("content") or "").strip()
                if text:
                    return text
            except Exception:
                continue
        return None

    def _request_chat_text(self, *, system_prompt: str, user_prompt: str) -> str | None:
        for model_name in self._resolve_model_candidates():
            chat_np = min(260, max(120, int(settings.ollama_num_predict) - 60))
            payload = json.dumps(
                {
                    "model": model_name,
                    "stream": False,
                    "options": self._gen_options(num_predict=chat_np, temperature=0.22, top_k=24),
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
            ).encode("utf-8")
            req = urllib_request.Request(
                f"{settings.ollama_base_url.rstrip('/')}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib_request.urlopen(req, timeout=max(4, min(10, settings.ollama_timeout))) as response:
                    body = response.read().decode("utf-8")
                parsed = json.loads(body)
                message = parsed.get("message") if isinstance(parsed, dict) else {}
                text = ""
                if isinstance(message, dict):
                    text = str(message.get("content") or "").strip()
                if text:
                    return text
            except Exception:
                continue
        return None

    def suggest_homework_ideas(
        self, *, grade: int, subjects_ru: str, subject_keys: list[str] | None = None
    ) -> dict[str, Any]:
        keys_txt = ""
        if subject_keys:
            keys_txt = f" Коды предметов (поле subject_key в JSON — только из этого списка): {', '.join(subject_keys)}."
        prompt = (
            f"Российская школа, класс {int(grade)}. "
            f"Учитель ведёт ТОЛЬКО эти предметы — не предлагай другие дисциплины: {subjects_ru}.{keys_txt} "
            "На каждый перечисленный предмет дай 1–2 короткие идеи ДЗ (без перегруза). "
            'Верни СТРОГО JSON: {"items":[{"subject_key":"код или пусто","subject":"точно как в списке предметов выше",'
            '"title":"кратко","idea":"1-2 предложения"}], "note":"один совет учителю"}. '
            "Поле subject должно совпадать с одним из названий предметов учителя."
        )
        hw_cap = min(420, max(300, int(settings.ollama_num_predict) + 60))
        data = self._request_json_with_options(
            prompt, num_predict=hw_cap, temperature=0.35, timeout=min(16, max(8, settings.ollama_timeout))
        )
        if not data:
            return {}
        items = data.get("items")
        if not isinstance(items, list):
            return {}
        clean = []
        for it in items[:12]:
            if not isinstance(it, dict):
                continue
            clean.append(
                {
                    "subject_key": str(it.get("subject_key") or "").strip(),
                    "subject": str(it.get("subject") or "").strip() or "Предмет",
                    "title": str(it.get("title") or "").strip() or "Задание",
                    "idea": str(it.get("idea") or "").strip(),
                }
            )
        return {
            "items": [x for x in clean if x.get("idea")],
            "note": str(data.get("note") or "").strip(),
            "model": data.get("model") or self._active_model_name(),
        }

    def _request_json_with_options(
        self,
        prompt: str,
        *,
        num_predict: int = 400,
        temperature: float = 0.35,
        timeout: int = 14,
    ) -> dict[str, Any] | None:
        for model_name in self._resolve_model_candidates():
            payload = json.dumps(
                {
                    "model": model_name,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "options": self._gen_options(num_predict=num_predict, temperature=temperature),
                }
            ).encode("utf-8")
            req = urllib_request.Request(
                f"{settings.ollama_base_url.rstrip('/')}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib_request.urlopen(req, timeout=timeout) as response:
                    body = response.read().decode("utf-8")
                parsed = json.loads(body)
                response_json = parsed.get("response")
                if not response_json:
                    continue
                try:
                    data = json.loads(response_json)
                except Exception:
                    start = response_json.find("{")
                    end = response_json.rfind("}")
                    if start >= 0 and end > start:
                        data = json.loads(response_json[start : end + 1])
                    else:
                        continue
                if isinstance(data, dict):
                    data["model"] = model_name
                    return data
            except Exception:
                continue
        return None

    def ocr_cleanup(self, raw_ocr_text: str) -> dict[str, Any] | None:
        text = (raw_ocr_text or "").strip()[:2500]
        if not text or len(text) < 6:
            return None
        prompt = (
            "Ты школьный AI-ассистент. Тебе дан сырой текст, полученный с фото задания (OCR). "
            "Текст может содержать мусор, обрезки, ошибки распознавания. "
            "Твоя задача: восстановить оригинальный смысл задания и вернуть JSON.\n"
            "Верни СТРОГО JSON без markdown:\n"
            '{"subject":"предмет","cleaned_text":"чистый текст задания (без мусора OCR)",'
            '"title":"краткий заголовок задания до 70 символов",'
            '"description":"полная и правильная формулировка задания",'
            '"confidence":0.8}\n'
            "Правила:\n"
            "- Не выдумывай: бери только то, что есть в тексте\n"
            "- Исправь очевидные опечатки OCR (пропущенные буквы, склеенные слова)\n"
            "- Если текст — математика, сохраняй формулы\n"
            "- cleaned_text = текст задания без OCR-артефактов\n"
            f"Сырой OCR-текст:\n{text}"
        )
        tlim = max(3, min(8, int(settings.ollama_timeout) // 2))
        np = max(200, min(380, int(settings.ollama_num_predict) + 40))
        return self._request_json_budget(prompt, timeout_sec=tlim, num_predict=np)

    def one_shot_ingest_preview(self, raw_text: str) -> dict[str, Any] | None:
        text = (raw_text or "").strip()[:3800]
        if not text:
            return None
        prompt = (
            "Школьное задание. Верни только компактный JSON (без markdown): "
            '{"subject":"","title":"","description":"","due_at":"ISO или пусто",'
            '"priority":"medium","estimated_time":25,"complexity":"medium",'
            '"recommended_first_step":"одна строка",'
            '"steps":["3-5 очень коротких шагов"],'
            '"confidence":0.75,"tags":[],"student_preview":"одна строка что увидит ученик",'
            '"warnings":["0-2 предупреждения учителю или []"]}. '
            "Будь кратким. Текст:\n"
            f"{text}"
        )
        tlim = max(2, min(int(settings.ollama_ingest_timeout_sec), int(settings.ollama_timeout)))
        np = max(200, min(300, int(settings.ollama_num_predict) + 24))
        return self._request_json_budget(prompt, timeout_sec=tlim, num_predict=np)

    def _request_json_budget(self, prompt: str, *, timeout_sec: int, num_predict: int) -> dict[str, Any] | None:
        for model_name in self._resolve_model_candidates():
            payload = json.dumps(
                {
                    "model": model_name,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "options": self._gen_options(num_predict=num_predict, temperature=0.16, top_k=24),
                }
            ).encode("utf-8")
            req = urllib_request.Request(
                f"{settings.ollama_base_url.rstrip('/')}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib_request.urlopen(req, timeout=max(2, int(timeout_sec))) as response:
                    body = response.read().decode("utf-8")
                parsed = json.loads(body)
                response_json = parsed.get("response")
                if not response_json:
                    continue
                try:
                    data = json.loads(response_json)
                except Exception:
                    start = response_json.find("{")
                    end = response_json.rfind("}")
                    if start >= 0 and end > start:
                        data = json.loads(response_json[start : end + 1])
                    else:
                        continue
                if isinstance(data, dict):
                    data["model"] = model_name
                    return data
            except Exception:
                continue
        return None

    def _request_json(self, prompt: str) -> dict[str, Any] | None:
        for model_name in self._resolve_model_candidates():
            payload = json.dumps(
                {
                    "model": model_name,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "options": self._gen_options(),
                }
            ).encode("utf-8")
            req = urllib_request.Request(
                f"{settings.ollama_base_url.rstrip('/')}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib_request.urlopen(req, timeout=max(3, min(12, settings.ollama_timeout))) as response:
                    body = response.read().decode("utf-8")
                parsed = json.loads(body)
                response_json = parsed.get("response")
                if not response_json:
                    continue
                try:
                    data = json.loads(response_json)
                except Exception:
                    start = response_json.find("{")
                    end = response_json.rfind("}")
                    if start >= 0 and end > start:
                        data = json.loads(response_json[start : end + 1])
                    else:
                        continue
                if isinstance(data, dict):
                    data["model"] = model_name
                    return data
            except Exception:
                continue
        return None

    def _request_text(self, prompt: str) -> str | None:
        text_np = min(520, max(200, int(settings.ollama_num_predict) + 120))
        for model_name in self._resolve_model_candidates():
            payload = json.dumps(
                {
                    "model": model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": self._gen_options(num_predict=text_np, temperature=0.32),
                }
            ).encode("utf-8")
            req = urllib_request.Request(
                f"{settings.ollama_base_url.rstrip('/')}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib_request.urlopen(req, timeout=max(3, settings.ollama_timeout)) as response:
                    body = response.read().decode("utf-8")
                parsed = json.loads(body)
                text = (parsed.get("response") or "").strip()
                if text:
                    return text
            except Exception:
                continue
        return None

    def _extract_steps(self, text: str) -> list[str]:
        steps: list[str] = []
        for raw in (text or "").splitlines():
            line = raw.strip()
            if not line:
                continue
            if re.match(r"^(\d+[\).]|[-*•])\s+", line):
                item = re.sub(r"^(\d+[\).]|[-*•])\s+", "", line).strip()
                if item:
                    steps.append(item)
        return steps

    def _strip_steps_from_answer(self, text: str) -> str:
        lines = (text or "").splitlines()
        head: list[str] = []
        for raw in lines:
            line = raw.strip()
            if re.match(r"^(\d+[\).]|[-*•])\s+", line):
                break
            head.append(raw)
        return "\n".join(head).strip()


class OpenAIProvider(BaseAIProvider):
    last_stt_error: dict[str, Any] = {}
    last_chat_error: dict[str, Any] = {}

    @staticmethod
    def _build_opener() -> Any:
        proxy = (settings.openai_proxy_url or "").strip()
        if not proxy:
            return urllib_request.urlopen
        handler = urllib_request.ProxyHandler({"http": proxy, "https": proxy})
        opener = urllib_request.build_opener(handler)
        def _open(req, timeout=None):
            return opener.open(req, timeout=timeout)
        return _open

    def transcribe_audio(self, audio_bytes: bytes, filename: str, mime_type: str) -> str | None:
        with ai_timer("transcribe_audio", provider="openai") as t:
            t.model = f"openai:{settings.openai_transcribe_model}"
            if not settings.openai_api_key:
                t.status = "fallback"
                t.extra["reason"] = "no_api_key"
                OpenAIProvider.last_stt_error = {
                    "kind": "no_key",
                    "code": None,
                    "message": "Не настроен OPENAI_API_KEY в .env.",
                    "body_preview": "",
                }
                return None
            boundary = "----SmartTrackerBoundary7MA4YWxkTrZu0gW"
            body = bytearray()

            def add_field(name: str, value: str) -> None:
                body.extend(f"--{boundary}\r\n".encode("utf-8"))
                body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
                body.extend(value.encode("utf-8"))
                body.extend(b"\r\n")

            body.extend(f"--{boundary}\r\n".encode("utf-8"))
            body.extend(
                f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode("utf-8")
            )
            body.extend(f"Content-Type: {mime_type or 'audio/ogg'}\r\n\r\n".encode("utf-8"))
            body.extend(audio_bytes)
            body.extend(b"\r\n")
            add_field("model", settings.openai_transcribe_model)
            add_field("response_format", "json")
            add_field("language", "ru")
            body.extend(f"--{boundary}--\r\n".encode("utf-8"))

            headers = {
                "Authorization": f"Bearer {settings.openai_api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            }
            try:
                req = urllib_request.Request(
                    "https://api.openai.com/v1/audio/transcriptions",
                    data=bytes(body),
                    headers=headers,
                    method="POST",
                )
                _open = self._build_opener()
                with _open(req, timeout=settings.openai_timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                text = (payload.get("text") or "").strip()
                if not text:
                    t.status = "fallback"
                    t.extra["reason"] = "empty_text"
                    OpenAIProvider.last_stt_error = {
                        "kind": "empty",
                        "code": None,
                        "message": "OpenAI вернул пустой текст. Попробуйте записать чётче и громче.",
                        "body_preview": "",
                    }
                    return None
                OpenAIProvider.last_stt_error = {
                    "kind": "ok",
                    "code": 200,
                    "message": "",
                    "body_preview": "",
                }
                t.extra["len"] = len(text)
                return text
            except HTTPError as e:
                t.status = "error"
                t.extra["reason"] = f"http_{e.code}"
                body_text = ""
                try:
                    body_text = e.read().decode("utf-8", errors="replace")
                except Exception:
                    body_text = ""
                t.extra["http_body_preview"] = body_text[:300]
                api_msg = ""
                try:
                    parsed = json.loads(body_text) if body_text else {}
                    err_obj = parsed.get("error") if isinstance(parsed, dict) else {}
                    if isinstance(err_obj, dict):
                        api_msg = str(err_obj.get("message") or "")
                except Exception:
                    api_msg = ""
                if e.code in (401, 403):
                    human = "OpenAI отклонил ключ (401/403). Проверьте OPENAI_API_KEY и доступ к Whisper."
                elif e.code == 429:
                    human = "OpenAI лимит/квота (429). Подождите минуту или пополните баланс."
                elif e.code == 400:
                    human = "OpenAI отклонил аудио (400). Проверьте формат/длительность."
                elif 500 <= e.code <= 599:
                    human = f"OpenAI недоступен ({e.code}). Повторите попытку через минуту."
                else:
                    human = f"OpenAI HTTP {e.code}. Проверьте настройки."
                if api_msg:
                    human = f"{human} — {api_msg[:140]}"
                OpenAIProvider.last_stt_error = {
                    "kind": "http",
                    "code": e.code,
                    "message": human,
                    "body_preview": body_text[:300],
                }
                return None
            except URLError as e:
                t.status = "error"
                t.extra["reason"] = "url_error"
                OpenAIProvider.last_stt_error = {
                    "kind": "url",
                    "code": None,
                    "message": "Не удалось подключиться к OpenAI. Проверьте интернет и прокси.",
                    "body_preview": str(getattr(e, "reason", ""))[:200],
                }
                return None
            except Exception as e:
                t.status = "error"
                t.extra["reason"] = type(e).__name__
                OpenAIProvider.last_stt_error = {
                    "kind": "other",
                    "code": None,
                    "message": f"Сбой распознавания: {type(e).__name__}.",
                    "body_preview": str(e)[:200],
                }
                return None

    def parse_task_draft(self, raw_input: str, source_type: str = "text") -> dict[str, Any]:
        with ai_timer("parse_task_draft", provider="openai") as t:
            t.model = f"openai:{settings.openai_model}"
            today_iso = datetime.now(UTC).replace(tzinfo=None).date().isoformat()
            user_prompt = ai_prompts.build_parse_task_user(raw_input, source_type, today_iso)
            result = self._chat_json(ai_prompts.PARSE_TASK_SYSTEM, user_prompt)
            if not result:
                t.status = "fallback"
                return {}
            result["model"] = t.model
            result["source_type"] = source_type
            result["raw_input"] = raw_input
            return result

    def decompose_task(self, subject: str, description: str, complexity: str | None = None) -> dict[str, Any]:
        with ai_timer("decompose_task", provider="openai") as t:
            t.model = f"openai:{settings.openai_model}"
            result = self._chat_json(
                ai_prompts.DECOMPOSE_SYSTEM,
                ai_prompts.build_decompose_user(subject, description, complexity),
            )
            if not result:
                t.status = "fallback"
                return {}
            result["model"] = t.model
            return result

    def generate_reminder(
        self,
        *,
        subject: str,
        description: str,
        urgency: str,
        anti_procrastination_mode: str,
        role: str,
        hours_left: int | None = None,
        tone_preference: str | None = None,
        estimated_time: int | None = None,
        history_note: str | None = None,
        quiet_hours: str | None = None,
        verbosity: str | None = None,
    ) -> dict[str, Any]:
        with ai_timer("generate_reminder", provider="openai") as t:
            t.model = f"openai:{settings.openai_model}"
            user_prompt = ai_prompts.build_reminder_user(
                subject=subject,
                description=description,
                urgency=urgency,
                anti_procrastination_mode=anti_procrastination_mode,
                role=role,
                hours_left=hours_left,
                tone_preference=tone_preference,
                estimated_time=estimated_time,
                history_note=history_note,
                quiet_hours=quiet_hours,
                verbosity=verbosity,
            )
            result = self._chat_json(ai_prompts.REMINDER_SYSTEM, user_prompt)
            if not result:
                t.status = "fallback"
                return {}
            result["model"] = t.model
            return result

    def generate_progress_insight(
        self,
        *,
        subject: str,
        status: str,
        progress_events: list[str],
    ) -> dict[str, Any]:
        with ai_timer("generate_progress_insight", provider="openai") as t:
            t.model = f"openai:{settings.openai_model}"
            result = self._chat_json(
                ai_prompts.INSIGHT_SYSTEM,
                ai_prompts.build_insight_user(subject, status, progress_events),
            )
            if not result:
                t.status = "fallback"
                return {}
            result["model"] = t.model
            return result

    def generate_progress_summary(self, *, period: str, stats: dict[str, Any]) -> dict[str, Any]:
        with ai_timer("generate_progress_summary", provider="openai") as t:
            t.model = f"openai:{settings.openai_model}"
            result = self._chat_json(
                ai_prompts.SUMMARY_SYSTEM,
                ai_prompts.build_summary_user(period, stats),
            )
            if not result:
                t.status = "fallback"
                return {}
            result["model"] = t.model
            return result

    def generate_smart_plan(
        self,
        *,
        free_window: str,
        quiet_hours: str,
        tasks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        with ai_timer("generate_smart_plan", provider="openai") as t:
            t.model = f"openai:{settings.openai_model}"
            result = self._chat_json(
                ai_prompts.PLAN_SYSTEM,
                ai_prompts.build_plan_user(free_window, quiet_hours, tasks),
            )
            if not result:
                t.status = "fallback"
                return {}
            result["model"] = t.model
            return result

    def generate_focus_support(
        self,
        *,
        stage: str,
        subject: str,
        description: str,
        minutes: int,
    ) -> dict[str, Any]:
        with ai_timer("generate_focus_support", provider="openai") as t:
            t.model = f"openai:{settings.openai_model}"
            result = self._chat_json(
                ai_prompts.FOCUS_SYSTEM,
                ai_prompts.build_focus_user(stage, subject, description, minutes),
            )
            if not result:
                t.status = "fallback"
                return {}
            result["model"] = t.model
            return result

    def teacher_assist(self, *, raw_text: str, due_iso: str | None, class_name: str | None) -> dict[str, Any]:
        with ai_timer("teacher_assist", provider="openai") as t:
            t.model = f"openai:{settings.openai_model}"
            result = self._chat_json(
                ai_prompts.TEACHER_ASSIST_SYSTEM,
                ai_prompts.build_teacher_assist_user(raw_text, due_iso, class_name),
            )
            if not result:
                t.status = "fallback"
                return {}
            result["model"] = t.model
            return result

    def parent_insight(self, *, stats: dict[str, Any]) -> dict[str, Any]:
        with ai_timer("parent_insight", provider="openai") as t:
            t.model = f"openai:{settings.openai_model}"
            result = self._chat_json(
                ai_prompts.PARENT_INSIGHT_SYSTEM,
                ai_prompts.build_parent_insight_user(stats),
            )
            if not result:
                t.status = "fallback"
                return {}
            result["model"] = t.model
            return result

    def ocr_image(self, image_bytes: bytes, mime_type: str) -> dict[str, Any]:
        with ai_timer("ocr_image", provider="openai") as t:
            t.model = f"openai:{settings.openai_model}"
            if not settings.openai_api_key:
                t.status = "fallback"
                t.extra["reason"] = "no_api_key"
                return {}
            if not image_bytes:
                t.status = "fallback"
                t.extra["reason"] = "empty_image"
                return {}
            b64 = base64.b64encode(image_bytes).decode("ascii")
            data_url = f"data:{mime_type or 'image/jpeg'};base64,{b64}"
            payload = {
                "model": settings.openai_model,
                "messages": [
                    {"role": "system", "content": ai_prompts.OCR_SYSTEM},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Распознай текст задания с фото."},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ],
                "temperature": 0.1,
                "max_tokens": 600,
                "response_format": {"type": "json_object"},
            }
            result = self._post_chat_completions(payload)
            if not result:
                t.status = "fallback"
                return {}
            result["model"] = t.model
            return result

    def task_help(self, *, subject: str, description: str, question: str) -> dict[str, Any]:
        with ai_timer("task_help", provider="openai") as t:
            t.model = f"openai:{settings.openai_model}"
            system = (
                "Ты помощник ученика. Объясняй просто, без воды, с понятными шагами. "
                "Верни JSON: answer (строка), steps (массив до 6), confidence (0..1)."
            )
            user = f"Предмет: {subject}\nЗадание: {description}\nВопрос: {question}"
            result = self._chat_json(system, user)
            if not result:
                t.status = "fallback"
                return {}
            result["model"] = t.model
            return result

    def suggest_homework_ideas(
        self, *, grade: int, subjects_ru: str, subject_keys: list[str] | None = None
    ) -> dict[str, Any]:
        if not settings.openai_api_key:
            return {}
        keys_line = ""
        if subject_keys:
            keys_line = f" Коды предметов (subject_key только из): {', '.join(subject_keys)}."
        system = (
            "Ты методист для школы РФ. Учитель ведёт только перечисленные предметы — не добавляй другие. "
            'Верни JSON: {"items":[{"subject_key":"код","subject":"как в списке","title":"строка","idea":"1-2 предложения"}],'
            '"note":"строка"}.'
        )
        user = (
            f"Класс {max(1, min(11, int(grade)))}. Предметы (только они): {subjects_ru}.{keys_line} "
            "По каждому предмету 1–2 идеи ДЗ, без перегруза."
        )
        payload = {
            "model": settings.openai_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.35,
            "max_tokens": min(500, settings.openai_max_output_tokens),
            "response_format": {"type": "json_object"},
        }
        raw = self._post_chat_completions(payload) or {}
        items = raw.get("items")
        if not isinstance(items, list):
            return {}
        clean = []
        for it in items[:12]:
            if not isinstance(it, dict):
                continue
            clean.append(
                {
                    "subject_key": str(it.get("subject_key") or "").strip(),
                    "subject": str(it.get("subject") or "").strip() or "Предмет",
                    "title": str(it.get("title") or "").strip() or "Задание",
                    "idea": str(it.get("idea") or "").strip(),
                }
            )
        return {
            "items": [x for x in clean if x.get("idea")],
            "note": str(raw.get("note") or "").strip(),
            "model": raw.get("model") or settings.openai_model,
        }

    def _chat_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        if not settings.openai_api_key:
            return None
        payload = {
            "model": settings.openai_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": settings.openai_temperature,
            "max_tokens": settings.openai_max_output_tokens,
            "response_format": {"type": "json_object"},
        }
        return self._post_chat_completions(payload)

    def _post_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        headers = {
            "Authorization": f"Bearer {settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        attempts = max(1, settings.openai_retry_count)
        last_err: dict[str, Any] | None = None
        for attempt in range(attempts):
            try:
                req = urllib_request.Request(
                    "https://api.openai.com/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                _open = self._build_opener()
                with _open(req, timeout=settings.openai_timeout) as response:
                    body = response.read().decode("utf-8")
                parsed = json.loads(body)
                content = (
                    parsed.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                if not content:
                    OpenAIProvider.last_chat_error = {
                        "kind": "empty",
                        "code": None,
                        "message": "OpenAI вернул пустой ответ.",
                        "body_preview": body[:200] if body else "",
                    }
                    return None
                OpenAIProvider.last_chat_error = {"kind": "ok", "code": 200, "message": "", "body_preview": ""}
                return json.loads(content)
            except HTTPError as e:
                body_text = ""
                try:
                    body_text = e.read().decode("utf-8", errors="replace")
                except Exception:
                    body_text = ""
                api_code = ""
                api_msg = ""
                try:
                    parsed_err = json.loads(body_text) if body_text else {}
                    err_obj = parsed_err.get("error") if isinstance(parsed_err, dict) else {}
                    if isinstance(err_obj, dict):
                        api_code = str(err_obj.get("code") or "")
                        api_msg = str(err_obj.get("message") or "")
                except Exception:
                    api_code = api_msg = ""
                if e.code == 403 and "country" in (api_code.lower() + api_msg.lower()):
                    human = (
                        "OpenAI недоступен из вашего региона (403 unsupported_country). "
                        "Включите VPN или пропишите OPENAI_PROXY_URL в .env."
                    )
                elif e.code in (401, 403):
                    human = "OpenAI отклонил ключ (401/403). Проверьте OPENAI_API_KEY."
                elif e.code == 429:
                    human = "OpenAI лимит/квота (429). Подождите минуту."
                elif e.code == 400:
                    human = "OpenAI отклонил запрос (400). Возможно, превышен контекст."
                elif 500 <= e.code <= 599:
                    human = f"OpenAI недоступен ({e.code}). Повторите через минуту."
                else:
                    human = f"OpenAI HTTP {e.code}."
                if api_msg:
                    human = f"{human} — {api_msg[:160]}"
                last_err = {"kind": "http", "code": e.code, "message": human, "body_preview": body_text[:300]}
                if 400 <= e.code < 500 and e.code != 429:
                    OpenAIProvider.last_chat_error = last_err
                    return None
            except URLError as e:
                last_err = {
                    "kind": "url",
                    "code": None,
                    "message": "Не удалось подключиться к OpenAI. Проверьте интернет/прокси.",
                    "body_preview": str(getattr(e, "reason", ""))[:200],
                }
            except Exception as e:
                last_err = {
                    "kind": "other",
                    "code": None,
                    "message": f"Сбой AI: {type(e).__name__}.",
                    "body_preview": str(e)[:200],
                }
            if attempt < attempts - 1:
                time.sleep(0.4 * (attempt + 1))
                continue
        if last_err:
            OpenAIProvider.last_chat_error = last_err
        return None


def get_ai_provider() -> BaseAIProvider:
    name = (settings.ai_provider or "openai").lower().strip()
    if name == "ollama":
        return OllamaProvider()
    return OpenAIProvider()
