"""Логи вызовов, промпты, нормализация JSON-ответов моделей."""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import UTC, datetime
from typing import Any

from app.config import settings


_LOG_DIR = "logs"
_LOG_FILE = os.path.join(_LOG_DIR, "ai.log")
_LOCK = threading.Lock()
_ENABLED = True


def _safe_prepare() -> None:
    global _ENABLED
    try:
        os.makedirs(_LOG_DIR, exist_ok=True)
    except Exception:
        _ENABLED = False


_safe_prepare()


def log_ai_event(
    *,
    operation: str,
    status: str,
    provider: str | None = None,
    model: str | None = None,
    latency_ms: int | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    if not _ENABLED:
        return
    payload = {
        "ts": datetime.now(UTC).replace(tzinfo=None).isoformat(),
        "operation": operation,
        "status": status,
        "provider": provider or settings.ai_provider,
        "model": model,
        "latency_ms": latency_ms,
    }
    if extra:
        safe_extra: dict[str, Any] = {}
        for k, v in extra.items():
            if k in {"api_key", "authorization", "token", "headers", "audio", "image"}:
                continue
            try:
                json.dumps(v, ensure_ascii=False)
                safe_extra[k] = v
            except Exception:
                safe_extra[k] = str(v)[:200]
        payload["extra"] = safe_extra
    try:
        with _LOCK:
            with open(_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass


class ai_timer:

    def __init__(self, operation: str, provider: str | None = None) -> None:
        self.operation = operation
        self.provider = provider or settings.ai_provider
        self.model: str | None = None
        self.status: str = "ok"
        self.extra: dict[str, Any] = {}
        self._start = 0.0

    def __enter__(self) -> "ai_timer":
        self._start = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        latency_ms = int((time.monotonic() - self._start) * 1000)
        if exc is not None:
            self.status = "error"
            self.extra.setdefault("error_type", exc_type.__name__ if exc_type else "unknown")
        log_ai_event(
            operation=self.operation,
            status=self.status,
            provider=self.provider,
            model=self.model,
            latency_ms=latency_ms,
            extra=self.extra,
        )


PARSE_TASK_SYSTEM = (
    "Ты сервис структурирования школьных заданий. "
    "Отвечай только строго валидным JSON (RU). "
    "Обязательные ключи: subject (строка, короткое название предмета, с заглавной), "
    "title (короткий заголовок 3-6 слов), description (полная суть задачи), "
    "due_at (ISO-строка или null), priority (low|medium|high|urgent), "
    "estimated_time (целые минуты, 5..180), complexity (easy|medium|hard), "
    "tags (массив из 0..5 коротких тегов), recommended_first_step (строка, 1 предложение), "
    "steps (массив 0..5 коротких шагов), confidence (float 0..1). "
    "Если поле неизвестно — давай разумный дефолт, не null (кроме due_at). "
    "Не добавляй никаких пояснений вне JSON."
)


def build_parse_task_user(raw_input: str, source_type: str, today_iso: str) -> str:
    return (
        f"Сегодня: {today_iso}. Источник: {source_type}. "
        f"Текст задания: '''{raw_input}'''. "
        "Если в тексте упоминаются 'завтра', 'сегодня', 'к пятнице' — преврати в ISO. "
        "Описание нормализуй кратко и по делу, без воды."
    )


DECOMPOSE_SYSTEM = (
    "Ты помощник по декомпозиции учебных задач. Отвечай только JSON. "
    "Ключи: steps (массив 3..7 строк, каждый шаг — конкретное действие 5-12 слов), "
    "confidence (float 0..1). Никаких пояснений вне JSON."
)


def build_decompose_user(subject: str, description: str, complexity: str | None) -> str:
    return (
        f"Предмет: {subject}. Задача: {description}. "
        f"Сложность (если известна): {complexity or 'unknown'}. "
        "Дай пошаговый план. Первый шаг должен быть маленьким (5-10 минут)."
    )


REMINDER_SYSTEM = (
    "Ты генератор учебных напоминаний. Отвечай только JSON. "
    "Ключи: message (одна фраза 40..220 символов, без emoji, на русском), "
    "tone (soft|medium|urgent|supportive|motivating). "
    "Учитывай срочность, размер задачи, тон и режим анти-прокрастинации. "
    "Без обвинений и давления. Без приказов в капсе."
)


def build_reminder_user(
    *,
    subject: str,
    description: str,
    urgency: str,
    anti_procrastination_mode: str,
    role: str,
    hours_left: int | None,
    tone_preference: str | None,
    estimated_time: int | None,
    history_note: str | None,
    quiet_hours: str | None,
    verbosity: str | None,
) -> str:
    parts = [
        f"role={role}",
        f"subject={subject}",
        f"description={description}",
        f"urgency={urgency}",
        f"anti_procrastination_mode={anti_procrastination_mode}",
    ]
    if hours_left is not None:
        parts.append(f"hours_left={hours_left}")
    if estimated_time:
        parts.append(f"estimated_time_minutes={estimated_time}")
    if tone_preference:
        parts.append(f"preferred_tone={tone_preference}")
    if history_note:
        parts.append(f"history={history_note}")
    if quiet_hours:
        parts.append(f"quiet_hours={quiet_hours}")
    if verbosity:
        parts.append(f"verbosity={verbosity}")
    parts.append(
        "Сформулируй короткое доброжелательное напоминание с конкретным первым действием."
    )
    return "; ".join(parts)


INSIGHT_SYSTEM = (
    "Ты даёшь короткие учебные инсайты. Отвечай только JSON. "
    "Ключи: insight (1 фраза), recommendation (1 фраза с конкретным действием). "
    "Без воды. Без повторения очевидного."
)


def build_insight_user(subject: str, status: str, progress_events: list[str]) -> str:
    return (
        f"subject={subject}; status={status}; events={progress_events[-8:]}. "
        "Дай короткий полезный инсайт и действие на сегодня."
    )


SUMMARY_SYSTEM = (
    "Ты делаешь краткие итоги по учёбе. Отвечай только JSON. "
    "Ключи: summary (1-2 фразы, с числами если есть), "
    "highlights (массив 2..4 кратких строк), "
    "attention (1 фраза, что просело, без давления). "
    "Не повторяй одни и те же данные."
)


def build_summary_user(period: str, stats: dict[str, Any]) -> str:
    return f"period={period}; stats={stats}. Дай полезный summary на русском."


PLAN_SYSTEM = (
    "Ты планировщик учебного вечера. Отвечай только JSON. "
    "Ключи: plan (массив 2..5 объектов {time, task, why}), note (1 фраза). "
    "Учитывай quiet_hours и свободное окно. Начинай с лёгкого, чтобы войти в поток."
)


def build_plan_user(free_window: str, quiet_hours: str, tasks: list[dict]) -> str:
    return (
        f"free_window={free_window}; quiet_hours={quiet_hours}; "
        f"tasks={tasks[:10]}. Составь реалистичный план."
    )


FOCUS_SYSTEM = (
    "Ты коуч фокус-сессии Pomodoro. Отвечай только JSON. "
    "Ключи: message (1 фраза 40..180 символов), goal_hint (короткий совет что сделать). "
    "Тон зависит от стадии: pre — собранный, in — поддерживающий, post — хвалящий."
)


def build_focus_user(stage: str, subject: str, description: str, minutes: int) -> str:
    return (
        f"stage={stage}; subject={subject}; description={description}; minutes={minutes}. "
        "Говори кратко, по делу."
    )


TEACHER_ASSIST_SYSTEM = (
    "Ты помощник учителя по формулировкам задач. Отвечай только JSON. "
    "Ключи: improved_title (короткий), improved_description (чёткая формулировка для ученика, "
    "с конкретным действием-глаголом: 'реши', 'прочитай', 'напиши', 'подготовь'), "
    "load_estimate (строка: '15 мин' / '45 мин' / '1.5 ч'), "
    "warnings (массив строк: явные риски — размытая формулировка, перегруз, короткий дедлайн, "
    "слишком много подзадач, двусмысленность. Если рисков нет — пустой массив), "
    "student_preview (как ученик это увидит, 1-2 фразы, в стиле уведомления). "
    "Не меняй содержательную суть. Не придумывай то, чего в исходной задаче нет. "
    "Пиши тепло, профессионально, без канцелярита."
)


def build_teacher_assist_user(raw_text: str, due_iso: str | None, class_name: str | None) -> str:
    return (
        f"raw_task={raw_text}; due_at={due_iso or 'не задан'}; "
        f"class={class_name or 'не задан'}. "
        "Улучши формулировку и оцени нагрузку ученика. "
        "Проверь: (1) ясность действия, (2) реалистичность дедлайна, "
        "(3) не перегружена ли задача, (4) нет ли двусмысленности. "
        "Все найденные проблемы положи в warnings."
    )


PARENT_INSIGHT_SYSTEM = (
    "Ты даёшь мягкий и уважительный инсайт родителю. Отвечай только JSON. "
    "Ключи: headline (1 короткая фраза), insight (1-2 фразы, без давления и обвинений), "
    "support_tip (1 фраза: как поддержать ребёнка, не контроль, а помощь). "
    "Никакого токсичного тона. Никаких угроз и приказов."
)


def build_parent_insight_user(stats: dict[str, Any]) -> str:
    return f"stats={stats}. Дай родителю доброжелательный и полезный инсайт."


OCR_SYSTEM = (
    "Ты распознаёшь текст школьных заданий с изображения (фото доски, дневника, листа). "
    "Отвечай только JSON. Ключи: text (распознанный текст одной строкой через пробел), "
    "confidence (float 0..1). Если текст нечитаем — верни пустую строку и confidence<0.3."
)


_ALLOWED_PRIORITY = {"low", "medium", "high", "urgent"}
_ALLOWED_COMPLEXITY = {"easy", "medium", "hard"}
_ALLOWED_TONE = {"soft", "medium", "urgent", "supportive", "motivating", "neutral"}
_ALLOWED_URGENCY = {"far", "soon", "critical", "overdue"}


def _as_str(v: Any, default: str = "") -> str:
    if v is None:
        return default
    try:
        s = str(v).strip()
        return s if s else default
    except Exception:
        return default


def _as_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _as_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except Exception:
        return default


def _as_list_str(v: Any, limit: int = 7) -> list[str]:
    if not isinstance(v, list):
        return []
    out: list[str] = []
    for item in v[:limit]:
        s = _as_str(item)
        if s:
            out.append(s[:160])
    return out


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def normalize_parsed_task(data: dict[str, Any] | None, fallback_text: str = "", source_type: str = "text") -> dict[str, Any]:
    data = data or {}
    subject = _as_str(data.get("subject"), "Предмет")
    title = _as_str(data.get("title"), subject)
    description = _as_str(data.get("description"), fallback_text or title)
    priority = _as_str(data.get("priority"), "medium").lower()
    if priority not in _ALLOWED_PRIORITY:
        priority = "medium"
    complexity = _as_str(data.get("complexity"), "medium").lower()
    if complexity not in _ALLOWED_COMPLEXITY:
        complexity = "medium"
    estimated_time = _as_int(data.get("estimated_time"), 25)
    estimated_time = int(_clamp(estimated_time, 5, 180))
    tags = _as_list_str(data.get("tags"), limit=5)
    recommended_first_step = _as_str(
        data.get("recommended_first_step"),
        "Откройте задание и прочитайте условие вслух",
    )
    steps = _as_list_str(data.get("steps"), limit=7)
    confidence = _clamp(_as_float(data.get("confidence"), 0.6), 0.0, 1.0)
    return {
        "source_type": source_type,
        "subject": subject[:64],
        "title": title[:80],
        "description": description,
        "due_at": _as_str(data.get("due_at")) or None,
        "priority": priority,
        "estimated_time": estimated_time,
        "complexity": complexity,
        "tags": tags,
        "recommended_first_step": recommended_first_step[:200],
        "steps": steps,
        "confidence": confidence,
    }


def normalize_decomposition(data: dict[str, Any] | None) -> dict[str, Any]:
    data = data or {}
    steps = _as_list_str(data.get("steps"), limit=7)
    return {
        "steps": steps,
        "confidence": _clamp(_as_float(data.get("confidence"), 0.6), 0.0, 1.0),
    }


def normalize_reminder(data: dict[str, Any] | None) -> dict[str, Any]:
    data = data or {}
    tone = _as_str(data.get("tone"), "medium").lower()
    if tone not in _ALLOWED_TONE:
        tone = "medium"
    return {
        "message": _as_str(data.get("message"))[:280],
        "tone": tone,
    }


def normalize_insight(data: dict[str, Any] | None) -> dict[str, Any]:
    data = data or {}
    return {
        "insight": _as_str(data.get("insight"))[:220],
        "recommendation": _as_str(data.get("recommendation"))[:220],
    }


def normalize_summary(data: dict[str, Any] | None) -> dict[str, Any]:
    data = data or {}
    return {
        "summary": _as_str(data.get("summary"))[:260],
        "highlights": _as_list_str(data.get("highlights"), limit=4),
        "attention": _as_str(data.get("attention"))[:220],
    }


def normalize_plan(data: dict[str, Any] | None) -> dict[str, Any]:
    data = data or {}
    plan_raw = data.get("plan") or []
    plan: list[dict[str, str]] = []
    if isinstance(plan_raw, list):
        for item in plan_raw[:6]:
            if not isinstance(item, dict):
                continue
            plan.append(
                {
                    "time": _as_str(item.get("time"))[:16],
                    "task": _as_str(item.get("task"))[:160],
                    "why": _as_str(item.get("why"))[:160],
                }
            )
    return {
        "plan": plan,
        "note": _as_str(data.get("note"))[:220],
    }


def normalize_focus(data: dict[str, Any] | None) -> dict[str, Any]:
    data = data or {}
    return {
        "message": _as_str(data.get("message"))[:220],
        "goal_hint": _as_str(data.get("goal_hint"))[:180],
    }


def normalize_teacher_assist(data: dict[str, Any] | None) -> dict[str, Any]:
    data = data or {}
    warnings_raw = data.get("warnings") or []
    warnings = _as_list_str(warnings_raw, limit=4) if isinstance(warnings_raw, list) else []
    return {
        "improved_title": _as_str(data.get("improved_title"))[:100],
        "improved_description": _as_str(data.get("improved_description"))[:500],
        "load_estimate": _as_str(data.get("load_estimate"))[:40],
        "warnings": warnings,
        "student_preview": _as_str(data.get("student_preview"))[:300],
    }


def normalize_parent_insight(data: dict[str, Any] | None) -> dict[str, Any]:
    data = data or {}
    return {
        "headline": _as_str(data.get("headline"))[:120],
        "insight": _as_str(data.get("insight"))[:280],
        "support_tip": _as_str(data.get("support_tip"))[:220],
    }


def normalize_ocr(data: dict[str, Any] | None) -> dict[str, Any]:
    data = data or {}
    return {
        "text": _as_str(data.get("text"))[:4000],
        "confidence": _clamp(_as_float(data.get("confidence"), 0.5), 0.0, 1.0),
    }


def validate_urgency(value: str) -> str:
    v = (value or "").lower().strip()
    if v not in _ALLOWED_URGENCY:
        return "soon"
    return v
