"""Вызовы к выбранному LLM-провайдеру, нормализация ответов и fallback'и."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from app.config import settings
from app.services import ai_support as ai_schemas
from app.services.ai_providers import get_ai_provider
from app.services.ocr import yandex_vision_configured, yandex_vision_recognize_text
from app.services.ai_providers import OllamaProvider
from app.services.ai_providers import OpenAIProvider
from app.services.ocr import local_whisper_health, transcribe_local_whisper
from app.services.tasks import parse_task_text


SUPPORTED_SOURCE_TYPES = {"text", "photo", "voice"}


def normalize_input(raw_input: str, source_type: str) -> dict[str, Any]:
    source_type_normalized = (source_type or "text").lower().strip()
    if source_type_normalized not in SUPPORTED_SOURCE_TYPES:
        source_type_normalized = "text"
    return {
        "source_type": source_type_normalized,
        "raw_text": (raw_input or "").strip(),
        "ingested_at": datetime.now(UTC).replace(tzinfo=None).isoformat(),
    }


def parse_task_draft(raw_input: str, source_type: str = "text") -> dict[str, Any]:
    normalized = normalize_input(raw_input, source_type)
    raw_text = _normalize_colloquial_text(normalized["raw_text"])
    provider = get_ai_provider()
    raw = _call_with_timeout(
        lambda: provider.parse_task_draft(raw_text, normalized["source_type"]) or {},
        timeout_sec=max(1, int(settings.parse_max_seconds)),
        fallback={},
    )
    parsed = ai_schemas.normalize_parsed_task(raw, fallback_text=raw_text, source_type=normalized["source_type"])
    inferred_due = _infer_due_datetime(raw_text)
    if inferred_due:
        parsed["due_at"] = inferred_due.isoformat()
    parsed["title"] = _normalize_task_title(parsed.get("title"), raw_text, parsed.get("subject"))
    parsed["description"] = _normalize_task_description(parsed.get("description"), raw_text)
    if parsed.get("subject") and parsed.get("description") and raw:
        parsed["model"] = raw.get("model") or "ai-provider"
        parsed["raw_input"] = raw_text
        return parsed
    return _fallback_parse_task(raw_text, normalized["source_type"])


def _fallback_parse_task(raw_text: str, source_type: str) -> dict[str, Any]:
    parsed = parse_task_text(raw_text or "задача")
    subject = parsed["subject"]
    # title: берём короткую вытяжку из raw_text, если не смогли — subject
    title = subject
    desc = parsed["description"] or raw_text or ""
    short = desc.strip()
    if len(short) > 4 and len(short) <= 90:
        title = short
    return {
        "source_type": source_type,
        "subject": subject,
        "title": _normalize_task_title(title, raw_text, subject),
        "description": _normalize_task_description(desc, raw_text),
        "due_at": parsed["due_at"].isoformat(),
        "priority": "medium",
        "estimated_time": 25,
        "complexity": "medium",
        "tags": [],
        "recommended_first_step": parsed.get("recommended_first_step") or "Откройте задание и прочитайте условие.",
        "steps": [],
        "confidence": 0.45,
        "model": "rule-fallback",
        "raw_input": raw_text,
    }


def _normalize_task_title(title: str | None, raw_text: str, subject: str | None) -> str:
    candidate = (title or "").strip()
    text = (raw_text or "").strip()
    subj = (subject or "Задача").strip()
    banned_starts = ("по ", "сделать ", "надо ", "нужно ", "дз", "домашка")
    if not candidate or len(candidate) < 4:
        candidate = text
    candidate = _normalize_colloquial_text(candidate.replace("\n", " ").strip(" .,:;!-"))
    if any(candidate.lower().startswith(p) for p in banned_starts):
        candidate = f"{subj}: {candidate}"
    if candidate.lower().startswith(subj.lower() + ": "):
        core = candidate[len(subj) + 2 :].strip()
    else:
        core = candidate
    core = _strip_subject_mentions(core, subj)
    if core and core.lower().startswith(subj.lower() + ":"):
        core = core[len(subj) + 1 :].strip()
    candidate = f"{subj}: {core}" if core else subj
    candidate = _remove_repeated_phrases(candidate)
    if len(candidate) > 72:
        candidate = candidate[:72].rsplit(" ", 1)[0].strip()
    if len(candidate) < 4 or candidate.lower() == subj.lower():
        base = _strip_subject_mentions(_normalize_colloquial_text(text), subj)
        base = re.sub(r"\s+", " ", base).strip(" .,:;!-")
        candidate = f"{subj}: {base}" if base else subj
    return candidate


def _strip_subject_mentions(text: str, subject: str) -> str:
    value = (text or "").strip()
    subj = (subject or "").strip()
    if not value or not subj:
        return value
    variants = {subj.lower()}
    if subj.lower().endswith("ия"):
        variants.add(subj.lower()[:-2] + "ии")
    if subj.lower().endswith("а"):
        variants.add(subj.lower()[:-1] + "е")
        variants.add(subj.lower()[:-1] + "ы")
    patterns: list[str] = []
    for v in variants:
        s = re.escape(v)
        patterns.extend(
            [
                rf"\bпо\s+{s}\b",
                rf"\bпредмет[:\s]+{s}\b",
                rf"\b{s}\b\s*[:\-]\s*",
                rf"^\s*{s}\s+",
            ]
        )
    out = value
    for p in patterns:
        out = re.sub(p, " ", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip(" .,:;!-")


def _normalize_task_description(description: str | None, raw_text: str) -> str:
    value = (description or raw_text or "").strip()
    value = _normalize_colloquial_text(value)
    value = re.sub(r"\s+", " ", value).strip()
    parts = [p.strip() for p in re.split(r"[.!?]+", value) if p.strip()]
    dedup: list[str] = []
    seen: set[str] = set()
    for part in parts:
        key = part.lower()
        if key not in seen:
            seen.add(key)
            dedup.append(part)
    if dedup:
        return _remove_repeated_phrases(". ".join(dedup))[:500]
    return value[:500]


def _normalize_colloquial_text(text: str) -> str:
    value = (text or "").strip()
    if not value:
        return ""
    replacements = [
        (r"\bд\/з\b", "домашнее задание"),
        (r"\bдз\b", "домашнее задание"),
        (r"\bдомашку\b", "домашнее задание"),
        (r"\bсделай\b", "сделать"),
        (r"\bсделать дз\b", "сделать домашнее задание"),
    ]
    for pattern, repl in replacements:
        value = re.sub(pattern, repl, value, flags=re.IGNORECASE)
    return value


def _remove_repeated_phrases(text: str) -> str:
    value = re.sub(r"\s+", " ", (text or "")).strip(" .,:;!-")
    if not value:
        return value
    # remove immediate duplicated sentence fragments
    parts = [p.strip() for p in re.split(r"[.;!?]+", value) if p.strip()]
    if len(parts) > 1:
        cleaned: list[str] = []
        seen: set[str] = set()
        for part in parts:
            key = part.lower()
            if key not in seen:
                cleaned.append(part)
                seen.add(key)
        value = ". ".join(cleaned)
    words = value.split()
    if len(words) >= 8:
        half = len(words) // 2
        left = " ".join(words[:half]).lower()
        right = " ".join(words[half:]).lower()
        if left and left == right:
            value = " ".join(words[:half])
    return value.strip(" .,:;!-")



def transcribe_voice(audio_bytes: bytes, filename: str = "voice.ogg", mime_type: str = "audio/ogg") -> str | None:
    stt_provider = (settings.stt_provider or "local_whisper").lower().strip()
    ai_provider = get_ai_provider()
    timeout_sec = max(1, int(settings.stt_max_seconds))
    if stt_provider == "local_whisper":
        text = _call_with_timeout(
            lambda: transcribe_local_whisper(audio_bytes, filename),
            timeout_sec=timeout_sec,
            fallback=None,
        )
        if text and text.strip():
            if settings.stt_polish_enabled:
                polished = _call_with_timeout(
                    lambda: ai_provider.polish_transcript(text.strip()),
                    timeout_sec=timeout_sec,
                    fallback=None,
                )
                return _normalize_colloquial_text((polished or text).strip())
            return _normalize_colloquial_text(text.strip())
    provider = OpenAIProvider() if stt_provider == "openai" else ai_provider
    text = _call_with_timeout(
        lambda: provider.transcribe_audio(audio_bytes, filename, mime_type),
        timeout_sec=timeout_sec,
        fallback=None,
    )
    if text and text.strip():
        if settings.stt_polish_enabled:
            polished = _call_with_timeout(
                lambda: ai_provider.polish_transcript(text.strip()),
                timeout_sec=timeout_sec,
                fallback=None,
            )
            return _normalize_colloquial_text((polished or text).strip())
        return _normalize_colloquial_text(text.strip())
    return None


def _call_with_timeout(fn, *, timeout_sec: int, fallback):
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(fn)
        try:
            return fut.result(timeout=timeout_sec)
        except TimeoutError:
            return fallback
        except Exception:
            return fallback


def get_transcribe_failure_reason() -> str:
    stt_provider = (settings.stt_provider or "local_whisper").lower().strip()
    if stt_provider == "local_whisper":
        health = local_whisper_health(load_model=False)
        if not health.ok:
            return health.reason
        return "Локальный Whisper не распознал речь. Говорите четче или сократите шум."
    provider_name = "openai"
    if not settings.openai_api_key:
        return "Не настроен OPENAI_API_KEY в .env."
    # Сначала пытаемся вернуть точное сообщение от последнего реального STT-запроса.
    try:
        prov = get_ai_provider()
        last = getattr(prov, "last_stt_error", None) or {}
        msg = (last.get("message") or "").strip() if isinstance(last, dict) else ""
        kind = last.get("kind") if isinstance(last, dict) else ""
        if msg and kind and kind != "ok":
            return msg
    except Exception:
        pass
    # Если последнего ошибочного запроса нет — делаем реальный probe.
    try:
        info = check_transcribe_health(probe=True)
        reason = (info.get("reason") or "").strip()
        if reason and not info.get("ok"):
            return reason
    except Exception:
        pass
    return "Сервис распознавания временно недоступен. Повторите через минуту."


def _silent_wav_bytes(duration_sec: float = 0.3, sample_rate: int = 8000) -> bytes:
    import struct
    num_samples = int(duration_sec * sample_rate)
    byte_rate = sample_rate * 2
    data_size = num_samples * 2
    chunk_size = 36 + data_size
    header = b"RIFF" + struct.pack("<I", chunk_size) + b"WAVE"
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, byte_rate, 2, 16)
    data = b"data" + struct.pack("<I", data_size) + (b"\x00\x00" * num_samples)
    return header + fmt + data


def check_transcribe_health(probe: bool = False) -> dict[str, Any]:
    stt_provider = (settings.stt_provider or "local_whisper").lower().strip()
    if stt_provider == "local_whisper":
        health = local_whisper_health(load_model=bool(probe))
        return {
            "provider": "local_whisper",
            "model": health.model,
            "ok": health.ok,
            "reason": health.reason,
            "probe": bool(probe),
        }

    provider = "openai"
    info: dict[str, Any] = {
        "provider": provider,
        "model": None,
        "ok": False,
        "reason": None,
        "probe": bool(probe),
    }

    if provider == "openai":
        info["model"] = settings.openai_transcribe_model
        if not settings.openai_api_key:
            info["reason"] = "Не настроен OPENAI_API_KEY в .env."
            return info
        if not probe:
            info["ok"] = True
            info["reason"] = "Конфигурация в порядке. Нажмите 'Запись с микрофона' чтобы проверить распознавание."
            return info

        import json as _json
        from urllib import request as _urllib_request
        from urllib.error import HTTPError, URLError

        # Реальный probe: multipart POST на /v1/audio/transcriptions с тихим WAV.
        # Это точно воспроизводит права ключа именно на Whisper, а не только /models.
        boundary = "----SmartTrackerProbeBoundary7MA4YWxkTrZu0gW"
        silent = _silent_wav_bytes(0.3, 8000)
        body_buf = bytearray()
        body_buf.extend(f"--{boundary}\r\n".encode("utf-8"))
        body_buf.extend(
            b'Content-Disposition: form-data; name="file"; filename="probe.wav"\r\n'
        )
        body_buf.extend(b"Content-Type: audio/wav\r\n\r\n")
        body_buf.extend(silent)
        body_buf.extend(b"\r\n")
        for name, value in [("model", settings.openai_transcribe_model), ("response_format", "json"), ("language", "ru")]:
            body_buf.extend(f"--{boundary}\r\n".encode("utf-8"))
            body_buf.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
            body_buf.extend(value.encode("utf-8"))
            body_buf.extend(b"\r\n")
        body_buf.extend(f"--{boundary}--\r\n".encode("utf-8"))

        try:
            req = _urllib_request.Request(
                "https://api.openai.com/v1/audio/transcriptions",
                data=bytes(body_buf),
                headers={
                    "Authorization": f"Bearer {settings.openai_api_key}",
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                },
                method="POST",
            )
            with _urllib_request.urlopen(req, timeout=min(settings.openai_timeout, 10)) as response:
                body = response.read().decode("utf-8")
            _ = _json.loads(body) if body else {}
            info["ok"] = True
            info["model_found"] = True
            info["reason"] = (
                f"OpenAI Whisper доступен. Модель {settings.openai_transcribe_model} принимает аудио."
            )
            return info
        except HTTPError as e:
            body_text = ""
            try:
                body_text = e.read().decode("utf-8", errors="replace")
            except Exception:
                body_text = ""
            api_msg = ""
            try:
                parsed = _json.loads(body_text) if body_text else {}
                err_obj = parsed.get("error") if isinstance(parsed, dict) else {}
                if isinstance(err_obj, dict):
                    api_msg = str(err_obj.get("message") or "")
            except Exception:
                api_msg = ""
            if e.code in (401, 403):
                info["reason"] = "OpenAI отклонил ключ (401/403). Проверьте OPENAI_API_KEY и доступ к Whisper."
            elif e.code == 404:
                info["reason"] = (
                    f"Модель {settings.openai_transcribe_model} не найдена. Проверьте OPENAI_TRANSCRIBE_MODEL."
                )
            elif e.code == 429:
                info["reason"] = "Лимит/квота OpenAI (429). Пополните баланс или подождите минуту."
            elif e.code == 400:
                info["reason"] = "OpenAI отклонил аудио (400). Возможно проблема с форматом."
            elif 500 <= e.code <= 599:
                info["reason"] = f"OpenAI недоступен ({e.code}). Повторите через минуту."
            else:
                info["reason"] = f"OpenAI HTTP {e.code}. Проверьте настройки."
            if api_msg:
                info["reason"] = f"{info['reason']} — {api_msg[:140]}"
            info["http_code"] = e.code
            return info
        except URLError as e:
            info["reason"] = f"Нет доступа к api.openai.com: {getattr(e, 'reason', 'network error')}."
            return info
        except Exception as e:
            info["reason"] = f"Диагностика упала: {type(e).__name__}."
            return info

    if provider == "ollama":
        info["reason"] = "Для Ollama распознавание голоса не настроено. Установите AI_PROVIDER=openai."
        return info

    info["reason"] = f"Неизвестный AI_PROVIDER: {provider}."
    return info



def ocr_task_image(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    mode: str = "auto",
    burst_images: list[bytes] | None = None,
) -> dict[str, Any]:
    provider = get_ai_provider()
    mode = (mode or "auto").lower().strip()
    if mode not in {"auto", "board", "math"}:
        mode = "auto"
    budget = max(4, min(12, int(getattr(settings, "ocr_target_seconds", 5) or 5)))
    work_bytes = _downscale_for_ocr(image_bytes, max_side=1400)
    quality = _assess_image_quality(work_bytes)
    warnings: list[str] = []
    if quality.get("is_blurry"):
        warnings.append("Фото размыто — лучше сделать снимок ближе и без движения.")
    if quality.get("has_glare"):
        warnings.append("Есть блики на фото — попробуйте убрать источник света из кадра.")

    candidates: list[str] = []
    best_conf = 0.0
    yandex_to = max(3, min(int(settings.yandex_vision_timeout or 20), budget))

    raw_y = yandex_vision_recognize_text(work_bytes, mime_type, timeout_sec=yandex_to) or {}
    used_yandex = bool((raw_y or {}).get("text"))
    ocr_y = ai_schemas.normalize_ocr(raw_y)
    if ocr_y.get("text"):
        candidates.append(str(ocr_y.get("text")))
        best_conf = max(best_conf, float(ocr_y.get("confidence") or 0.88))

    # Быстрый OpenAI Vision, если облако Yandex не настроено / не дало текст
    if (
        not candidates
        and bool(getattr(settings, "ocr_openai_fast_fallback", True))
        and (settings.openai_api_key or "").strip()
    ):
        raw_oai = _call_with_timeout(
            lambda: OpenAIProvider().ocr_image(work_bytes, mime_type),
            timeout_sec=budget,
            fallback={},
        )
        ocr_oai = ai_schemas.normalize_ocr(raw_oai if isinstance(raw_oai, dict) else {})
        if ocr_oai.get("text"):
            candidates.append(str(ocr_oai.get("text")))
            best_conf = max(best_conf, float(ocr_oai.get("confidence") or 0.82))

    # retry policy: provider OCR + локальный OCR, если Yandex не настроен или не дал текст
    retry_modes = _ocr_retry_modes(mode, quality)
    if settings.ocr_photo_fast:
        retry_modes = retry_modes[:1]
    for retry_mode in retry_modes:
        if candidates:
            break
        raw = provider.ocr_image(work_bytes, mime_type) or {}
        ocr = ai_schemas.normalize_ocr(raw)
        if ocr.get("text"):
            candidates.append(str(ocr.get("text")))
            best_conf = max(best_conf, float(ocr.get("confidence") or 0.0))
        local_text = _local_ocr_fallback(work_bytes, mode=retry_mode, fast=True)
        if local_text:
            candidates.append(local_text)
            best_conf = max(best_conf, 0.45)
        # burst mode candidates (2 extra photos max) — только если быстрый путь не сработал
        if not candidates:
            for extra in (burst_images or [])[:2]:
                eb = _downscale_for_ocr(extra, max_side=1400)
                burst_text = _local_ocr_fallback(eb, mode=retry_mode, fast=True)
                if burst_text:
                    candidates.append(burst_text)
                    best_conf = max(best_conf, 0.45)
        if candidates:
            break

    text = _pick_best_ocr_candidate(candidates)
    if text:
        text = _normalize_ocr_ru_text(text, preserve_formula=(mode == "math"))
        text = _apply_school_dictionary(text)
        if not used_yandex and not settings.ocr_photo_fast:
            text = _post_correct_ocr_text(text, provider=provider, preserve_formula=(mode == "math"))
    if not text:
        _log_ocr_metric(
            mode=mode,
            confidence=0.0,
            quality=quality,
            success=False,
            chars=0,
            warnings=warnings,
        )
        return {
            "ok": False,
            "text": "",
            "confidence": 0.0,
            "draft": None,
            "reason": _ocr_failure_reason(),
            "mode": mode,
            "quality": quality,
            "warnings": warnings,
        }

    # Ollama cleanup: из сырого OCR восстановить нормальную формулировку задания
    raw_ocr_text = text
    cleaned_text = text
    ollama_draft: dict[str, Any] | None = None
    try:
        cleanup_result = _call_with_timeout(
            lambda: OllamaProvider().ocr_cleanup(text),
            timeout_sec=max(3, min(8, int(settings.ollama_timeout) // 2)),
            fallback=None,
        )
        if cleanup_result and isinstance(cleanup_result, dict):
            ct = str(cleanup_result.get("cleaned_text") or "").strip()
            if ct and len(ct) >= 8:
                cleaned_text = ct
                best_conf = max(best_conf, float(cleanup_result.get("confidence") or 0.7))
            ollama_draft = {
                "source_type": "photo",
                "subject": str(cleanup_result.get("subject") or "").strip() or None,
                "title": str(cleanup_result.get("title") or "").strip() or None,
                "description": str(cleanup_result.get("description") or ct or "").strip() or None,
            }
    except Exception:
        pass

    if ollama_draft and ollama_draft.get("subject") and ollama_draft.get("description"):
        fb = _fallback_parse_task(cleaned_text, "photo")
        fb["subject"] = ollama_draft["subject"] or fb["subject"]
        fb["title"] = _normalize_task_title(
            ollama_draft.get("title"), cleaned_text, ollama_draft.get("subject")
        )
        fb["description"] = _normalize_task_description(
            ollama_draft.get("description"), cleaned_text
        )
        fb["confidence"] = max(fb.get("confidence", 0.45), best_conf)
        fb["model"] = "ollama-ocr-cleanup"
        draft = fb
    elif settings.ocr_photo_fast:
        draft = _fallback_parse_task(cleaned_text, "photo")
    else:
        draft = parse_task_draft(raw_input=cleaned_text, source_type="photo")

    _log_ocr_metric(
        mode=mode,
        confidence=best_conf,
        quality=quality,
        success=True,
        chars=len(cleaned_text),
        warnings=warnings,
    )
    return {
        "ok": True,
        "text": cleaned_text,
        "raw_ocr_text": raw_ocr_text,
        "confidence": best_conf,
        "draft": draft,
        "mode": mode,
        "quality": quality,
        "warnings": warnings,
    }


def _downscale_for_ocr(image_bytes: bytes, max_side: int = 1400) -> bytes:
    try:
        import io
        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes))
        img = img.convert("RGB")
        w, h = img.size
        m = max(w, h)
        if m <= max_side:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=88, optimize=True)
            return buf.getvalue()
        scale = max_side / float(m)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        img = img.resize((nw, nh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88, optimize=True)
        return buf.getvalue()
    except Exception:
        return image_bytes


def _opencv_preprocess_variants_fast(image_bgr, mode: str = "auto"):
    import cv2

    deskewed = _opencv_deskew(image_bgr)
    upscaled = _opencv_upscale_if_small(deskewed)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    v1 = _opencv_preprocess_for_ocr(gray)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, v2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out = [v1, v2]
    if mode == "board":
        board = cv2.GaussianBlur(gray, (5, 5), 0)
        board = cv2.adaptiveThreshold(board, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 51, 9)
        out.append(board)
    elif mode == "math":
        math_v = cv2.bilateralFilter(gray, d=7, sigmaColor=35, sigmaSpace=35)
        _, math_v = cv2.threshold(math_v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out.append(math_v)
    else:
        no_lines = _opencv_remove_ruled_lines(v1)
        out.append(no_lines)
    return out[:4]


def _ocr_failure_reason() -> str:
    provider = (settings.ai_provider or "openai").lower().strip()
    yc_hint = ""
    if not yandex_vision_configured():
        yc_hint = " Либо задайте YANDEX_VISION_API_KEY (или IAM) и YANDEX_CLOUD_FOLDER_ID для быстрого OCR через Yandex Vision."
    if provider == "openai" and not settings.openai_api_key:
        return (
            "Не настроен OPENAI_API_KEY, а локальный OCR не нашёл текст."
            + yc_hint
            + " Также можно установить rapidocr-onnxruntime (или pytesseract+Tesseract)."
        )
    if provider == "ollama":
        return (
            "Не удалось распознать текст (Ollama не делает OCR сама)."
            + yc_hint
            + " Либо установите локальный OCR: rapidocr-onnxruntime (рекомендуется) или pytesseract+Tesseract."
        )
    return "Не удалось распознать текст с фото. Попробуйте ещё раз при хорошем свете." + yc_hint


def _local_ocr_fallback(image_bytes: bytes, mode: str = "auto", *, fast: bool = False) -> str:
    candidates: list[str] = []
    candidates.extend(_ocr_with_rapidocr(image_bytes, mode=mode, fast=fast))
    if not candidates or not fast:
        candidates.extend(_ocr_with_pytesseract(image_bytes, mode=mode, fast=fast))
    best = _pick_best_ocr_candidate(candidates)
    return best or ""


def _ocr_with_rapidocr(image_bytes: bytes, mode: str = "auto", *, fast: bool = False) -> list[str]:
    try:
        import io
        import cv2
        import numpy as np
        from PIL import Image
        from rapidocr_onnxruntime import RapidOCR

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        arr = np.array(img)
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        arr = _opencv_crop_document(arr)
        aggressive_hint = False if fast else _imageai_document_hint(arr)
        engine = RapidOCR()
        outputs: list[str] = []
        orientations = [arr] if fast else _opencv_orientation_variants(arr)
        for oriented in orientations:
            variants = (
                _opencv_preprocess_variants_fast(oriented, mode=mode)
                if fast
                else _opencv_preprocess_variants(oriented, aggressive=aggressive_hint, mode=mode)
            )
            for variant in variants:
                result, _ = engine(variant)
                if not result:
                    continue
                # result item format: [box, text, confidence]
                lines = [str(item[1]).strip() for item in result if len(item) > 1 and str(item[1]).strip()]
                text = "\n".join(lines).strip()
                if text:
                    outputs.append(text)
                    if fast:
                        return outputs
        return outputs
    except Exception:
        return []


def _ocr_with_pytesseract(image_bytes: bytes, mode: str = "auto", *, fast: bool = False) -> list[str]:
    try:
        import io
        import cv2
        import numpy as np
        from PIL import Image
        import pytesseract

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        arr = np.array(img)
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        arr = _opencv_crop_document(arr)
        aggressive_hint = False if fast else _imageai_document_hint(arr)
        outputs: list[str] = []
        orientations = [arr] if fast else _opencv_orientation_variants(arr)
        for oriented in orientations:
            variants = (
                _opencv_preprocess_variants_fast(oriented, mode=mode)
                if fast
                else _opencv_preprocess_variants(oriented, aggressive=aggressive_hint, mode=mode)
            )
            psms = (6,) if fast else (6, 11)
            for variant in variants:
                # Try both text block and sparse text modes.
                for psm in psms:
                    try:
                        text = pytesseract.image_to_string(
                            variant,
                            lang="rus",
                            config=f"--oem 1 --psm {psm}",
                        )
                    except Exception:
                        text = pytesseract.image_to_string(
                            variant,
                            lang="rus+eng",
                            config=f"--oem 1 --psm {psm}",
                        )
                    cleaned = (text or "").strip()
                    if cleaned:
                        outputs.append(cleaned)
                        if fast:
                            return outputs
        return outputs
    except Exception:
        return []


def _opencv_preprocess_variants(image_bgr, aggressive: bool = False, mode: str = "auto"):
    import cv2

    deskewed = _opencv_deskew(image_bgr)
    upscaled = _opencv_upscale_if_small(deskewed)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    # Variant 1: balanced binarization for notebook photos
    v1 = _opencv_preprocess_for_ocr(gray)
    # Variant 2: otsu works better for printed text
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, v2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Variant 3: inverse threshold for light text/markers
    v3 = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 35, 13)
    v3 = cv2.bitwise_not(v3)
    # Variant 4: sharpen + denoise + otsu
    sharp = cv2.addWeighted(gray, 1.6, cv2.GaussianBlur(gray, (0, 0), 1.2), -0.6, 0)
    sharp = cv2.medianBlur(sharp, 3)
    _, v4 = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Variant 5: close gaps in letters
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    v5 = cv2.morphologyEx(v1, cv2.MORPH_CLOSE, kernel, iterations=1)
    # Variant 6: remove isolated pixel noise
    v6 = cv2.morphologyEx(v2, cv2.MORPH_OPEN, kernel, iterations=1)
    # Variant 7: remove notebook horizontal lines (helps handwriting in ruled notebooks)
    no_lines = _opencv_remove_ruled_lines(v1)
    variants = [v1, v2, v3, v4, v5, v6, no_lines]
    if mode == "board":
        board = cv2.GaussianBlur(gray, (5, 5), 0)
        board = cv2.adaptiveThreshold(board, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 51, 9)
        variants.append(board)
    if mode == "math":
        # Preserve thinner symbols and operators
        math_v = cv2.bilateralFilter(gray, d=7, sigmaColor=35, sigmaSpace=35)
        _, math_v = cv2.threshold(math_v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(math_v)
    if aggressive:
        # Additional high-contrast mode for hard photos.
        strong = cv2.fastNlMeansDenoising(gray, None, 18, 7, 21)
        strong = cv2.adaptiveThreshold(strong, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 7)
        variants.append(strong)
    # Multi-scale OCR improves tiny text and board photos
    scaled: list = []
    for v in variants:
        scaled.append(v)
        try:
            scaled.append(cv2.resize(v, None, fx=1.35, fy=1.35, interpolation=cv2.INTER_CUBIC))
        except Exception:
            pass
    return scaled[:16]


def _opencv_remove_ruled_lines(binary_img):
    import cv2
    import numpy as np

    img = binary_img.copy()
    if len(getattr(img, "shape", [])) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # detect horizontal lines
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 1))
    detect = cv2.morphologyEx(img, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
    # subtract lines from text mask
    removed = cv2.subtract(img, detect)
    # clean leftovers
    k = np.ones((2, 2), np.uint8)
    removed = cv2.morphologyEx(removed, cv2.MORPH_CLOSE, k, iterations=1)
    return removed


def _imageai_document_hint(image_bgr) -> bool:
    try:
        if not settings.imageai_model_path:
            return False
        import cv2
        import tempfile
        import os
        from imageai.Prediction import ImagePrediction

        predictor = ImagePrediction()
        predictor.setModelTypeAsMobileNetV2()
        predictor.setModelPath(settings.imageai_model_path)
        predictor.loadModel()

        fd, tmp = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        try:
            cv2.imwrite(tmp, image_bgr)
            preds, probs = predictor.classifyImage(tmp, result_count=3)
            for p, prob in zip(preds, probs):
                pl = str(p).lower()
                if prob >= 20 and any(k in pl for k in ("book", "notebook", "paper", "document", "screen", "whiteboard")):
                    return True
        finally:
            try:
                os.remove(tmp)
            except Exception:
                pass
    except Exception:
        return False
    return False


def _opencv_preprocess_for_ocr(gray):
    import cv2

    if len(getattr(gray, "shape", [])) == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    # Normalize local contrast (helps notebook photos with shadows)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm = clahe.apply(gray)
    # Light denoise while preserving edges
    den = cv2.bilateralFilter(norm, d=5, sigmaColor=50, sigmaSpace=50)
    # Adaptive threshold for uneven lighting
    thr = cv2.adaptiveThreshold(
        den,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    return thr


def _opencv_orientation_variants(image_bgr):
    import cv2
    return [
        image_bgr,
        cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE),
        cv2.rotate(image_bgr, cv2.ROTATE_180),
        cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE),
    ]


def _opencv_upscale_if_small(image_bgr):
    import cv2

    h, w = image_bgr.shape[:2]
    if max(h, w) >= 1400:
        return image_bgr
    scale = 1.8
    return cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _opencv_deskew(image_bgr):
    import cv2
    import numpy as np

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 9)
    coords = np.column_stack(np.where(thr > 0))
    if coords.size == 0:
        return image_bgr
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.8:
        return image_bgr
    h, w = image_bgr.shape[:2]
    center = (w // 2, h // 2)
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image_bgr, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _opencv_crop_document(image_bgr):
    import cv2
    import numpy as np

    h, w = image_bgr.shape[:2]
    if h < 200 or w < 200:
        return image_bgr

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 180)
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image_bgr

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
    best = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        area = cv2.contourArea(c)
        if area < (h * w) * 0.2:
            continue
        if len(approx) == 4:
            best = approx
            break
    if best is None:
        return image_bgr

    pts = best.reshape(4, 2).astype("float32")
    rect = _order_points(pts)
    (tl, tr, br, bl) = rect
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_w = int(max(width_a, width_b))
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_h = int(max(height_a, height_b))
    if max_w < 100 or max_h < 100:
        return image_bgr
    dst = np.array([[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]], dtype="float32")
    m = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image_bgr, m, (max_w, max_h))


def _order_points(pts):
    import numpy as np

    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _pick_best_ocr_candidate(candidates: list[str]) -> str:
    cleaned = []
    for c in candidates:
        text = re.sub(r"\s+", " ", (c or "")).strip()
        if text:
            cleaned.append(text)
    if not cleaned:
        return ""

    def score(s: str) -> int:
        letters = sum(1 for ch in s if ch.isalpha())
        digits = sum(1 for ch in s if ch.isdigit())
        cyr = sum(1 for ch in s if "а" <= ch.lower() <= "я" or ch.lower() == "ё")
        latin = sum(1 for ch in s if "a" <= ch.lower() <= "z")
        spaces = s.count(" ")
        long_words = sum(1 for w in s.split() if len(w) >= 4)
        # penalize noisy symbols
        noisy = sum(1 for ch in s if ch in "|_/\\~`^*")
        weird = sum(1 for ch in s if ord(ch) < 32)
        school_hits = sum(1 for kw in ("упр", "зада", "домаш", "класс", "номер", "до ", "стр", "тетрад") if kw in s.lower())
        # strong preference to russian text candidates
        return len(s) + letters * 2 + digits + cyr * 3 + spaces + long_words * 2 + school_hits * 5 - latin - noisy * 3 - weird * 10

    winner = max(cleaned, key=score)
    # Merge strong alternative if it contains extra useful tail (common in OCR splits)
    alt = sorted(cleaned, key=score, reverse=True)[:2]
    if len(alt) == 2 and len(alt[1]) > len(alt[0]) * 0.75 and alt[1] not in alt[0]:
        candidate = f"{alt[0]} {alt[1]}"
        if score(candidate) > score(winner):
            winner = candidate
    return winner


def _normalize_ocr_ru_text(text: str, preserve_formula: bool = False) -> str:
    value = (text or "").strip()
    if not value:
        return ""
    # Normalize common "number" patterns first
    value = re.sub(r"\bN[oо]?\s*(\d+)\b", r"№\1", value, flags=re.IGNORECASE)
    # Replace latin homoglyphs that often appear in Russian OCR
    if not preserve_formula:
        value = _replace_latin_homoglyphs(value)
    value = _fix_common_school_words(value)
    value = _fix_common_ocr_ru_noise(value, preserve_formula=preserve_formula)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def _fix_common_ocr_ru_noise(text: str, preserve_formula: bool = False) -> str:
    value = text
    # frequent OCR swaps for Russian school texts
    substitutions = [
        (r"\bд/з\b", "дз"),
        (r"\bд 3\b", "дз"),
        (r"\bупр[.,]?\s*№?\s*(\d+)\b", r"упр. №\1"),
        (r"\bномер\s+(\d+)\b", r"№ \1"),
        (r"\bклассная\s+раб[о0]та\b", "классная работа"),
        (r"\bдомашн[её]е\s+задан[и1]е\b", "домашнее задание"),
        (r"\bалге6ра\b", "алгебра"),
        (r"\bгеоме[т7]рия\b", "геометрия"),
        (r"\bрусски[и1]\s+язык\b", "русский язык"),
        (r"\bсочинени[её]\b", "сочинение"),
    ]
    for pat, rep in substitutions:
        value = re.sub(pat, rep, value, flags=re.IGNORECASE)

    # normalize punctuation around numbers and dates
    value = re.sub(r"(\d)\s*[:;]\s*(\d{2})", r"\1:\2", value)
    value = re.sub(r"\b(\d{1,2})\s*[\.,-]\s*(\d{1,2})\b", r"\1.\2", value)
    if not preserve_formula:
        value = re.sub(r"(?<=\d)\s*[xх]\s*(?=\d)", " * ", value)
    return value


def _post_correct_ocr_text(text: str, *, provider, preserve_formula: bool = False) -> str:
    value = (text or "").strip()
    if not value:
        return ""
    try:
        # lightweight LLM cleanup; we keep formulas untouched in math mode
        polished = provider.polish_transcript(value)
        if polished and polished.strip():
            return _normalize_ocr_ru_text(polished.strip(), preserve_formula=preserve_formula)
    except Exception:
        pass
    return value


def _apply_school_dictionary(text: str) -> str:
    value = text or ""
    replacements = {
        "домашнее задание": "домашнее задание",
        "упр ": "упр. ",
        "номер ": "№ ",
        "классная работа": "классная работа",
        "контрольная работа": "контрольная работа",
        "самостоятельная работа": "самостоятельная работа",
    }
    for bad, good in replacements.items():
        value = value.replace(bad, good)
    return value


def _ocr_retry_modes(mode: str, quality: dict[str, Any]) -> list[str]:
    if mode in {"board", "math"}:
        return [mode, "auto"]
    seq = ["auto", "board", "math"]
    if quality.get("has_glare"):
        seq = ["board", "auto", "math"]
    return seq


def _assess_image_quality(image_bytes: bytes) -> dict[str, Any]:
    try:
        import io
        import cv2
        import numpy as np
        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        # Ускорение: оценка блюра/бликов на уменьшенной копии
        img.thumbnail((960, 960), Image.Resampling.LANCZOS)
        arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        bright = (gray > 245).sum()
        glare_ratio = float(bright) / float(gray.size or 1)
        return {
            "blur_score": round(blur_score, 2),
            "glare_ratio": round(glare_ratio, 4),
            "is_blurry": blur_score < 65.0,
            "has_glare": glare_ratio > 0.12,
        }
    except Exception:
        return {"blur_score": 0.0, "glare_ratio": 0.0, "is_blurry": False, "has_glare": False}


def _log_ocr_metric(
    *,
    mode: str,
    confidence: float,
    quality: dict[str, Any],
    success: bool,
    chars: int,
    warnings: list[str],
) -> None:
    try:
        payload = {
            "ts": datetime.now(UTC).isoformat(),
            "mode": mode,
            "confidence": round(float(confidence or 0.0), 4),
            "success": bool(success),
            "chars": int(chars),
            "quality": quality,
            "warnings": warnings[:3],
        }
        log_dir = Path("logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / "ocr_metrics.log").open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        return


def _replace_latin_homoglyphs(text: str) -> str:
    char_map = {
        "A": "А", "a": "а",
        "B": "В", "b": "в",
        "C": "С", "c": "с",
        "E": "Е", "e": "е",
        "H": "Н", "h": "н",
        "K": "К", "k": "к",
        "M": "М", "m": "м",
        "O": "О", "o": "о",
        "P": "Р", "p": "р",
        "T": "Т", "t": "т",
        "X": "Х", "x": "х",
        "Y": "У", "y": "у",
    }
    return "".join(char_map.get(ch, ch) for ch in text)


def _fix_common_school_words(text: str) -> str:
    import difflib

    vocab = [
        "сочинение",
        "задание",
        "упражнение",
        "пример",
        "номер",
        "задача",
        "контрольная",
        "домашнее",
        "работа",
        "русский",
        "алгебра",
        "геометрия",
        "физика",
        "история",
    ]

    def repl(match):
        token = match.group(0)
        lower = token.lower()
        best = difflib.get_close_matches(lower, vocab, n=1, cutoff=0.72)
        if not best:
            return token
        fixed = best[0]
        if token[:1].isupper():
            fixed = fixed.capitalize()
        return fixed

    return re.sub(r"[А-Яа-яЁё]{5,}", repl, text)



def decompose_task(subject: str, description: str, complexity: str | None = None) -> dict[str, Any]:
    provider = get_ai_provider()
    raw = provider.decompose_task(subject, description, complexity) or {}
    result = ai_schemas.normalize_decomposition(raw)
    steps = result.get("steps") or []
    if not steps:
        steps = [
            f"Прочитать условие по теме {subject}",
            "Зафиксировать вопросы, где непонятно",
            "Сделать первый черновой подход",
            "Проверить и доработать решение",
        ]
    return {
        "steps": steps[:7],
        "confidence": result.get("confidence", 0.35 if not raw else result.get("confidence", 0.7)),
        "model": raw.get("model") or ("rule-fallback" if not raw else "ai-provider"),
    }



def generate_reminder(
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
    provider = get_ai_provider()
    raw = provider.generate_reminder(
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
    ) or {}
    norm = ai_schemas.normalize_reminder(raw)
    if norm.get("message"):
        return {**norm, "model": raw.get("model") or "ai-provider"}
    return _fallback_reminder(urgency=urgency, subject=subject, hours_left=hours_left, role=role)


def rule_reminder_for_notify(
    *,
    subject: str,
    urgency: str,
    hours_left: int | None = None,
    role: str = "student",
) -> dict[str, Any]:
    return _fallback_reminder(urgency=urgency, subject=subject, hours_left=hours_left, role=role)


def _fallback_reminder(*, urgency: str, subject: str, hours_left: int | None, role: str) -> dict[str, Any]:
    urgency = ai_schemas.validate_urgency(urgency)
    if urgency == "overdue":
        msg = f"Задача по предмету «{subject}» просрочена. Сделайте маленький шаг прямо сейчас — это снимет напряжение."
        tone = "supportive"
    elif urgency == "critical":
        msg = (
            f"До дедлайна меньше 4 часов ({hours_left}ч). "
            f"Начните с самого простого шага по предмету «{subject}» — это займёт 5-10 минут."
        )
        tone = "urgent"
    elif urgency == "soon":
        msg = f"Скоро дедлайн по «{subject}». Сделайте первый шаг сегодня, чтобы не спешить завтра."
        tone = "medium"
    else:
        msg = f"По «{subject}» есть запас времени. Начать с маленького шага сегодня — лучший вариант."
        tone = "soft"
    if role == "parent":
        msg = "Ребёнку сейчас полезно мягкое напоминание. " + msg
    return {"message": msg, "tone": tone, "model": "rule-fallback"}



def generate_progress_insight(subject: str, status: str, progress_events: list[str]) -> dict[str, Any]:
    provider = get_ai_provider()
    raw = provider.generate_progress_insight(subject=subject, status=status, progress_events=progress_events) or {}
    norm = ai_schemas.normalize_insight(raw)
    if norm["insight"] or norm["recommendation"]:
        return {**norm, "model": raw.get("model") or "ai-provider"}
    return {
        "insight": f"По предмету «{subject}» текущий статус — {status}.",
        "recommendation": "Сделайте следующий маленький шаг и обновите статус после выполнения.",
        "model": "rule-fallback",
    }



def generate_progress_summary(period: str, stats: dict[str, Any]) -> dict[str, Any]:
    provider = get_ai_provider()
    raw = provider.generate_progress_summary(period=period, stats=stats) or {}
    norm = ai_schemas.normalize_summary(raw)
    total = stats.get("total", 0)
    done = stats.get("done", 0)
    overdue = stats.get("overdue", 0)
    ratio = (done / total) if total else 0
    prev_ratio = stats.get("prev_ratio")
    if isinstance(prev_ratio, (int, float)):
        if ratio > prev_ratio + 0.05:
            trend = "up"
        elif ratio < prev_ratio - 0.05:
            trend = "down"
        else:
            trend = "flat"
    else:
        trend = "up" if ratio >= 0.7 else ("flat" if ratio >= 0.4 else "down")
    best_day = stats.get("best_day") or "—"
    weak_subject = stats.get("weak_subject") or "—"
    if norm["summary"]:
        result = {**norm, "model": raw.get("model") or "ai-provider"}
        result.setdefault("trend", trend)
        result.setdefault("best_day", best_day)
        result.setdefault("weak_subject", weak_subject)
        result.setdefault("two_win_moments", stats.get("win_moments") or [])
        return result
    summary = f"За {period}: выполнено {done} из {total}" if total else "Пока задач нет."
    if overdue:
        summary += f", просрочено — {overdue}"
    highlights: list[str] = []
    if done:
        highlights.append(f"Закрыто задач: {done}")
    if overdue:
        highlights.append(f"Требуют внимания: {overdue}")
    if weak_subject and weak_subject != "—":
        highlights.append(f"Чаще откладывается: {weak_subject}")
    wins: list[str] = list(stats.get("win_moments") or [])
    if not wins and done:
        wins.append(f"Вы закрыли {done} задач — это движение вперёд.")
    if not wins and best_day and best_day != "—":
        wins.append(f"Самый продуктивный день: {best_day}.")
    return {
        "summary": summary,
        "highlights": highlights,
        "attention": "Обратите внимание на просрочки — один маленький шаг уже поможет." if overdue else "Держите темп, всё ок.",
        "trend": trend,
        "best_day": best_day,
        "weak_subject": weak_subject,
        "two_win_moments": wins[:2],
        "model": "rule-fallback",
    }



def generate_smart_plan(
    *,
    free_window: str,
    quiet_hours: str,
    tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    provider = get_ai_provider()
    raw = provider.generate_smart_plan(free_window=free_window, quiet_hours=quiet_hours, tasks=tasks) or {}
    norm = ai_schemas.normalize_plan(raw)
    if norm["plan"]:
        return {**norm, "model": raw.get("model") or "ai-provider"}
    # fallback: простой эвристический план
    plan = []
    starts = ["16:30", "17:15", "18:15"]
    for i, task in enumerate(tasks[:3]):
        plan.append(
            {
                "time": starts[i] if i < len(starts) else f"{17 + i}:00",
                "task": f"{task.get('subject', 'Задача')}: {task.get('description', '')[:80]}",
                "why": "Начать с короткой задачи, чтобы войти в поток" if i == 0 else "Продолжить в рабочем ритме",
            }
        )
    return {
        "plan": plan,
        "note": "План можно сдвигать. Главное — стартовать и сделать первый шаг.",
        "model": "rule-fallback",
    }



def generate_focus_support(
    *,
    stage: str,
    subject: str,
    description: str,
    minutes: int,
) -> dict[str, Any]:
    stage = (stage or "pre").lower().strip()
    if stage not in {"pre", "in", "post"}:
        stage = "pre"
    provider = get_ai_provider()
    raw = provider.generate_focus_support(stage=stage, subject=subject, description=description, minutes=minutes) or {}
    norm = ai_schemas.normalize_focus(raw)
    if norm["message"]:
        return {**norm, "stage": stage, "model": raw.get("model") or "ai-provider"}
    if stage == "pre":
        msg = f"Перед стартом: определите одну маленькую цель по «{subject}» на {minutes} минут."
        hint = "Например, решить первые два пункта или написать 5 предложений."
    elif stage == "in":
        msg = f"Вы в фокусе. Не переключайтесь. Держим внимание на «{subject}»."
        hint = "Если появилась мысль о другом — запишите её и вернитесь к задаче."
    else:
        msg = "Отличная работа. Сделайте маленькую паузу и отметьте прогресс."
        hint = "Запишите, что сделано, и какой следующий шаг."
    return {"message": msg, "goal_hint": hint, "stage": stage, "model": "rule-fallback"}



def teacher_assist(*, raw_text: str, due_iso: str | None = None, class_name: str | None = None) -> dict[str, Any]:
    provider = get_ai_provider()
    raw = provider.teacher_assist(raw_text=raw_text, due_iso=due_iso, class_name=class_name) or {}
    norm = ai_schemas.normalize_teacher_assist(raw)
    if norm["improved_description"]:
        return {**norm, "model": raw.get("model") or "ai-provider"}
    # fallback
    return {
        "improved_title": raw_text[:60] or "Задание",
        "improved_description": raw_text or "Уточните формулировку задания.",
        "load_estimate": "25-40 мин",
        "warnings": _deadline_warnings(due_iso),
        "student_preview": "Ученик увидит: предмет, описание, дедлайн и первый шаг, который предложит AI.",
        "model": "rule-fallback",
    }


def _deadline_warnings(due_iso: str | None, estimated_time: int = 0, complexity: str = "") -> list[str]:
    if not due_iso:
        return ["Дедлайн не задан — ученик с большой вероятностью отложит задачу."]
    try:
        due = datetime.fromisoformat(due_iso)
    except Exception:
        return ["Дедлайн указан некорректно."]
    now = datetime.now(UTC).replace(tzinfo=None)
    hours = (due - now).total_seconds() / 3600.0
    warns: list[str] = []
    if hours <= 0:
        warns.append("Дедлайн в прошлом — задание появится как уже просроченное.")
        return warns
    if hours < 3:
        warns.append("Меньше 3 часов до дедлайна — слишком жёстко для школьника.")
    elif hours < 12:
        warns.append("Дедлайн меньше 12 часов — ученики могут не успеть. Рассмотрите ±1 день.")
    # соотношение нагрузки и срока
    if estimated_time and hours < (estimated_time / 60.0) * 2:
        warns.append(
            f"Оценочное время {estimated_time} мин, а до дедлайна только {hours:.1f} ч — "
            "окно для работы слишком узкое."
        )
    if complexity == "hard" and hours < 24:
        warns.append("Сложная задача с дедлайном <24ч — у слабых учеников нет шанса догнать.")
    return warns


def _ollama_one_shot_ok(d: dict[str, Any] | None) -> bool:
    if not d or not isinstance(d, dict):
        return False
    return bool(
        str(d.get("subject") or "").strip()
        or str(d.get("description") or "").strip()
        or str(d.get("title") or "").strip()
    )


def _quick_rule_steps(description: str) -> list[str]:
    d = (description or "").strip()
    if len(d) < 8:
        return [
            "Открыть материалы по теме",
            "Выполнить по образцу из урока",
            "Проверить ответ",
        ]
    return [
        "Прочитать условие целиком",
        "Выписать главное и неизвестные термины",
        "Решить по шагам и свериться с конспектом",
    ]



def ingest_and_preview(
    *,
    raw_text: str,
    source_type: str = "text",
    hinted_due_iso: str | None = None,
    class_name: str | None = None,
    include_assist: bool = True,
    include_steps: bool = True,
    student_free_minutes: int | None = None,
    initial_draft: dict[str, Any] | None = None,
    fast_photo: bool = False,
) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        return {
            "ok": False,
            "reason": "Пустой ввод. Добавьте текст, фото или голос.",
            "source_type": source_type,
        }

    if fast_photo:
        include_assist = False

    subj = (initial_draft or {}).get("subject") if isinstance(initial_draft, dict) else None
    desc = (initial_draft or {}).get("description") if isinstance(initial_draft, dict) else None
    usable_draft = bool(
        initial_draft
        and isinstance(initial_draft, dict)
        and (
            (subj and str(subj).strip())
            or (desc and str(desc).strip())
        )
    )
    skip_extra_ai = False
    assist: dict[str, Any] | None = None

    if usable_draft:
        draft = dict(initial_draft)
        if not draft.get("raw_input"):
            draft["raw_input"] = text
        if fast_photo:
            skip_extra_ai = True
    elif settings.ai_provider.strip().lower() == "ollama":
        shot = OllamaProvider().one_shot_ingest_preview(text)
        if shot and _ollama_one_shot_ok(shot):
            parsed = ai_schemas.normalize_parsed_task(shot, fallback_text=text, source_type=source_type)
            steps_os = list(parsed.get("steps") or [])[:5]
            draft = {
                **parsed,
                "steps": steps_os,
                "model": "ollama-one-shot",
                "raw_input": text,
            }
            est0 = int(parsed.get("estimated_time") or 25)
            wr = shot.get("warnings") if isinstance(shot.get("warnings"), list) else []
            wr_clean = [str(x).strip() for x in wr if str(x).strip()][:4]
            assist_raw = {
                "improved_title": str(parsed.get("title") or ""),
                "improved_description": str(parsed.get("description") or ""),
                "load_estimate": f"{est0}-{est0 + 25} мин",
                "warnings": wr_clean,
                "student_preview": str(shot.get("student_preview") or "").strip(),
            }
            assist = {**ai_schemas.normalize_teacher_assist(assist_raw), "model": "ollama-one-shot"}
            skip_extra_ai = True
        else:
            draft = _fallback_parse_task(text, source_type)
            draft["steps"] = _quick_rule_steps(draft.get("description") or text)
            skip_extra_ai = True
    else:
        draft = parse_task_draft(raw_input=text, source_type=source_type)

    # hinted_due, если в черновике пусто
    # Но явная дата в тексте пользователя всегда главнее AI/fallback.
    due_iso = draft.get("due_at") or hinted_due_iso
    explicit_due = _infer_due_datetime(text)
    if explicit_due:
        due_iso = explicit_due.isoformat()
    deadline_analysis = _deadline_analysis(raw_text=text, due_iso=due_iso)

    steps = list(draft.get("steps") or [])[:5]
    need_decompose = include_steps and not steps

    if skip_extra_ai:
        pass
    elif include_assist and need_decompose:
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_assist = pool.submit(
                    teacher_assist, raw_text=text, due_iso=due_iso, class_name=class_name
                )
                fut_steps = pool.submit(
                    decompose_task,
                    draft.get("subject") or "",
                    draft.get("description") or text,
                    draft.get("complexity"),
                )
                assist = fut_assist.result()
                decomposed = fut_steps.result()
            steps = list(decomposed.get("steps") or [])[:5]
        except Exception:
            assist = None
            steps = []
            if include_assist:
                try:
                    assist = teacher_assist(raw_text=text, due_iso=due_iso, class_name=class_name)
                except Exception:
                    assist = None
            if need_decompose:
                try:
                    decomposed = decompose_task(
                        subject=draft.get("subject") or "",
                        description=draft.get("description") or text,
                        complexity=draft.get("complexity"),
                    )
                    steps = list(decomposed.get("steps") or [])[:5]
                except Exception:
                    steps = []
    else:
        if include_assist:
            try:
                assist = teacher_assist(raw_text=text, due_iso=due_iso, class_name=class_name)
            except Exception:
                assist = None
        if need_decompose:
            try:
                decomposed = decompose_task(
                    subject=draft.get("subject") or "",
                    description=draft.get("description") or text,
                    complexity=draft.get("complexity"),
                )
                steps = list(decomposed.get("steps") or [])[:5]
            except Exception:
                steps = []

    # Anti-overload: объединяем предупреждения assist + deadline + сложность+время
    warnings: list[str] = []
    try:
        est = int(draft.get("estimated_time") or 0)
    except Exception:
        est = 0
    complexity = (draft.get("complexity") or "medium").lower()
    if assist:
        warnings.extend([w for w in (assist.get("warnings") or []) if w])
    warnings.extend(_deadline_warnings(due_iso, estimated_time=est, complexity=complexity))
    if est >= 90 and complexity == "hard":
        warnings.append("Задание объёмное и сложное. Рассмотрите разделение на две задачи.")
    if est >= 120:
        warnings.append(f"Оценка времени {est} мин — для школьника это много. Подумайте, не перегружено ли задание.")
    # Проверка формулировки: слишком коротко → риск двусмысленности
    if len(text) < 20 and not draft.get("subject"):
        warnings.append("Формулировка очень короткая — предмет легко перепутать. Добавьте контекст.")
    # Anti-overload vs свободное окно ученика
    if student_free_minutes is not None and est and student_free_minutes >= 0:
        if est > student_free_minutes:
            warnings.append(
                f"После уроков и репетитора у ученика ~{student_free_minutes} мин свободного времени, "
                f"а задание требует ~{est} мин. Не помещается в окно — велик риск просрочки."
            )
    # Дубликаты
    seen: set[str] = set()
    deduped: list[str] = []
    for w in warnings:
        key = w.strip().lower()
        if key and key not in seen:
            seen.add(key)
            deduped.append(w)
    warnings = deduped

    anti_overload = {
        "is_overloaded": bool(warnings),
        "signals": warnings[:5],
        "estimated_time": est,
        "complexity": complexity,
    }

    # quality: уверенность и полнота полей
    confidence = float(draft.get("confidence") or 0.5)
    fields_present = sum(
        1 for key in ("subject", "title", "description", "due_at", "priority", "complexity")
        if draft.get(key)
    )
    has_steps = 1 if steps else 0
    has_first_step = 1 if draft.get("recommended_first_step") else 0
    # шкала: confidence (до 60), fields (до 30), steps (до 10)
    quality_score = int(
        min(60, confidence * 60)
        + min(30, fields_present * 5)
        + has_steps * 5
        + has_first_step * 5
    )
    quality_score = max(0, min(100, quality_score))
    if warnings:
        quality_score = max(0, quality_score - 10)
    if quality_score >= 80:
        quality_label = "Отличный результат AI"
    elif quality_score >= 60:
        quality_label = "Хорошо — можно редактировать и выдавать"
    elif quality_score >= 40:
        quality_label = "Средне — проверьте поля и дедлайн"
    else:
        quality_label = "Низкое качество — перепишите формулировку"

    # AI-статус: если все вызовы упали на fallback — добавим warning в UI.
    model_name = draft.get("model") or "ai-provider"
    ai_status: dict[str, Any] = {"used": True, "mode": "ai", "reason": None}
    if model_name in {"rule-fallback", "ollama-one-shot"}:
        chat_err = _get_last_chat_error_message()
        ai_status = {
            "used": model_name == "ollama-one-shot",
            "mode": model_name,
            "reason": (
                None
                if model_name == "ollama-one-shot"
                else (chat_err or "Сервис недоступен — использован локальный парсер.")
            ),
        }

    preview = {
        "ok": True,
        "source_type": source_type,
        "raw_text": text,
        "subject": draft.get("subject") or "",
        "title": draft.get("title") or draft.get("subject") or "",
        "description": draft.get("description") or "",
        "due_at": due_iso,
        "priority": draft.get("priority") or "medium",
        "complexity": complexity,
        "estimated_time": est or 25,
        "tags": draft.get("tags") or [],
        "confidence": confidence,
        "quality_score": quality_score,
        "quality_label": quality_label,
        "recommended_first_step": draft.get("recommended_first_step") or "",
        "steps": steps[:5],
        "model": model_name,
        "ai_status": ai_status,
        "assist": assist or {},
        "anti_overload": anti_overload,
        "student_preview": (assist or {}).get("student_preview") or (
            f"Ученик увидит: {draft.get('subject','предмет')} · {draft.get('title') or ''} · дедлайн {due_iso or 'не задан'}."
        ),
        "recommendations": {
            "assignment_hint": _assignment_hint(complexity, est),
            "deadline_hint": _deadline_hint(due_iso),
            "recommended_due_at": _recommended_due_at(due_iso, estimated_time=est, complexity=complexity),
        },
        "deadline_analysis": deadline_analysis,
    }
    return preview


_WEEKDAY_ALIASES: dict[int, tuple[str, ...]] = {
    0: ("понедельник", "понедельника", "пн"),
    1: ("вторник", "вторника", "вт"),
    2: ("среду", "среда", "среды", "ср"),
    3: ("четверг", "четверга", "чт"),
    4: ("пятницу", "пятница", "пятницы", "пт"),
    5: ("субботу", "суббота", "субботы", "сб"),
    6: ("воскресенье", "воскресенья", "вс"),
}
_MONTH_ALIASES: dict[int, tuple[str, ...]] = {
    1: ("января", "январь", "янв"),
    2: ("февраля", "февраль", "фев"),
    3: ("марта", "март", "мар"),
    4: ("апреля", "апрель", "апр"),
    5: ("мая", "май"),
    6: ("июня", "июнь", "июн"),
    7: ("июля", "июль", "июл"),
    8: ("августа", "август", "авг"),
    9: ("сентября", "сентябрь", "сен", "сент"),
    10: ("октября", "октябрь", "окт"),
    11: ("ноября", "ноябрь", "ноя"),
    12: ("декабря", "декабрь", "дек"),
}


def _infer_due_datetime(raw_text: str) -> datetime | None:
    text = (raw_text or "").lower()
    if not text:
        return None
    now = datetime.now(UTC).replace(tzinfo=None)

    time_hour, time_minute = 20, 0
    m_time = re.search(r"(?:до|к)\s*(\d{1,2})[:.](\d{2})", text)
    if m_time:
        time_hour = max(0, min(23, int(m_time.group(1))))
        time_minute = max(0, min(59, int(m_time.group(2))))
    else:
        m_hour = re.search(r"(?:до|к)\s*(\d{1,2})\s*ч", text)
        if m_hour:
            time_hour = max(0, min(23, int(m_hour.group(1))))

    explicit = _extract_explicit_date(text, now, time_hour, time_minute)
    if explicit:
        return explicit

    if "послезавтра" in text:
        d = now + timedelta(days=2)
        return d.replace(hour=time_hour, minute=time_minute, second=0, microsecond=0)
    if "завтра" in text:
        d = now + timedelta(days=1)
        return d.replace(hour=time_hour, minute=time_minute, second=0, microsecond=0)
    if "сегодня" in text:
        d = now.replace(hour=time_hour, minute=time_minute, second=0, microsecond=0)
        if d <= now:
            d = now + timedelta(hours=2)
        return d

    for target_weekday, forms in _WEEKDAY_ALIASES.items():
        if any(re.search(rf"\b{re.escape(form)}\b", text) for form in forms):
            delta = (target_weekday - now.weekday()) % 7
            if delta == 0:
                delta = 7
            d = now + timedelta(days=delta)
            return d.replace(hour=time_hour, minute=time_minute, second=0, microsecond=0)
    return None


def _extract_explicit_date(text: str, now: datetime, hour: int, minute: int) -> datetime | None:
    # Numeric formats: 27.04 or 27/04 or 27-04-2026
    m_num = re.search(r"\b(\d{1,2})[./-](\d{1,2})(?:[./-](\d{4}))?\b", text)
    if m_num:
        day = int(m_num.group(1))
        month = int(m_num.group(2))
        year = int(m_num.group(3)) if m_num.group(3) else now.year
        due = _safe_datetime(year, month, day, hour, minute)
        if due:
            if not m_num.group(3) and due.date() < now.date():
                due2 = _safe_datetime(now.year + 1, month, day, hour, minute)
                return due2 or due
            return due

    # Russian month words: "27 апреля", "к 5 мая".
    # Important: scan ALL "number + word" pairs, because first pair can be
    # task number (e.g. "123 номер"), not a date.
    for m_word in re.finditer(r"\b(\d{1,2})\s+([а-яё]+)\b", text):
        day = int(m_word.group(1))
        month_word = m_word.group(2)
        month = _month_from_word(month_word)
        if not month:
            continue
        due = _safe_datetime(now.year, month, day, hour, minute)
        if due:
            if due.date() < now.date():
                due2 = _safe_datetime(now.year + 1, month, day, hour, minute)
                return due2 or due
            return due
    return None


def _month_from_word(word: str) -> int | None:
    w = (word or "").strip().lower()
    for month, aliases in _MONTH_ALIASES.items():
        if any(w == a for a in aliases):
            return month
    return None


def _safe_datetime(year: int, month: int, day: int, hour: int, minute: int) -> datetime | None:
    try:
        return datetime(year, month, day, hour, minute, 0, 0)
    except ValueError:
        return None


def _deadline_analysis(raw_text: str, due_iso: str | None) -> dict[str, Any]:
    text = (raw_text or "").lower()
    phrase = ""
    explicit_numeric = re.search(r"\b\d{1,2}[./-]\d{1,2}(?:[./-]\d{4})?\b", text)
    explicit_words = re.search(r"\b\d{1,2}\s+[а-яё]+\b", text)
    if explicit_numeric:
        phrase = explicit_numeric.group(0)
    elif explicit_words:
        phrase = explicit_words.group(0)
    for token in ("послезавтра", "завтра", "сегодня"):
        if token in text and not phrase:
            phrase = token
            break
    if not phrase:
        for forms in _WEEKDAY_ALIASES.values():
            for f in forms:
                if re.search(rf"\b{re.escape(f)}\b", text):
                    phrase = f
                    break
            if phrase:
                break
    source = "ai"
    if phrase:
        source = "calendar+nlp"
    return {
        "source": source,
        "phrase": phrase or "неявная дата",
        "resolved_due": due_iso,
        "hint": "Учтены текущая дата и календарь при расчёте срока.",
    }


def _get_last_chat_error_message() -> str | None:
    try:
        prov = get_ai_provider()
        last = getattr(prov, "last_chat_error", None) or {}
        if isinstance(last, dict):
            kind = last.get("kind")
            msg = (last.get("message") or "").strip()
            if kind and kind not in ("ok",) and msg:
                return msg
    except Exception:
        pass
    return None


def _assignment_hint(complexity: str, estimated_time: int) -> str:
    if complexity == "hard" or estimated_time >= 60:
        return "Сильному ученику — целиком. Слабому — через декомпозицию и поддержку."
    if complexity == "easy" and estimated_time <= 15:
        return "Отлично подходит всему классу как разминка."
    return "Можно выдать всему классу — нагрузка сбалансирована."


def _deadline_hint(due_iso: str | None) -> str:
    if not due_iso:
        return "Дедлайн не задан. Лучше указать срок, чтобы не откладывать."
    try:
        due = datetime.fromisoformat(due_iso)
    except Exception:
        return "Дедлайн указан некорректно."
    now = datetime.now(UTC).replace(tzinfo=None)
    hours = (due - now).total_seconds() / 3600.0
    if hours < 0:
        return "Дедлайн в прошлом — ученик увидит как просроченное."
    if hours < 12:
        return "Меньше 12 часов — очень жёстко. Рассмотрите ±1 день для комфортного темпа."
    if hours < 24:
        return "Срок до завтра — нормально для короткого задания."
    if hours < 72:
        return "Комфортный дедлайн. Ученик успеет спланировать."
    return "Мягкий дедлайн. Добавьте промежуточный напоминатель за день до срока."


def _recommended_due_at(due_iso: str | None, *, estimated_time: int, complexity: str) -> str | None:
    now = datetime.now(UTC).replace(tzinfo=None)
    min_hours = 12
    if complexity == "hard":
        min_hours = 24
    elif estimated_time >= 90:
        min_hours = 20
    elif estimated_time >= 45:
        min_hours = 16
    recommended = now + timedelta(hours=min_hours)
    if not due_iso:
        return recommended.replace(minute=0, second=0, microsecond=0).isoformat()
    try:
        due = datetime.fromisoformat(due_iso)
    except Exception:
        return recommended.replace(minute=0, second=0, microsecond=0).isoformat()
    if due < recommended:
        return recommended.replace(minute=0, second=0, microsecond=0).isoformat()
    return None



_TOXIC_WORDS = ("контроль", "заставить", "заставь", "наказать", "давлен", "требовать", "принудит")


def _strip_toxic(text: str) -> str:
    if not text:
        return text
    lowered = text.lower()
    if any(w in lowered for w in _TOXIC_WORDS):
        return (
            "Попробуйте мягкий разговор без оценок. Спросите, где именно трудно, и предложите помочь "
            "с одной задачей на 10-15 минут."
        )
    return text


def generate_parent_insight(stats: dict[str, Any]) -> dict[str, Any]:
    provider = get_ai_provider()
    raw = provider.parent_insight(stats=stats) or {}
    norm = ai_schemas.normalize_parent_insight(raw)
    overdue = stats.get("overdue", 0)
    done = stats.get("done", 0)
    total = stats.get("total", 0)
    if norm["insight"]:
        result = {**norm, "model": raw.get("model") or "ai-provider"}
        # Жёсткая очистка от токсичного контроля
        result["insight"] = _strip_toxic(result.get("insight", ""))
        result["support_tip"] = _strip_toxic(result.get("support_tip", ""))
        # Дополняем тройкой observation/why/soft_action, если провайдер не дал
        result.setdefault("observation", result.get("insight", ""))
        result.setdefault(
            "why",
            "Возможно, устал после школы, или тема действительно сложная."
            if overdue
            else "Ребёнок в рабочем ритме.",
        )
        result.setdefault("soft_action", result.get("support_tip", "Предложите помочь 10-15 минут без оценок."))
        return result
    if overdue > 0:
        headline = "Ребёнку нужна мягкая поддержка"
        observation = f"Есть {overdue} просроченных задач."
        why = "Возможно, задача показалась сложной, или просто не хватило сил/времени после школы."
        soft_action = (
            "Спросите, где именно трудно — без оценок. Предложите разобрать одну задачу вместе 10-15 минут."
        )
    elif total and done == total:
        headline = "Отличный ритм"
        observation = "Все задачи выполнены вовремя."
        why = "Ребёнок держит темп — это результат его усилий."
        soft_action = "Скажите, что вы заметили старание — искренняя похвала поддерживает мотивацию."
    else:
        headline = "Стабильно в работе"
        observation = f"Выполнено {done} из {total}. Просрочек нет." if total else "Активных задач пока немного."
        why = "Нагрузка умеренная. Ребёнок справляется."
        soft_action = "Периодически спрашивайте, чем помочь — без напоминаний про оценки."
    return {
        "headline": headline,
        "insight": observation,
        "support_tip": soft_action,
        "observation": observation,
        "why": why,
        "soft_action": soft_action,
        "model": "rule-fallback",
    }



def generate_daily_digest(
    *,
    tasks: list[dict[str, Any]],
    best_focus_time: str = "evening",
    free_window: str | None = None,
) -> dict[str, Any]:
    def rank(t: dict[str, Any]) -> tuple:
        status = str(t.get("status", "")).lower()
        try:
            due = datetime.fromisoformat(str(t.get("due_at") or "").replace("Z", ""))
        except Exception:
            due = None
        now = datetime.now(UTC).replace(tzinfo=None)
        hours = (due - now).total_seconds() / 3600.0 if due else 9999
        overdue = status == "overdue" or hours < 0
        priority_rank = {"high": 0, "medium": 1, "low": 2}.get(str(t.get("priority") or "medium").lower(), 1)
        return (0 if overdue else 1, hours, priority_rank)

    active = [t for t in tasks if str(t.get("status", "")).lower() not in {"done", "cancelled"}]
    active.sort(key=rank)
    top = active[:3]
    slot_map = {
        "morning": "сегодня 08:00-09:30",
        "afternoon": "сегодня 15:00-17:00",
        "evening": "сегодня 18:00-20:00",
    }
    best_slot = slot_map.get(best_focus_time, "сегодня вечером")
    if not top:
        return {
            "headline": "Сегодня чистое окно",
            "best_slot": best_slot,
            "priorities": [],
            "note": "Можно подтянуть хвосты или отдохнуть. Главное — маленький шаг каждый день.",
            "model": "rule-based",
        }
    priorities = []
    for t in top:
        priorities.append(
            {
                "title": t.get("subject") or t.get("title") or "Задача",
                "why": "Просрочено" if str(t.get("status")).lower() == "overdue" else
                        ("Дедлайн скоро" if t.get("due_at") else "Без дедлайна — закройте, пока помните"),
                "due_at": t.get("due_at"),
            }
        )
    return {
        "headline": f"3 приоритета на сегодня — лучший слот: {best_slot}",
        "best_slot": best_slot,
        "priorities": priorities,
        "note": "Начните с первой задачи. Небольшой разгон — и дальше пойдёт легче.",
        "free_window": free_window or "",
        "model": "rule-based",
    }


def generate_task_help(*, subject: str, description: str, question: str) -> dict[str, Any]:
    clean_q = (question or "").strip()
    if not clean_q:
        return {"answer": "Напишите, что именно непонятно в задании.", "steps": [], "confidence": 0.2, "model": "rule-fallback"}

    # Student help chat must try Ollama first to avoid template-like fallback answers.
    raw: dict[str, Any] = {}
    try:
        raw = OllamaProvider().task_help(subject=subject, description=description, question=clean_q) or {}
    except Exception:
        raw = {}

    answer = (raw.get("answer") or "").strip()
    steps = [str(s).strip() for s in (raw.get("steps") or []) if str(s).strip()]
    if answer:
        return {
            "answer": answer,
            "steps": steps[:6],
            "confidence": float(raw.get("confidence") or 0.7),
            "model": raw.get("model") or "ollama",
        }

    provider = get_ai_provider()
    if provider.__class__.__name__ != "OllamaProvider":
        raw = provider.task_help(subject=subject, description=description, question=clean_q) or {}
    else:
        raw = {}
    answer = (raw.get("answer") or "").strip()
    steps = [str(s).strip() for s in (raw.get("steps") or []) if str(s).strip()]
    if answer:
        return {
            "answer": answer,
            "steps": steps[:6],
            "confidence": float(raw.get("confidence") or 0.7),
            "model": raw.get("model") or "ai-provider",
        }
    # В рабочем чате не возвращаем шаблонные ответы.
    # Если Ollama недоступна, пусть фронт покажет явную ошибку и пользователь повторит попытку.
    return {
        "answer": "",
        "steps": [],
        "confidence": 0.0,
        "model": "unavailable",
        "error": _get_last_chat_error_message() or "Ollama не ответила. Проверьте, что сервис запущен и модель загружена.",
    }


def check_homework_photo(
    *,
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    subject_hint: str = "",
    previous_work_text: str = "",
) -> dict[str, Any]:
    ocr = ocr_task_image(image_bytes, mime_type=mime_type, mode="auto")
    if not ocr.get("ok"):
        return {
            "ok": False,
            "reason": ocr.get("reason") or "Не удалось распознать текст с фото.",
            "recognized_text": "",
            "analysis": None,
        }

    recognized = (ocr.get("text") or "").strip()
    if not recognized:
        return {
            "ok": False,
            "reason": "Не удалось получить текст для проверки.",
            "recognized_text": "",
            "analysis": None,
        }

    subject = (subject_hint or "Домашнее задание").strip()
    prev = (previous_work_text or "").strip()
    q_parts = [
        "Проверь работу ученика по этому тексту. Найди ошибки, что исправить и дай короткий итог. "
        "Если данных мало, напиши, что нужно лучше сфотографировать.",
    ]
    if prev:
        q_parts.append(
            "Ниже — отрывок из ранее сданной/оценённой работы по той же теме. "
            "Сравни: что улучшилось относительно прошлого раза, что осталось слабым, без повторения медицинских оценок — только по сути задания.\n"
            f"---\n{prev[:4000]}\n---"
        )
    help_payload = generate_task_help(
        subject=subject,
        description=recognized,
        question="\n\n".join(q_parts),
    )
    if not (help_payload.get("answer") or "").strip():
        return {
            "ok": False,
            "reason": help_payload.get("error") or "Не удалось проверить работу по фото.",
            "recognized_text": recognized,
            "analysis": None,
        }
    return {
        "ok": True,
        "recognized_text": recognized,
        "analysis": {
            "summary": help_payload.get("answer") or "",
            "issues": list(help_payload.get("steps") or [])[:6],
            "confidence": float(help_payload.get("confidence") or 0.0),
            "model": help_payload.get("model") or "ai-provider",
        },
    }


def grade_student_answer(
    *,
    subject: str,
    task_description: str,
    student_answer: str,
) -> dict[str, Any]:
    student_answer = (student_answer or "").strip()
    if len(student_answer) < 2:
        return {"ok": False, "error": "Введите ответ для проверки.", "result": None}
    desc = (task_description or "").strip() or "—"
    subj = (subject or "Задание").strip()
    help_payload = generate_task_help(
        subject=subj,
        description=desc,
        question=(
            "Ниже — ответ ученика. Сопоставь его с условием из поля description. "
            "Скажи, что сделано правильно, что пропущено или ошибочно, и что доработать. "
            "Без медицинских формулировок и оценок «в ступенях гимназии» — кратко и по делу.\n\n"
            f"Ответ ученика:\n{student_answer}"
        ),
    )
    if not (help_payload.get("answer") or "").strip():
        return {
            "ok": False,
            "error": help_payload.get("error") or "Не удалось проверить ответ.",
            "result": None,
        }
    return {
        "ok": True,
        "result": {
            "feedback": help_payload.get("answer") or "",
            "next_steps": list(help_payload.get("steps") or [])[:6],
            "confidence": float(help_payload.get("confidence") or 0.0),
            "model": help_payload.get("model") or "ai",
        },
    }


def generate_quiz_for_topic(*, topic: str) -> dict[str, Any]:
    t = (topic or "").strip()
    if len(t) < 3:
        return {"ok": False, "error": "Введите тему (от 3 символов).", "questions": []}
    prompt = (
        "Сгенерируй ровно 5 вопросов с вариантами ответа для самопроверки учеником. "
        "Верни СТРОГО валидный JSON без комментариев: "
        '{"questions": [ {"question": "текст", "options": ["A","B","C","D"], "correct_index": 0, "hint": "коротко"} ]} '
        "options — ровно 4 строки; correct_index 0..3. Тема: "
    ) + t
    ollama = OllamaProvider()
    raw: dict[str, Any] = {}
    try:
        raw = ollama._request_json(prompt) or {}
    except Exception:
        raw = {}
    items = raw.get("questions") if isinstance(raw, dict) else None
    if not isinstance(items, list) or not items:
        return {
            "ok": False,
            "error": "Модель не вернула вопросы. Повторите запрос или проверьте Ollama.",
            "questions": [],
        }
    out: list[dict[str, Any]] = []
    for it in items[:5]:
        if not isinstance(it, dict):
            continue
        q = str(it.get("question") or "").strip()
        opts = it.get("options")
        if not q or not isinstance(opts, list) or len([x for x in opts if str(x).strip()]) < 2:
            continue
        olist = [str(x).strip() for x in opts[:4]]
        while len(olist) < 4:
            olist.append("—")
        ci = it.get("correct_index")
        try:
            cidx = int(ci) if ci is not None else 0
        except (TypeError, ValueError):
            cidx = 0
        cidx = max(0, min(3, cidx))
        out.append(
            {
                "question": q,
                "options": olist,
                "correct_index": cidx,
                "hint": str(it.get("hint") or "").strip(),
            }
        )
    if not out:
        return {"ok": False, "error": "Не удалось разобрать вопросы. Повторите запрос.", "questions": []}
    return {"ok": True, "questions": out, "model": raw.get("model") or ollama._active_model_name()}


def generate_burnout_nudge(
    *,
    overdue_count: int,
    open_tasks: int,
    late_night_events: int,
    role: str = "student",
) -> dict[str, Any]:
    signals: dict[str, int | str] = {
        "overdue": overdue_count,
        "open_total": open_tasks,
        "late_night_hits_7d": late_night_events,
    }
    if overdue_count < 1 and late_night_events < 2:
        return {
            "ok": True,
            "signals": signals,
            "paragraph": (
                "По срокам сейчас спокойнее: сильного перенапряжения по графику не видно. "
                "Сохраняйте регулярные паузы — это помогает держать фокус."
            ),
            "level": "low",
            "model": "rule",
        }
    heur = f"Просроченных: {overdue_count}; невыполненных (активных): {open_tasks}; ночных обновлений за 7д: {late_night_events}."
    prompt = (
        "Ты образовательный коуч, не врач. Напиши ОДИН короткий абзац на русском (3–5 предложений) для пользователя, "
        f"роль: {role}. Данные (эвристика, не диагноз): {heur} "
        "Совет: мягко про режим сна, дробление нагрузки, план на неделю. "
        "Запрещено: слова 'депрессия', 'выгорание как болезнь', 'диагноз', 'лечение'. "
        "Можно осторожно сказать 'усталость' или 'нагрузка'."
    )
    ollama = OllamaProvider()
    try:
        raw = ollama._request_json(
            "Верни JSON: { \"paragraph\": \"текст\" }. " + prompt
        ) or {}
    except Exception:
        raw = {}
    p = (raw.get("paragraph") or raw.get("text") or "").strip() if isinstance(raw, dict) else ""
    if not p and isinstance(raw, dict):
        p = str(raw.get("message") or "").strip()
    if not p:
        p = (
            "По данным сроков заметны задержки или поздние сессии — попробуйте сократить вечерний экран в пользу сна и "
            "разбейте крупные задачи на 2–3 коротких шага. Это не оценка здоровья, а о работе с расписанием."
        )
    level = "medium" if overdue_count < 3 and late_night_events < 4 else "high"
    return {
        "ok": True,
        "signals": signals,
        "paragraph": p,
        "level": level,
        "model": raw.get("model") if isinstance(raw, dict) and raw.get("model") else ollama._active_model_name(),
    }


def _template_idea_for_subject(grade: int, subject: str) -> dict[str, str]:
    g = max(1, min(11, int(grade)))
    return {
        "subject": subject,
        "title": f"Закрепление: {subject}",
        "idea": (
            f"Краткое письменное задание на 15–25 минут для {g} класса по «{subject}»: "
            "повторить ключевые пункты параграфа учебника и выполнить 2–3 типовых упражнения."
        ),
    }


def _map_item_to_teacher_subject(
    it: dict[str, Any],
    subject_labels: list[str],
    subject_keys: list[str],
) -> dict[str, str] | None:
    idea = str(it.get("idea") or "").strip()
    if not idea:
        return None
    sk = str(it.get("subject_key") or "").strip().lower()
    subj = str(it.get("subject") or "").strip()
    if sk and subject_keys:
        try:
            idx = subject_keys.index(sk)
            if 0 <= idx < len(subject_labels):
                subj = subject_labels[idx]
        except ValueError:
            pass
    if not subject_labels:
        return None
    labels_lower = {L.strip().lower(): L for L in subject_labels}
    subj_l = subj.lower()
    if subj_l in labels_lower:
        canon = labels_lower[subj_l]
    else:
        canon = None
        for L_low, L in labels_lower.items():
            if L_low and (L_low in subj_l or subj_l in L_low):
                canon = L
                break
        if not canon:
            return None
    title = str(it.get("title") or "").strip() or f"Работа: {canon}"
    return {"subject": canon, "title": title, "idea": idea}


def _dedupe_max_per_subject(
    items: list[dict[str, str]], subject_labels: list[str], max_per: int = 2
) -> list[dict[str, str]]:
    priority = {L: i for i, L in enumerate(subject_labels)}
    counts: dict[str, int] = {L: 0 for L in subject_labels}
    out: list[dict[str, str]] = []
    for it in items:
        s = it.get("subject")
        if s not in counts:
            continue
        if counts[s] >= max_per:
            continue
        out.append(it)
        counts[s] += 1
    return sorted(out, key=lambda x: priority.get(x.get("subject") or "", 99))


def _ensure_each_teacher_subject(
    items: list[dict[str, str]], grade: int, subject_labels: list[str]
) -> list[dict[str, str]]:
    have = {it["subject"] for it in items if it.get("subject")}
    out = list(items)
    for L in subject_labels:
        if L not in have:
            out.append(_template_idea_for_subject(grade, L))
            have.add(L)
    return _dedupe_max_per_subject(out, subject_labels, max_per=3)


def teacher_homework_suggestions(
    *, grade: int, subject_keys: list[str], subject_labels: list[str]
) -> dict[str, Any]:
    g = max(1, min(11, int(grade)))
    if not subject_labels:
        return {
            "ok": False,
            "items": [
                {
                    "subject": "Профиль",
                    "title": "Укажите предметы",
                    "idea": "В настройках профиля отметьте предметы, которые вы преподаёте — подбор заданий строится только по этому списку.",
                }
            ],
            "note": "Добавьте предметы в профиле учителя.",
            "model": "rule-fallback",
        }
    subs_text = ", ".join(subject_labels)
    provider = get_ai_provider()
    raw: dict[str, Any] = {}
    try:
        raw = (
            provider.suggest_homework_ideas(
                grade=g, subjects_ru=subs_text, subject_keys=subject_keys or None
            )
            or {}
        )
    except Exception:
        raw = {}
    norm: list[dict[str, str]] = []
    items = raw.get("items") if isinstance(raw, dict) else None
    if isinstance(items, list):
        for it in items:
            if not isinstance(it, dict):
                continue
            mapped = _map_item_to_teacher_subject(it, subject_labels, subject_keys)
            if mapped:
                norm.append(mapped)
    norm = _dedupe_max_per_subject(norm, subject_labels, max_per=2)
    merged = _ensure_each_teacher_subject(norm, g, subject_labels)
    ai_ok = bool(norm)
    note_core = str(raw.get("note") or "").strip()
    if not ai_ok:
        note_tail = "Идеи дополнены шаблонами по вашим предметам — проверьте формулировки перед выдачей."
        note = f"{note_core} {note_tail}".strip() if note_core else note_tail
    else:
        note = note_core
    return {
        "ok": ai_ok,
        "items": merged[: 2 * len(subject_labels) + 2],
        "note": note,
        "model": str(raw.get("model") or ("ai-provider" if ai_ok else "rule-fallback")),
    }
