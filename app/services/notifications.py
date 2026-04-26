from __future__ import annotations

import json
import os
import secrets
import smtplib
from datetime import UTC, datetime, timedelta
from email.message import EmailMessage
from typing import Any
from urllib import parse, request as urllib_request

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings, telegram_bot_api_base_url
from app.models import Reminder, Task, User
from app.services.tasks import classify_urgency


def _telegram_request_proxies() -> dict[str, str] | None:
    p = (settings.telegram_proxy_url or "").strip()
    if p:
        return {"http": p, "https": p}
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        v = (os.environ.get(key) or "").strip()
        if v:
            return {"http": v, "https": v}
    return None


def _post_telegram_sendmessage(url: str, chat_id: str, text: str) -> dict[str, Any]:
    """POST sendMessage: requests если есть, иначе urllib (без внешних пакетов)."""
    data = {"chat_id": chat_id, "text": text}
    proxies = _telegram_request_proxies()
    timeout_sec = 6
    try:
        import requests  # type: ignore[import-not-found]
    except ImportError:
        requests = None  # type: ignore[misc, assignment]
    if requests is not None:
        r = requests.post(
            url,
            data=data,
            proxies=proxies,
            timeout=timeout_sec,
        )
        return json.loads(r.text)
    body = parse.urlencode(data).encode("utf-8")
    req = urllib_request.Request(url=url, data=body, method="POST")
    if proxies and list(proxies.values()):
        p = (proxies.get("https") or proxies.get("http") or "").strip()
        if p:
            proxy_handler = urllib_request.ProxyHandler({"https": p, "http": p})
            opener = urllib_request.build_opener(proxy_handler, urllib_request.HTTPSHandler())
            with opener.open(req, timeout=timeout_sec) as resp:  # type: ignore[union-attr]
                return json.loads(resp.read().decode("utf-8"))
    with urllib_request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def send_task_to_student(student_chat_id: str | None, message: str) -> bool:
    if not settings.telegram_enabled:
        return False
    if not student_chat_id or not settings.telegram_bot_token:
        print(f"[Telegram] skipped: {message}")
        return False
    if settings.telegram_log_only:
        print(f"[Telegram log-only] chat_id={student_chat_id} text={message[:500]}")
        return True
    base = telegram_bot_api_base_url()
    url = f"{base}/bot{settings.telegram_bot_token}/sendMessage"
    try:
        parsed = _post_telegram_sendmessage(url, str(student_chat_id), message)
        if not parsed.get("ok"):
            print(f"[Telegram] send failed: {parsed}")
            return False
        return True
    except Exception as exc:
        print(f"[Telegram] send error: {exc}")
        return False


def generate_telegram_link_code(db: Session, user: User, ttl_minutes: int = 10) -> str:
    code = f"{secrets.randbelow(10**6):06d}"
    user.telegram_link_code = code
    user.telegram_link_expires_at = datetime.now(UTC).replace(tzinfo=None) + timedelta(minutes=ttl_minutes)
    db.commit()
    return code


def consume_telegram_link_code(db: Session, code: str, chat_id: str) -> User | None:
    user = db.scalars(select(User).where(User.telegram_link_code == code)).first()
    if not user:
        return None
    expires_at = user.telegram_link_expires_at
    if not expires_at or expires_at < datetime.now(UTC).replace(tzinfo=None):
        return None
    user.telegram_chat_id = chat_id
    user.telegram_link_code = None
    user.telegram_link_expires_at = None
    db.commit()
    db.refresh(user)
    return user


def unlink_telegram(db: Session, user: User) -> None:
    user.telegram_chat_id = None
    user.telegram_link_code = None
    user.telegram_link_expires_at = None
    db.commit()


def generate_email_verification_token() -> str:
    return secrets.token_urlsafe(24)


def build_verification_link(base_url: str, token: str) -> str:
    return f"{base_url}/verify-email?token={token}"


def build_password_reset_link(base_url: str, token: str) -> str:
    return f"{base_url}/password/reset/{token}"


def send_password_reset_email(target_email: str, reset_link: str) -> tuple[bool, str]:
    body = (
        "Запрос на сброс пароля в TaskUP AI.\n\n"
        f"Чтобы установить новый пароль, перейдите по ссылке (действует 60 минут):\n{reset_link}\n\n"
        "Если вы не запрашивали сброс — просто проигнорируйте это письмо."
    )
    return send_plain_email(target_email, "Сброс пароля — TaskUP AI", body)


def send_verification_email(target_email: str, verify_link: str) -> tuple[bool, str]:
    if settings.email_verification_mode.lower() != "smtp":
        return False, "Email mode is not SMTP (dev fallback enabled)."

    if not settings.smtp_host or not settings.smtp_from_email:
        return False, "SMTP config is incomplete."
    if settings.smtp_username in {"your_login", "your_email@gmail.com"}:
        return False, "SMTP логин не настроен (указано шаблонное значение)."
    if settings.smtp_password in {"your_password_or_app_password", ""}:
        return False, "SMTP пароль не настроен (укажите app password/пароль SMTP)."

    message = EmailMessage()
    message["Subject"] = "Подтвердите email в TaskUP AI"
    message["From"] = settings.smtp_from_email
    message["To"] = target_email
    message.set_content(
        "Здравствуйте!\n\n"
        "Спасибо за регистрацию в TaskUP AI.\n"
        "Чтобы завершить регистрацию, подтвердите email по ссылке ниже:\n\n"
        f"{verify_link}\n\n"
        "Ссылка действует 24 часа. Если это были не вы, просто проигнорируйте письмо."
    )
    message.add_alternative(
        f"""
        <html>
          <body style="font-family: Arial, sans-serif; line-height: 1.45; color: #1f2937;">
            <h2 style="margin-bottom: 8px;">Подтверждение email в TaskUP AI</h2>
            <p>Здравствуйте!</p>
            <p>Спасибо за регистрацию. Чтобы завершить создание аккаунта, нажмите кнопку:</p>
            <p style="margin: 18px 0;">
              <a href="{verify_link}" style="background:#4f46e5;color:#fff;text-decoration:none;padding:10px 16px;border-radius:8px;display:inline-block;">
                Подтвердить email
              </a>
            </p>
            <p>Если кнопка не открывается, используйте ссылку:</p>
            <p><a href="{verify_link}">{verify_link}</a></p>
            <p style="color:#6b7280;">Ссылка действует 24 часа. Если это были не вы, просто проигнорируйте письмо.</p>
          </body>
        </html>
        """,
        subtype="html",
    )

    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=8) as smtp:
            if settings.smtp_use_tls:
                smtp.starttls()
            if settings.smtp_username:
                smtp.login(settings.smtp_username, settings.smtp_password)
            smtp.send_message(message)
        return True, "Verification email sent."
    except Exception as exc:  # noqa: BLE001
        return False, f"SMTP send failed: {exc}"


def send_plain_email(target_email: str, subject: str, body: str) -> tuple[bool, str]:
    if settings.email_verification_mode.lower() != "smtp":
        return False, "Email mode is not SMTP (dev fallback enabled)."
    if not settings.smtp_host or not settings.smtp_from_email:
        return False, "SMTP config is incomplete."

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = settings.smtp_from_email
    message["To"] = target_email
    message.set_content(body)

    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=8) as smtp:
            if settings.smtp_use_tls:
                smtp.starttls()
            if settings.smtp_username:
                smtp.login(settings.smtp_username, settings.smtp_password)
            smtp.send_message(message)
        return True, "Email sent."
    except Exception as exc:  # noqa: BLE001
        return False, f"SMTP send failed: {exc}"


def _prefs_context(user: User) -> dict:
    prefs = user.preferences
    if not prefs:
        return {
            "anti_mode": "balanced",
            "tone_pref": None,
            "quiet": None,
            "verbosity": None,
        }
    return {
        "anti_mode": prefs.anti_procrastination_mode,
        "tone_pref": getattr(prefs, "reminder_tone", None),
        "quiet": f"{prefs.quiet_hours_start}-{prefs.quiet_hours_end}",
        "verbosity": getattr(prefs, "ai_verbosity", None),
    }


def create_parent_reminder(db: Session, task: Task) -> Reminder | None:
    from app.services.ai_gateway import generate_reminder
    if not task.parent_id:
        return None
    parent = db.get(User, task.parent_id)
    if not parent:
        return None
    existing = db.scalars(
        select(Reminder)
        .where(Reminder.task_id == task.id)
        .where(Reminder.user_id == parent.id)
        .where(Reminder.sent.is_(False))
    ).first()
    if existing:
        return None
    ctx = _prefs_context(parent)
    urgency_obj = classify_urgency(task.due_at, task.status)
    reminder_ai = generate_reminder(
        subject=task.subject,
        description=task.description,
        urgency=urgency_obj.level,
        anti_procrastination_mode=ctx["anti_mode"],
        role="parent",
        hours_left=urgency_obj.hours_left,
        tone_preference=ctx["tone_pref"],
        quiet_hours=ctx["quiet"],
        verbosity=ctx["verbosity"],
    )
    reminder = Reminder(
        task_id=task.id,
        user_id=parent.id,
        channel="telegram",
        message=reminder_ai["message"],
        scheduled_at=datetime.utcnow(),
        sent=False,
    )
    db.add(reminder)
    db.commit()
    db.refresh(reminder)
    return reminder


def create_student_reminder(db: Session, task: Task) -> Reminder | None:
    from app.services.ai_gateway import generate_reminder
    student = db.get(User, task.student_id)
    if not student:
        return None
    existing = db.scalars(
        select(Reminder)
        .where(Reminder.task_id == task.id)
        .where(Reminder.user_id == student.id)
        .where(Reminder.sent.is_(False))
    ).first()
    if existing:
        return None
    ctx = _prefs_context(student)
    urgency_obj = classify_urgency(task.due_at, task.status)
    reminder_ai = generate_reminder(
        subject=task.subject,
        description=task.description,
        urgency=urgency_obj.level,
        anti_procrastination_mode=ctx["anti_mode"],
        role="student",
        hours_left=urgency_obj.hours_left,
        tone_preference=ctx["tone_pref"],
        quiet_hours=ctx["quiet"],
        verbosity=ctx["verbosity"],
    )
    reminder = Reminder(
        task_id=task.id,
        user_id=student.id,
        channel="telegram",
        message=reminder_ai["message"],
        scheduled_at=datetime.utcnow(),
        sent=False,
    )
    db.add(reminder)
    db.commit()
    db.refresh(reminder)
    return reminder
