import json
from urllib import request as urllib_request

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler as fastapi_http_exception_handler
from fastapi.exceptions import HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session
from starlette.middleware.sessions import SessionMiddleware

from app.routes.api import router as api_router
from app.routes.auth import router as auth_router
from app.routes.web import router as web_router
from app.config import settings, STATIC_ROOT
from app.db import SessionLocal, ensure_schema


app = FastAPI(title=settings.app_name)
app.mount("/static", StaticFiles(directory=str(STATIC_ROOT)), name="static")
app.add_middleware(
    SessionMiddleware,
    secret_key="smart-tracker-demo-secret",
    max_age=60 * 60 * 24 * 30,
    same_site="lax",
)

app.include_router(web_router)
app.include_router(auth_router)
app.include_router(api_router)

scheduler = BackgroundScheduler()


def _check_overdue_tasks() -> None:
    from app.models import TaskStatus
    from app.services.notifications import create_parent_reminder, create_student_reminder
    from app.services.tasks import normalize_now_utc, should_send_reminder, get_unfinished_tasks, mark_task_overdue

    db = SessionLocal()
    try:
        now = normalize_now_utc()
        tasks = get_unfinished_tasks(db)
        for task in tasks:
            if not should_send_reminder(task, now):
                continue
            create_student_reminder(db, task)
            create_parent_reminder(db, task)
            if task.status != TaskStatus.overdue and task.due_at <= now:
                mark_task_overdue(db, task, comment="Авто-проверка просрочки")
    finally:
        db.close()


def _start_scheduler() -> None:
    if not scheduler.running:
        scheduler.add_job(
            _check_overdue_tasks,
            "interval",
            seconds=settings.scheduler_interval_seconds,
            id="overdue-check",
            replace_existing=True,
        )
        scheduler.start()


def _clear_all_users() -> None:
    """DEV/TEST: удаляет всех пользователей и связанные данные при каждом запуске."""
    from app.models import (
        PasswordResetToken, Progress, Reminder, StudentParentLink,
        Task, TeacherStudentRoster, User, UserPreference,
    )
    db = SessionLocal()
    try:
        for model in (
            PasswordResetToken, Progress, Reminder, StudentParentLink,
            TeacherStudentRoster, Task, UserPreference, User,
        ):
            db.query(model).delete()
        db.commit()
        print("[startup] Все пользователи и данные очищены (тестовый режим).")
    except Exception as exc:
        db.rollback()
        print(f"[startup] Ошибка очистки: {exc}")
    finally:
        db.close()


@app.on_event("startup")
def startup_event() -> None:
    ensure_schema()
    _clear_all_users()
    _start_scheduler()


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    if exc.status_code == 401 and not request.url.path.startswith("/api"):
        return RedirectResponse("/login", status_code=303)
    return await fastapi_http_exception_handler(request, exc)


def run_preflight(db: Session) -> dict:
    ai_check = _check_openai() if settings.ai_provider.lower().strip() == "openai" else _check_ollama()
    checks = {
        "database": _check_database(db),
        "scheduler": {"ok": bool(scheduler.running), "details": "running" if scheduler.running else "not_running"},
        "telegram": _check_telegram_config(),
        "ai_provider": {"ok": ai_check["ok"], "details": f"{settings.ai_provider}:{ai_check['details']}"},
    }
    overall_ok = all(check["ok"] for check in checks.values())
    return {"ok": overall_ok, "checks": checks}


def _check_database(db: Session) -> dict:
    try:
        db.execute(text("SELECT 1"))
        return {"ok": True, "details": "connected"}
    except Exception as exc:
        return {"ok": False, "details": f"db_error: {exc}"}


def _check_telegram_config() -> dict:
    if not settings.telegram_enabled:
        return {"ok": True, "details": "telegram_disabled_in_env"}
    has_token = bool(settings.telegram_bot_token and settings.telegram_bot_token.strip())
    return {"ok": has_token, "details": "token_present" if has_token else "missing_bot_token"}


def _check_ollama() -> dict:
    payload = json.dumps({"model": "llama3.1", "prompt": "ping", "stream": False}).encode("utf-8")
    req = urllib_request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=2) as response:
            body = response.read().decode("utf-8")
        parsed = json.loads(body)
        has_response = bool(parsed.get("response"))
        return {"ok": has_response, "details": "reachable" if has_response else "no_response"}
    except Exception as exc:
        return {"ok": False, "details": f"ollama_unreachable: {exc}"}


def _check_openai() -> dict:
    has_key = bool(settings.openai_api_key and settings.openai_api_key.strip())
    has_model = bool(settings.openai_model and settings.openai_model.strip())
    if not has_key:
        return {"ok": False, "details": "missing_openai_api_key"}
    if not has_model:
        return {"ok": False, "details": "missing_openai_model"}
    return {"ok": True, "details": "configured"}


if __name__ == "__main__":
    import os
    import uvicorn

    _host = os.environ.get("HOST", "0.0.0.0")
    _port = int(os.environ.get("PORT", "8000"))
    print(
        f"TaskUP AI: http://127.0.0.1:{_port}/  "
        f"(если «localhost» не открывается — используйте 127.0.0.1; хост: {_host})"
    )
    uvicorn.run("app.main:app", host=_host, port=_port, reload=True)
