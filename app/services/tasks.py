from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Progress, Reminder, StudentParentLink, StudentParentLinkStatus, Task, TaskStatus, User, UserRole


@dataclass(frozen=True)
class Urgency:
    level: str
    label: str
    color: str
    hours_left: int | None
    minutes_left: int | None
    progress_ratio: float

_URGENCY_LABELS = {
    "far": "Есть время",
    "soon": "Скоро",
    "critical": "Критически скоро",
    "overdue": "Просрочено",
}

_URGENCY_COLORS = {
    "far": "#22c55e",
    "soon": "#f59e0b",
    "critical": "#ef4444",
    "overdue": "#b91c1c",
}


def classify_urgency(due_at: datetime | None, status: str | TaskStatus | None = None, now: datetime | None = None) -> Urgency:
    status_value = status.value if isinstance(status, TaskStatus) else (status or "")
    now_dt = now or datetime.now(UTC).replace(tzinfo=None)
    if not due_at:
        return Urgency("soon", _URGENCY_LABELS["soon"], _URGENCY_COLORS["soon"], None, None, 0.5)

    delta = due_at - now_dt
    total_seconds = int(delta.total_seconds())
    hours_left = int(total_seconds // 3600)
    minutes_left = int(total_seconds // 60)

    if status_value == TaskStatus.overdue.value or total_seconds < 0:
        return Urgency("overdue", _URGENCY_LABELS["overdue"], _URGENCY_COLORS["overdue"], hours_left, minutes_left, 0.0)

    if hours_left < 4:
        level = "critical"
    elif hours_left < 24:
        level = "soon"
    else:
        level = "far"

    ratio = 1.0
    if hours_left < 48:
        ratio = max(0.05, hours_left / 48.0)

    return Urgency(level, _URGENCY_LABELS[level], _URGENCY_COLORS[level], hours_left, minutes_left, ratio)


def complexity_to_ru_label(complexity: str | None) -> str:
    value = (complexity or "medium").strip().lower()
    if value == "easy":
        return "простая"
    if value == "hard":
        return "сложная"
    return "средняя"


def calculate_task_points(complexity: str | None, estimated_minutes: int | None) -> int:
    base = {"easy": 8, "medium": 14, "hard": 22}.get((complexity or "medium").lower(), 14)
    minutes = max(5, min(180, int(estimated_minutes or 25)))
    time_bonus = min(10, max(0, (minutes - 20) // 20))
    return base + time_bonus


PRE_DEADLINE_WINDOWS = [timedelta(hours=24), timedelta(hours=2)]


def should_send_reminder(task: Task, now: datetime) -> bool:
    if task.status in (TaskStatus.done,):
        return False
    if task.due_at <= now:
        return True
    for window in PRE_DEADLINE_WINDOWS:
        if task.due_at - now <= window:
            return True
    return False


def normalize_now_utc() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def _local_hint(subject: str, status: str, hours_left: int) -> str:
    subj = subject or "задаче"
    if status == TaskStatus.done.value:
        return "Задача закрыта — загляните к следующей в списке."
    if status == TaskStatus.overdue.value:
        return f"По «{subj}» есть просрочка: выделите 10–15 минут на самый маленький шаг."
    if hours_left <= 2:
        return f"До дедлайна по «{subj}» мало времени: сделайте один короткий шаг прямо сейчас."
    if status == TaskStatus.new.value:
        return f"Начните с «{subj}»: откройте условие и выпишите первый шаг."
    return f"Продолжайте «{subj}»: зафиксируйте следующий шаг и обновите статус."


def build_student_next_action(task: Task | None) -> dict:
    if not task:
        return {
            "title": "Нет активной задачи",
            "message": "Попросите учителя назначить задание или создайте своё.",
            "urgency": "low",
        }

    now = datetime.now(UTC).replace(tzinfo=None)
    remaining = task.due_at - now
    hours_left = int(remaining.total_seconds() // 3600)
    message = _local_hint(task.subject, task.status.value, hours_left)

    if task.status == TaskStatus.done:
        return {"title": "Задача закрыта", "message": message, "urgency": "low"}
    if task.status == TaskStatus.overdue:
        return {"title": "Нужно закрыть просрочку", "message": message, "urgency": "critical"}
    if hours_left <= 2:
        return {"title": "Скоро дедлайн", "message": message, "urgency": "high"}
    if task.status == TaskStatus.new:
        return {"title": "Приступайте к выполнению задачи", "message": message, "urgency": "medium"}
    return {"title": "Держите фокус", "message": message, "urgency": "medium"}


_SUBJECTS: list[tuple[str, list[str]]] = [
    ("Математика", ["математик", "алгебр", "геометр", "матем"]),
    ("Русский язык", ["русск", "русског"]),
    ("Литература", ["литератур", "чтени"]),
    ("Английский язык", ["английск", "english"]),
    ("Физика", ["физик"]),
    ("Химия", ["хими"]),
    ("Биология", ["биолог"]),
    ("География", ["географ"]),
    ("История", ["истори"]),
    ("Обществознание", ["обществ"]),
    ("Информатика", ["информат", "программирован"]),
    ("Окружающий мир", ["окружа"]),
    ("Физкультура", ["физкультур", "физ-ра", "физра"]),
    ("Музыка", ["музык"]),
    ("ИЗО", ["рисован", "изо"]),
    ("Технология", ["технолог"]),
    ("Немецкий язык", ["немецк"]),
    ("Французский язык", ["французск"]),
    ("Астрономия", ["астроном"]),
    ("Экономика", ["эконом"]),
]

_FIRST_STEP: dict[str, str] = {
    "Математика": "Выпишите номер задания и условие, начните с примера-образца.",
    "Русский язык": "Прочитайте правило по теме урока и разберите 1–2 примера.",
    "Литература": "Прочитайте первый фрагмент и выпишите ключевые мысли.",
    "Английский язык": "Повторите слова по теме и переведите первое предложение.",
    "Физика": "Запишите известные величины и нужную формулу.",
    "Химия": "Выпишите уравнение реакции и расставьте коэффициенты.",
    "Биология": "Прочитайте параграф и выпишите 3 ключевых термина.",
    "География": "Откройте карту/атлас и отметьте нужный объект.",
    "История": "Выпишите даты и действующих лиц события.",
    "Обществознание": "Сформулируйте тему своими словами в 1 предложение.",
    "Информатика": "Откройте задачу в редакторе и разберите пример входа-выхода.",
}


def _extract_subject(text: str) -> str:
    low = text.lower()
    m = re.search(r"по\s+([а-яё]+)", low)
    if m:
        word = m.group(1)
        for canon, keys in _SUBJECTS:
            if any(word.startswith(k) for k in keys):
                return canon
    for canon, keys in _SUBJECTS:
        if any(k in low for k in keys):
            return canon
    return "Предмет"


def _extract_due_at(text: str, now: datetime | None = None) -> datetime:
    low = text.lower()
    now = now or datetime.now()

    hour, minute = 20, 0
    hm = re.search(r"до\s+(\d{1,2})[:.](\d{2})", low)
    if hm:
        hour = max(0, min(23, int(hm.group(1))))
        minute = max(0, min(59, int(hm.group(2))))
    else:
        hm2 = re.search(r"до\s+(\d{1,2})\s*ч", low)
        if hm2:
            hour = max(0, min(23, int(hm2.group(1))))

    base_date = now.date()
    if "послезавтра" in low:
        base_date = (now + timedelta(days=2)).date()
    elif "завтра" in low:
        base_date = (now + timedelta(days=1)).date()
    elif "сегодня" in low or "сегодняшн" in low:
        base_date = now.date()
    elif not hm and not re.search(r"до\s+\d", low):
        base_date = (now + timedelta(days=1)).date()

    due = datetime.combine(base_date, datetime.min.time()).replace(hour=hour, minute=minute)
    if due <= now and "сегодня" in low:
        due = now + timedelta(hours=2)
    return due


def _extract_description(text: str, subject: str) -> str:
    cleaned = text
    cleaned = re.sub(r"^(задание|дз|домашка|д/з)[:\-\s]*", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        cleaned = text
    return cleaned[:500]


def _first_step(subject: str) -> str:
    return _FIRST_STEP.get(
        subject,
        "Откройте задание и прочитайте условие, чтобы ничего не упустить.",
    )


def parse_task_text(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    if not text:
        now = datetime.now()
        return {
            "subject": "Предмет",
            "description": "",
            "due_at": now + timedelta(days=1),
            "recommended_first_step": _first_step("Предмет"),
        }
    subject = _extract_subject(text)
    due_at = _extract_due_at(text)
    description = _extract_description(text, subject)
    return {
        "subject": subject,
        "description": description,
        "due_at": due_at,
        "recommended_first_step": _first_step(subject),
    }


def set_task_status(db: Session, task: Task, status: TaskStatus, comment: str) -> None:
    if task.status == status:
        return
    task.status = status
    final_comment = comment
    if status == TaskStatus.done:
        points, difficulty = _task_points_and_difficulty(task)
        final_comment = f"{comment}. Отличная работа! +{points} баллов, задача {difficulty}."
    db.add(Progress(task_id=task.id, status=status.value, comment=final_comment))
    db.commit()


def mark_task_overdue(db: Session, task: Task, comment: str = "Задача стала просроченной") -> None:
    from app.services.notifications import create_parent_reminder, create_student_reminder
    set_task_status(db, task, TaskStatus.overdue, comment)
    create_student_reminder(db, task)
    create_parent_reminder(db, task)


def get_overdue_candidates(db: Session) -> list[Task]:
    now = datetime.utcnow()
    return db.scalars(
        select(Task).where(Task.status != TaskStatus.done).where(Task.due_at < now)
    ).all()


def get_unfinished_tasks(db: Session) -> list[Task]:
    return db.scalars(select(Task).where(Task.status != TaskStatus.done)).all()


def reminder_exists(db: Session, task_id: int, user_id: int) -> bool:
    existing = db.scalars(
        select(Reminder)
        .where(Reminder.task_id == task_id)
        .where(Reminder.user_id == user_id)
        .where(Reminder.sent.is_(False))
    ).first()
    return existing is not None


def _task_points_and_difficulty(task: Task) -> tuple[int, str]:
    complexity = "medium"
    estimated_time = 25
    try:
        payload = json.loads(task.ai_suggestions_json or "{}")
        complexity = payload.get("complexity") or complexity
        estimated_time = int(payload.get("estimated_time") or estimated_time)
    except Exception:
        pass
    return calculate_task_points(complexity, estimated_time), complexity_to_ru_label(complexity)


_MAX_CLIENT_DRAFT_BYTES = 200_000


def _draft_from_client_json(
    payload: str | None,
    *,
    fallback_text: str,
    source_type: str,
) -> dict | None:
    if not payload or not str(payload).strip():
        return None
    raw = str(payload).strip()
    if len(raw.encode("utf-8")) > _MAX_CLIENT_DRAFT_BYTES:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    subj = str(data.get("subject") or "").strip()
    title = str(data.get("title") or "").strip()
    desc = str(data.get("description") or "").strip()
    if not subj and not title and not desc:
        return None
    st = str(data.get("source_type") or source_type or "text").strip() or source_type
    raw_input = str(data.get("raw_input") or "").strip() or (fallback_text or "").strip()
    draft: dict = {
        "source_type": st,
        "subject": subj or title,
        "title": title or subj,
        "description": desc,
        "raw_input": raw_input,
    }
    due_at = data.get("due_at")
    if due_at is not None and str(due_at).strip():
        draft["due_at"] = str(due_at).strip()
    pr = data.get("priority")
    if pr is not None and str(pr).strip():
        draft["priority"] = str(pr).strip()
    cx = data.get("complexity")
    if cx is not None and str(cx).strip():
        draft["complexity"] = str(cx).strip().lower()
    try:
        et = int(data.get("estimated_time", 25) or 25)
        draft["estimated_time"] = max(1, min(1000, et))
    except (TypeError, ValueError):
        draft["estimated_time"] = 25
    try:
        conf = float(data.get("confidence", 0.0) or 0.0)
        draft["confidence"] = max(0.0, min(1.0, conf))
    except (TypeError, ValueError):
        draft["confidence"] = 0.0
    tags = data.get("tags")
    if isinstance(tags, list):
        draft["tags"] = [str(t).strip() for t in tags if str(t).strip()][:32]
    steps = data.get("steps")
    if isinstance(steps, list):
        clean = [str(s).strip() for s in steps if str(s).strip()][:20]
        draft["steps"] = [s[:500] for s in clean]
    fst = data.get("recommended_first_step")
    if fst is not None and str(fst).strip():
        draft["recommended_first_step"] = str(fst).strip()[:2000]
    model = data.get("model")
    if model is not None and str(model).strip():
        draft["model"] = str(model).strip()[:120]
    return draft


def create_teacher_tasks(
    db: Session,
    *,
    teacher: User,
    text: str,
    due_at: datetime | None,
    assignment_mode: str,
    class_name: str,
    student_id: int | None,
    parent_id: int | None,
    source_type: str = "text",
    progress_comment: str = "Задача создана",
    client_draft_json: str | None = None,
) -> int:
    from app.services.ai_gateway import parse_task_draft
    draft = _draft_from_client_json(client_draft_json, fallback_text=text, source_type=source_type)
    if not draft:
        draft = parse_task_draft(raw_input=text, source_type=source_type)
    parsed = parse_task_text(text)
    due_value = _resolve_due_at(draft_due=draft.get("due_at"), fallback=due_at)
    target_students = _resolve_target_students(db, teacher, assignment_mode, class_name, student_id)
    if not target_students:
        return 0

    created = 0
    for student in target_students:
        resolved_parent_id = parent_id or _get_confirmed_parent_id(db, student.id)
        task = Task(
            source_text=text,
            source_type=draft.get("source_type", source_type),
            subject=draft.get("title") or draft.get("subject") or parsed["subject"],
            description=draft.get("description") or parsed["description"],
            parse_confidence=float(draft.get("confidence", 0.0)),
            parse_raw_input=draft.get("raw_input", text),
            ai_suggestions_json=_ai_suggestions_payload(draft),
            due_at=due_value,
            status=TaskStatus.new,
            teacher_id=teacher.id,
            student_id=student.id,
            parent_id=resolved_parent_id,
        )
        db.add(task)
        db.commit()
        db.refresh(task)
        db.add(Progress(task_id=task.id, status=TaskStatus.new.value, comment=progress_comment))
        db.commit()
        _notify_student_new_task(student, task, draft)
        created += 1
    return created


def create_student_self_task(
    db: Session,
    *,
    student: User,
    text: str,
    due_at: datetime | None,
    source_type: str = "text",
    client_draft_json: str | None = None,
) -> Task:
    from app.services.ai_gateway import parse_task_draft
    draft = _draft_from_client_json(client_draft_json, fallback_text=text, source_type=source_type)
    if not draft:
        draft = parse_task_draft(raw_input=text, source_type=source_type)
    parsed = parse_task_text(text)
    due_value = _resolve_due_at(draft_due=draft.get("due_at"), fallback=due_at)
    parent_id = _get_confirmed_parent_id(db, student.id)
    task = Task(
        source_text=text,
        source_type=draft.get("source_type", source_type),
        subject=draft.get("title") or draft.get("subject") or parsed["subject"],
        description=draft.get("description") or parsed["description"],
        parse_confidence=float(draft.get("confidence", 0.0)),
        parse_raw_input=draft.get("raw_input", text),
        ai_suggestions_json=_ai_suggestions_payload(draft),
        due_at=due_value,
        status=TaskStatus.new,
        teacher_id=student.id,
        student_id=student.id,
        parent_id=parent_id,
    )
    db.add(task)
    db.commit()
    db.refresh(task)
    db.add(Progress(task_id=task.id, status=TaskStatus.new.value, comment="Личная задача создана учеником"))
    db.commit()
    _notify_student_new_task(student, task, draft)
    return task


def _ai_suggestions_payload(draft: dict) -> str:
    complexity = draft.get("complexity", "medium")
    estimated_time = int(draft.get("estimated_time", 25) or 25)
    points = calculate_task_points(complexity, estimated_time)
    payload = {
        "title": draft.get("title") or draft.get("subject"),
        "priority": draft.get("priority", "medium"),
        "estimated_time": estimated_time,
        "complexity": complexity,
        "difficulty_label": complexity_to_ru_label(complexity),
        "points": points,
        "tags": draft.get("tags", []) or [],
        "recommended_first_step": draft.get("recommended_first_step", ""),
        "steps": draft.get("steps", []) or [],
        "model": draft.get("model"),
    }
    return json.dumps(payload, ensure_ascii=False)


def _resolve_due_at(*, draft_due: str | None, fallback: datetime | None) -> datetime:
    if draft_due:
        try:
            return datetime.fromisoformat(draft_due)
        except ValueError:
            pass
    if fallback:
        return fallback
    return datetime.now(UTC).replace(tzinfo=None) + timedelta(days=1)


def _resolve_target_students(
    db: Session,
    teacher: User,
    assignment_mode: str,
    class_name: str,
    student_id: int | None,
) -> list[User]:
    """Только ученики из подтверждённого ростера учителя."""
    from app.services.roster import teacher_roster_students

    roster = teacher_roster_students(db, teacher.id)
    by_id = {u.id: u for u in roster}
    if assignment_mode == "class":
        cn = (class_name or "").strip()
        if not cn:
            return []
        return [u for u in roster if (u.class_name or "").strip() == cn]
    if assignment_mode == "single":
        if not student_id:
            return []
        s = by_id.get(int(student_id))
        return [s] if s else []
    return []


def _get_confirmed_parent_id(db: Session, student_id: int) -> int | None:
    link = db.scalars(
        select(StudentParentLink)
        .where(StudentParentLink.student_id == student_id, StudentParentLink.status == StudentParentLinkStatus.confirmed)
        .order_by(StudentParentLink.updated_at.desc())
    ).first()
    return link.parent_id if link else None


def _notify_student_new_task(student: User, task: Task, draft: dict) -> None:
    from app.services.ai_gateway import rule_reminder_for_notify
    from app.services.notifications import send_task_to_student
    urgency_obj = classify_urgency(task.due_at, task.status)
    reminder = rule_reminder_for_notify(
        subject=task.subject,
        urgency=urgency_obj.level,
        hours_left=urgency_obj.hours_left,
        role="student",
    )
    first_step = draft.get("recommended_first_step") or ""
    msg_tail = f"\n{reminder['message']}"
    if first_step:
        msg_tail += f"\nПервый шаг: {first_step}"
    send_task_to_student(
        student.telegram_chat_id,
        f"Новая задача: {task.subject} — {task.description}. Дедлайн: {task.due_at}{msg_tail}",
    )
