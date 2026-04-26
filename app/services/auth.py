import hashlib
import json
import secrets
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta
from threading import Lock

from fastapi import HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings, normalize_teacher_subject_keys
from app.models import PasswordResetToken, User, UserPreference, UserRole
from app.services.roster import alloc_unique_student_invite_code


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def verify_password(password: str, password_hash: str) -> bool:
    return hash_password(password) == password_hash


_COMMON_BAD_PASSWORDS = {
    "123456", "123456789", "12345678", "qwerty", "password", "111111",
    "12345", "123123", "000000", "iloveyou", "qwerty123", "1q2w3e4r",
    "admin", "welcome", "password1", "qwertyuiop", "qwerty1",
    "пароль", "пароль123", "qwe123",
}


def validate_password_strength(password: str) -> str | None:
    """Возвращает текст ошибки или None если пароль приемлем."""
    pw = password or ""
    if len(pw) < 8:
        return "Пароль должен быть не короче 8 символов."
    if not any(c.isalpha() for c in pw):
        return "Пароль должен содержать хотя бы одну букву."
    if not any(c.isdigit() for c in pw):
        return "Пароль должен содержать хотя бы одну цифру."
    if pw.lower() in _COMMON_BAD_PASSWORDS:
        return "Пароль слишком простой — выберите что-то уникальнее."
    return None


PASSWORD_RESET_TTL_MINUTES = 60


def _hash_reset_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_password_reset_token(db: Session, user: User) -> str:
    raw = secrets.token_urlsafe(32)
    record = PasswordResetToken(
        user_id=user.id,
        token_hash=_hash_reset_token(raw),
        expires_at=datetime.now(UTC).replace(tzinfo=None) + timedelta(minutes=PASSWORD_RESET_TTL_MINUTES),
    )
    db.add(record)
    db.commit()
    return raw


def find_valid_reset_token(db: Session, raw_token: str) -> PasswordResetToken | None:
    record = db.scalars(
        select(PasswordResetToken).where(PasswordResetToken.token_hash == _hash_reset_token(raw_token))
    ).first()
    if not record:
        return None
    if record.used_at is not None:
        return None
    if record.expires_at < datetime.now(UTC).replace(tzinfo=None):
        return None
    return record


def consume_reset_token_and_set_password(db: Session, record: PasswordResetToken, new_password: str) -> User | None:
    user = db.get(User, record.user_id)
    if not user:
        return None
    user.password_hash = hash_password(new_password)
    user.updated_at = datetime.now(UTC).replace(tzinfo=None)
    record.used_at = datetime.now(UTC).replace(tzinfo=None)
    db.commit()
    db.refresh(user)
    return user


_rate_lock = Lock()
_rate_buckets: dict[str, deque] = defaultdict(deque)


def rate_limit_check(key: str, *, max_per_minute: int = 5, max_per_hour: int = 30) -> tuple[bool, int]:
    """Возвращает (allowed, retry_after_seconds).

    Ключ — произвольная строка (например `login:ip:username`).
    """
    now = datetime.now(UTC).replace(tzinfo=None)
    minute_ago = now - timedelta(minutes=1)
    hour_ago = now - timedelta(hours=1)
    with _rate_lock:
        bucket = _rate_buckets[key]
        while bucket and bucket[0] < hour_ago:
            bucket.popleft()
        per_minute = sum(1 for t in bucket if t >= minute_ago)
        per_hour = len(bucket)
        if per_minute >= max_per_minute:
            oldest_in_minute = next((t for t in bucket if t >= minute_ago), now)
            retry = int((oldest_in_minute + timedelta(minutes=1) - now).total_seconds()) + 1
            return False, max(retry, 5)
        if per_hour >= max_per_hour:
            oldest = bucket[0] if bucket else now
            retry = int((oldest + timedelta(hours=1) - now).total_seconds()) + 1
            return False, max(retry, 60)
        bucket.append(now)
        return True, 0


def rate_limit_reset(key: str) -> None:
    with _rate_lock:
        if key in _rate_buckets:
            _rate_buckets[key].clear()


def authenticate_user(db: Session, username: str, password: str) -> User | None:
    user = db.scalars(select(User).where(User.username == username)).first()
    if not user or not user.is_active:
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user


SHORT_SESSION_HOURS = 12


def get_current_user(request: Request, db: Session) -> User:
    user_id = request.session.get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")
    remember = bool(request.session.get("remember"))
    login_at_raw = request.session.get("login_at")
    if not remember and login_at_raw:
        try:
            login_at = datetime.fromisoformat(login_at_raw)
            if datetime.now(UTC) - login_at > timedelta(hours=SHORT_SESSION_HOURS):
                request.session.clear()
                raise HTTPException(status_code=401, detail="Session expired")
        except (ValueError, TypeError):
            pass
    user = db.get(User, user_id)
    if not user or not user.is_active:
        request.session.clear()
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


def require_role(user: User, allowed_roles: list[UserRole]) -> None:
    if user.role not in allowed_roles:
        raise HTTPException(status_code=403, detail="Access denied")


def require_email_verified(user: User) -> None:
    if not settings.require_email_verification:
        return
    if not user.is_email_verified:
        raise HTTPException(status_code=403, detail="Email is not verified")


def create_user(
    db: Session,
    *,
    full_name: str,
    username: str,
    email: str,
    password: str,
    role: UserRole,
    email_verification_token: str,
    registered_child_username: str | None = None,
    teacher_subject_keys: list[str] | None = None,
) -> User:
    t_json = None
    if role == UserRole.teacher and teacher_subject_keys:
        norm = normalize_teacher_subject_keys(teacher_subject_keys)
        if norm:
            t_json = json.dumps(norm, ensure_ascii=False)
    invite_code = None
    if role == UserRole.student:
        invite_code = alloc_unique_student_invite_code(db)
    user = User(
        full_name=full_name,
        username=username,
        email=email.lower().strip(),
        password_hash=hash_password(password),
        role=role,
        registered_child_username=(registered_child_username.strip() or None)
        if registered_child_username and role == UserRole.parent
        else None,
        teacher_subjects_json=t_json,
        student_invite_code=invite_code,
        is_active=True,
        is_email_verified=False,
        email_verification_token=email_verification_token,
        created_at=datetime.now(UTC).replace(tzinfo=None),
        updated_at=datetime.now(UTC).replace(tzinfo=None),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    preference = UserPreference(user_id=user.id)
    db.add(preference)
    db.commit()
    return user


def verify_email_token(db: Session, token: str) -> User | None:
    user = db.scalars(select(User).where(User.email_verification_token == token)).first()
    if not user:
        return None
    user.is_email_verified = True
    user.email_verification_token = None
    user.updated_at = datetime.now(UTC).replace(tzinfo=None)
    db.commit()
    db.refresh(user)
    return user
