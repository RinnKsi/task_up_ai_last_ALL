import json
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_ROOT: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = APP_ROOT.parent
STATIC_ROOT: Path = APP_ROOT / "static"
TEMPLATES_ROOT: Path = APP_ROOT / "templates"


def _env_file_candidates() -> tuple[str, ...]:
    files: list[str] = []
    prj = PROJECT_ROOT / ".env"
    if prj.is_file():
        files.append(str(prj))
    files.append(".env")
    return tuple(files)


class Settings(BaseSettings):
    app_name: str = "TaskUP AI"
    database_url: str = "sqlite:///./smart_tracker.db"
    telegram_bot_token: str = ""
    telegram_bot_username: str = ""
    # Прокси для Bot API (aiogram + отправка с сайта). Примеры: http://127.0.0.1:7890, socks5://127.0.0.1:1080
    telegram_proxy_url: str = ""
    # Необязательно: другой хост вместо https://api.telegram.org (зеркало / локальный Bot API server)
    telegram_api_base: str = ""
    # False — никаких HTTP к api.telegram.org (сайт и задачи не «висят» на недоступном API)
    telegram_enabled: bool = True
    # True — не слать в Telegram, только print в лог (тест без сети / без VPN)
    telegram_log_only: bool = False
    email_verification_mode: str = "smtp"
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from_email: str = ""
    smtp_use_tls: bool = True
    require_email_verification: bool = False
    parent_notifications_enabled: bool = True
    scheduler_interval_seconds: int = 60
    ai_provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "gemma3:4b"
    ollama_timeout: int = 40
    ollama_num_predict: int = 384
    ollama_ingest_timeout_sec: int = 3
    stt_provider: str = "local_whisper"
    stt_max_seconds: int = 3
    stt_polish_enabled: bool = False
    local_whisper_model: str = "medium"
    local_whisper_device: str = "cpu"
    local_whisper_compute_type: str = "int8"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_transcribe_model: str = "whisper-1"
    openai_timeout: int = 12
    parse_max_seconds: int = 3
    openai_temperature: float = 0.2
    openai_max_output_tokens: int = 500
    openai_retry_count: int = 2
    openai_proxy_url: str = ""
    imageai_model_path: str = ""
    yandex_vision_api_key: str = ""
    yandex_vision_iam_token: str = ""
    yandex_cloud_folder_id: str = ""
    yandex_vision_timeout: int = 22
    yandex_vision_language_codes: str = "ru,en"
    yandex_vision_text_model: str = "page"
    yandex_vision_max_image_bytes: int = 3_500_000
    ocr_photo_fast: bool = True
    ocr_target_seconds: int = 5
    ocr_openai_fast_fallback: bool = True

    model_config = SettingsConfigDict(
        env_file=_env_file_candidates(),
        env_file_encoding="utf-8",
    )

    @model_validator(mode="after")
    def _resolve_sqlite_relative_path(self) -> "Settings":
        u = self.database_url
        if isinstance(u, str) and u.startswith("sqlite:///./"):
            name = u.removeprefix("sqlite:///./")
            abs_path = (APP_ROOT.parent / name).resolve()
            object.__setattr__(self, "database_url", f"sqlite:///{abs_path.as_posix()}")
        return self


settings = Settings()


def telegram_bot_chat_url() -> str | None:
    u = (settings.telegram_bot_username or "").strip().lstrip("@")
    return f"https://t.me/{u}" if u else None


def telegram_bot_api_base_url() -> str:
    """Корневой URL Bot API (по умолчанию https://api.telegram.org)."""
    return (settings.telegram_api_base or "https://api.telegram.org").rstrip("/")


SUBJECT_CHOICES: tuple[tuple[str, str], ...] = (
    ("math", "Математика / алгебра"),
    ("geometry", "Геометрия"),
    ("russian", "Русский язык"),
    ("literature", "Литература"),
    ("physics", "Физика"),
    ("chemistry", "Химия"),
    ("biology", "Биология"),
    ("history", "История"),
    ("social", "Обществознание"),
    ("english", "Иностранный язык"),
    ("informatics", "Информатика"),
    ("geography", "География"),
    ("art", "ИЗО / МХК"),
    ("pe", "Физкультура"),
    ("other", "Другое"),
)

SUBJECT_LABEL_BY_KEY: dict[str, str] = dict(SUBJECT_CHOICES)
ALLOWED_SUBJECT_KEYS = frozenset(SUBJECT_LABEL_BY_KEY.keys())


def normalize_teacher_subject_keys(keys: list[str] | None) -> list[str]:
    if not keys:
        return []
    out: list[str] = []
    for k in keys:
        key = (k or "").strip().lower()
        if key in ALLOWED_SUBJECT_KEYS and key not in out:
            out.append(key)
    return out


def teacher_subject_keys_from_json(json_str: str | None) -> list[str]:
    if not json_str:
        return []
    try:
        data = json.loads(json_str)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, str) and item in ALLOWED_SUBJECT_KEYS]


def subjects_labels_json_list(json_str: str | None) -> list[str]:
    if not json_str:
        return []
    try:
        data = json.loads(json_str)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    return [SUBJECT_LABEL_BY_KEY[item] for item in data if isinstance(item, str) and item in SUBJECT_LABEL_BY_KEY]
