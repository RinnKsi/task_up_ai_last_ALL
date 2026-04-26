from datetime import datetime
from enum import Enum

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum as SqlEnum,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


class UserRole(str, Enum):
    teacher = "teacher"
    student = "student"
    parent = "parent"


class TaskStatus(str, Enum):
    new = "new"
    in_progress = "in_progress"
    done = "done"
    overdue = "overdue"


class StudentParentLinkStatus(str, Enum):
    pending = "pending"
    confirmed = "confirmed"
    rejected = "rejected"


class TeacherStudentRosterStatus(str, Enum):
    pending = "pending"
    confirmed = "confirmed"
    rejected = "rejected"


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    class_name: Mapped[str | None] = mapped_column(String(32), nullable=True)
    username: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    registered_child_username: Mapped[str | None] = mapped_column(String(64), nullable=True)
    teacher_subjects_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    student_invite_code: Mapped[str | None] = mapped_column(String(16), nullable=True, unique=True, index=True)
    email: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    is_email_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    email_verification_token: Mapped[str | None] = mapped_column(String(128), nullable=True, unique=True)
    role: Mapped[UserRole] = mapped_column(SqlEnum(UserRole), nullable=False, index=True)
    telegram_chat_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    telegram_link_code: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    telegram_link_expires_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    created_tasks = relationship("Task", back_populates="teacher", foreign_keys="Task.teacher_id")
    assigned_tasks = relationship("Task", back_populates="student", foreign_keys="Task.student_id")
    preferences = relationship("UserPreference", back_populates="user", uselist=False, cascade="all, delete-orphan")
    student_links = relationship("StudentParentLink", foreign_keys="StudentParentLink.student_id", back_populates="student")
    parent_links = relationship("StudentParentLink", foreign_keys="StudentParentLink.parent_id", back_populates="parent")
    teacher_roster_entries = relationship(
        "TeacherStudentRoster", foreign_keys="TeacherStudentRoster.teacher_id", back_populates="teacher"
    )
    student_roster_entries = relationship(
        "TeacherStudentRoster", foreign_keys="TeacherStudentRoster.student_id", back_populates="student"
    )


class Task(Base):
    __tablename__ = "tasks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    source_text: Mapped[str] = mapped_column(Text, nullable=False)
    source_type: Mapped[str] = mapped_column(String(16), default="text", nullable=False, index=True)
    subject: Mapped[str] = mapped_column(String(64), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    parse_confidence: Mapped[float | None] = mapped_column(nullable=True)
    parse_raw_input: Mapped[str | None] = mapped_column(Text, nullable=True)
    ai_suggestions_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    due_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    status: Mapped[TaskStatus] = mapped_column(SqlEnum(TaskStatus), default=TaskStatus.new, nullable=False)
    teacher_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    student_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    teacher = relationship("User", foreign_keys=[teacher_id], back_populates="created_tasks")
    student = relationship("User", foreign_keys=[student_id], back_populates="assigned_tasks")
    progresses = relationship("Progress", back_populates="task", cascade="all, delete-orphan")
    reminders = relationship("Reminder", back_populates="task", cascade="all, delete-orphan")


class Progress(Base):
    __tablename__ = "progress"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("tasks.id"), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_by_user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    task = relationship("Task", back_populates="progresses")


class Reminder(Base):
    __tablename__ = "reminders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("tasks.id"), nullable=False, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    channel: Mapped[str] = mapped_column(String(32), default="telegram", nullable=False)
    message: Mapped[str] = mapped_column(String(500), nullable=False)
    scheduled_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    sent: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    sent_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    task = relationship("Task", back_populates="reminders")


class StudentParentLink(Base):
    __tablename__ = "student_parent_links"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    parent_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    requested_by_user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    status: Mapped[StudentParentLinkStatus] = mapped_column(
        SqlEnum(StudentParentLinkStatus), nullable=False, default=StudentParentLinkStatus.pending, index=True
    )
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    student = relationship("User", foreign_keys=[student_id], back_populates="student_links")
    parent = relationship("User", foreign_keys=[parent_id], back_populates="parent_links")


class TeacherStudentRoster(Base):
    __tablename__ = "teacher_student_roster"
    __table_args__ = (UniqueConstraint("teacher_id", "student_id", name="uq_teacher_student_roster_pair"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    teacher_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    status: Mapped[TeacherStudentRosterStatus] = mapped_column(
        SqlEnum(TeacherStudentRosterStatus, native_enum=False, values_callable=lambda x: [e.value for e in x]),
        default=TeacherStudentRosterStatus.confirmed,
        nullable=False,
    )
    requested_by_user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    teacher = relationship("User", foreign_keys=[teacher_id], back_populates="teacher_roster_entries")
    student = relationship("User", foreign_keys=[student_id], back_populates="student_roster_entries")


class UserPreference(Base):
    __tablename__ = "user_preferences"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, unique=True, index=True)
    theme: Mapped[str] = mapped_column(String(16), nullable=False, default="light")
    accessibility_mode: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    anti_procrastination_mode: Mapped[str] = mapped_column(String(16), nullable=False, default="balanced")
    quiet_hours_start: Mapped[str] = mapped_column(String(5), nullable=False, default="22:00")
    quiet_hours_end: Mapped[str] = mapped_column(String(5), nullable=False, default="07:00")
    free_time_start: Mapped[str] = mapped_column(String(5), nullable=False, default="16:00")
    free_time_end: Mapped[str] = mapped_column(String(5), nullable=False, default="20:00")
    pomodoro_focus_minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=25)
    pomodoro_break_minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    ai_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    reminder_tone: Mapped[str] = mapped_column(String(24), nullable=False, default="medium")
    ai_verbosity: Mapped[str] = mapped_column(String(12), nullable=False, default="short")
    planning_mode: Mapped[str] = mapped_column(String(12), nullable=False, default="light")
    ai_language: Mapped[str] = mapped_column(String(8), nullable=False, default="ru")
    notify_telegram: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    notify_email: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    notify_web: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    notify_frequency: Mapped[str] = mapped_column(String(12), nullable=False, default="normal")
    urgent_override_quiet: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    school_time_start: Mapped[str] = mapped_column(String(5), nullable=False, default="08:00")
    school_time_end: Mapped[str] = mapped_column(String(5), nullable=False, default="14:30")
    tutor_time_start: Mapped[str] = mapped_column(String(5), nullable=False, default="")
    tutor_time_end: Mapped[str] = mapped_column(String(5), nullable=False, default="")
    sleep_time_start: Mapped[str] = mapped_column(String(5), nullable=False, default="22:30")
    sleep_time_end: Mapped[str] = mapped_column(String(5), nullable=False, default="07:00")
    best_focus_time: Mapped[str] = mapped_column(String(12), nullable=False, default="evening")
    pomodoro_auto_repeat: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ui_large_buttons: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ui_simplified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ui_high_contrast: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    user = relationship("User", back_populates="preferences")


class PasswordResetToken(Base):
    __tablename__ = "password_reset_tokens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    token_hash: Mapped[str] = mapped_column(String(128), nullable=False, unique=True, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    user = relationship("User")
