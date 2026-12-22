from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Float,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class DetectionHistory(Base):
    __tablename__ = "detection_history"
    __table_args__ = (
        CheckConstraint(
            "detection_type IN ('IMAGE', 'VIDEO')",
            name="ck_detection_history_type",
        ),
        CheckConstraint(
            "predicted_class IS NULL OR predicted_class IN ('REAL', 'FAKE')",
            name="ck_detection_history_class",
        ),
        CheckConstraint(
            "prediction_score IS NULL OR "
            "(prediction_score >= 0.0 AND prediction_score <= 1.0)",
            name="ck_detection_history_score",
        ),
        CheckConstraint(
            "processing_time >= 0.0",
            name="ck_detection_history_processing_time",
        ),
        CheckConstraint(
            "status IN ('SUCCESS', 'FAILED')",
            name="ck_detection_history_status",
        ),
        CheckConstraint(
            "(status = 'SUCCESS' AND predicted_class IS NOT NULL "
            "AND prediction_score IS NOT NULL) OR "
            "(status = 'FAILED' AND predicted_class IS NULL "
            "AND prediction_score IS NULL)",
            name="ck_detection_history_status_result",
        ),
        UniqueConstraint("request_id", name="uq_detection_history_request_id"),
        Index(
            "ix_detection_history_type_class_created",
            "detection_type",
            "predicted_class",
            "created_at",
        ),
        Index("ix_detection_history_user_created", "user_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    detection_type: Mapped[str] = mapped_column(String(10), nullable=False)
    predicted_class: Mapped[str | None] = mapped_column(String(4), nullable=True)
    prediction_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    processing_time: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )
    status: Mapped[str] = mapped_column(String(10), nullable=False)
    request_id: Mapped[str | None] = mapped_column(String(36), nullable=True)


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint("email", name="uq_users_email"),
        UniqueConstraint("username", name="uq_users_username"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(254), nullable=False)
    username: Mapped[str] = mapped_column(String(32), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(
        String(32),
        default="user",
        server_default="user",
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        server_default="1",
        nullable=False,
    )


class UserSession(Base):
    __tablename__ = "user_sessions"
    __table_args__ = (
        UniqueConstraint("session_token_hash", name="uq_user_sessions_token_hash"),
        Index("ix_user_sessions_user_expiry", "user_id", "expires_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    session_token_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    revoked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )


class AuthLoginAttempt(Base):
    __tablename__ = "auth_login_attempts"
    __table_args__ = (
        Index(
            "ix_auth_login_attempts_identifier_time",
            "identifier_hash",
            "attempted_at",
        ),
        Index("ix_auth_login_attempts_ip_time", "ip_hash", "attempted_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    identifier_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    ip_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    attempted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )


class ModelMetrics(Base):
    __tablename__ = "model_metrics"
    __table_args__ = (
        CheckConstraint(
            "accuracy >= 0.0 AND accuracy <= 1.0",
            name="ck_model_metrics_accuracy",
        ),
        CheckConstraint(
            "precision >= 0.0 AND precision <= 1.0",
            name="ck_model_metrics_precision",
        ),
        CheckConstraint(
            "recall >= 0.0 AND recall <= 1.0",
            name="ck_model_metrics_recall",
        ),
        CheckConstraint(
            "f1_score >= 0.0 AND f1_score <= 1.0",
            name="ck_model_metrics_f1",
        ),
        CheckConstraint(
            "roc_auc IS NULL OR (roc_auc >= 0.0 AND roc_auc <= 1.0)",
            name="ck_model_metrics_roc_auc",
        ),
        Index(
            "ix_model_metrics_name_evaluation_date",
            "model_name",
            "evaluation_date",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    precision: Mapped[float] = mapped_column(Float, nullable=False)
    recall: Mapped[float] = mapped_column(Float, nullable=False)
    f1_score: Mapped[float] = mapped_column(Float, nullable=False)
    roc_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    evaluation_date: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    evaluation_source: Mapped[str | None] = mapped_column(
        String(1024),
        nullable=True,
    )


class ApplicationLog(Base):
    __tablename__ = "application_logs"
    __table_args__ = (
        Index("ix_application_logs_created_at", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    message: Mapped[str] = mapped_column(String(2000), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )
