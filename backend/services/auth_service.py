import hashlib
import logging
import secrets
from datetime import datetime, timedelta, timezone
from os import environ

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from database.models import AuthLoginAttempt, User, UserSession, utc_now


logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME = "deepfake_session"
SESSION_TTL_SECONDS = int(environ.get("DEEPFAKE_SESSION_TTL_SECONDS", "43200"))
LOGIN_WINDOW = timedelta(minutes=15)
MAX_IDENTIFIER_FAILURES = 5
MAX_IP_FAILURES = 30

if SESSION_TTL_SECONDS <= 0:
    raise ValueError("DEEPFAKE_SESSION_TTL_SECONDS must be a positive integer.")

PASSWORD_HASHER = PasswordHasher(
    time_cost=2,
    memory_cost=19_456,
    parallelism=1,
    hash_len=32,
    salt_len=16,
)
_DUMMY_PASSWORD_HASH = PASSWORD_HASHER.hash(secrets.token_urlsafe(32))


def hash_password(password: str) -> str:
    return PASSWORD_HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return PASSWORD_HASHER.verify(password_hash, password)
    except (InvalidHashError, VerifyMismatchError):
        return False


def dummy_password_verification(password: str) -> None:
    verify_password(password, _DUMMY_PASSWORD_HASH)


def password_hash_needs_rehash(password_hash: str) -> bool:
    return PASSWORD_HASHER.check_needs_rehash(password_hash)


def create_session_token() -> tuple[str, str]:
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
    return token, token_hash


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def session_ttl_seconds() -> int:
    return SESSION_TTL_SECONDS


def secure_cookie_enabled() -> bool:
    configured = environ.get("DEEPFAKE_AUTH_COOKIE_SECURE", "true").strip().casefold()
    if configured not in {"true", "false"}:
        raise ValueError("DEEPFAKE_AUTH_COOKIE_SECURE must be true or false.")
    return configured == "true"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def login_attempt_hashes(identifier: str, client_ip: str) -> tuple[str, str]:
    return _digest(identifier.casefold()), _digest(client_ip)


def login_is_rate_limited(
    session: Session,
    identifier_hash: str,
    ip_hash: str,
    now: datetime | None = None,
) -> bool:
    cutoff = (now or utc_now()) - LOGIN_WINDOW
    identifier_failures = session.scalar(
        select(func.count(AuthLoginAttempt.id)).where(
            AuthLoginAttempt.identifier_hash == identifier_hash,
            AuthLoginAttempt.attempted_at >= cutoff,
        )
    )
    ip_failures = session.scalar(
        select(func.count(AuthLoginAttempt.id)).where(
            AuthLoginAttempt.ip_hash == ip_hash,
            AuthLoginAttempt.attempted_at >= cutoff,
        )
    )
    return (
        (identifier_failures or 0) >= MAX_IDENTIFIER_FAILURES
        or (ip_failures or 0) >= MAX_IP_FAILURES
    )


def record_login_failure(
    session: Session,
    identifier_hash: str,
    ip_hash: str,
    now: datetime | None = None,
) -> None:
    attempted_at = now or utc_now()
    session.execute(
        delete(AuthLoginAttempt).where(
            AuthLoginAttempt.attempted_at < attempted_at - LOGIN_WINDOW
        )
    )
    session.add(
        AuthLoginAttempt(
            identifier_hash=identifier_hash,
            ip_hash=ip_hash,
            attempted_at=attempted_at,
        )
    )
    session.commit()


def clear_login_failures(session: Session, identifier_hash: str) -> None:
    session.execute(
        delete(AuthLoginAttempt).where(
            AuthLoginAttempt.identifier_hash == identifier_hash
        )
    )


def find_user_by_identifier(session: Session, identifier: str) -> User | None:
    return session.scalar(
        select(User).where(
            (User.username == identifier) | (User.email == identifier)
        )
    )


def find_session_by_token(session: Session, token: str) -> UserSession | None:
    return session.scalar(
        select(UserSession).where(
            UserSession.session_token_hash == hash_session_token(token)
        )
    )


def session_expiry(now: datetime | None = None) -> datetime:
    return (now or datetime.now(timezone.utc)) + timedelta(
        seconds=SESSION_TTL_SECONDS
    )
