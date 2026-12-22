import logging
from dataclasses import dataclass

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from backend.schemas.auth_schema import LoginRequest, RegisterRequest, UserRead
from backend.services import auth_service
from database.db import get_db
from database.models import User, UserSession, utc_now


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["authentication"])

LOGIN_RATE_LIMIT_MESSAGE = "Too many sign-in attempts. Try again in 15 minutes."


@dataclass(frozen=True)
class AuthenticatedSession:
    user: User
    session: UserSession


def _client_ip(request: Request) -> str:
    if request.client is None or not request.client.host:
        return "unknown"
    return request.client.host


def get_current_session(
    request: Request,
    session: Session = Depends(get_db),
) -> AuthenticatedSession:
    token = request.cookies.get(auth_service.SESSION_COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="Authentication is required.")

    token_hash = auth_service.hash_session_token(token)
    try:
        result = session.execute(
            select(UserSession, User)
            .join(User, User.id == UserSession.user_id)
            .where(
                UserSession.session_token_hash == token_hash,
                UserSession.revoked_at.is_(None),
                UserSession.expires_at > utc_now(),
                User.is_active.is_(True),
            )
        ).first()
    except SQLAlchemyError as error:
        logger.exception("Could not validate an authenticated session.")
        raise HTTPException(
            status_code=503,
            detail="Authentication is temporarily unavailable.",
        ) from error
    if result is None:
        raise HTTPException(status_code=401, detail="Authentication is required.")
    user_session, user = result
    return AuthenticatedSession(user=user, session=user_session)


@router.post("/register", response_model=UserRead, status_code=201)
def register(
    request: RegisterRequest,
    session: Session = Depends(get_db),
):
    try:
        existing_user = session.scalar(
            select(User.id).where(
                or_(
                    User.email == str(request.email),
                    User.username == request.username,
                )
            )
        )
    except SQLAlchemyError as error:
        logger.exception("Could not check for duplicate account details.")
        raise HTTPException(
            status_code=503,
            detail="Registration is temporarily unavailable.",
        ) from error
    if existing_user is not None:
        raise HTTPException(
            status_code=409,
            detail="An account with that email or username already exists.",
        )

    user = User(
        full_name=request.full_name,
        email=str(request.email),
        username=request.username,
        password_hash=auth_service.hash_password(request.password),
        role="user",
        is_active=True,
    )
    session.add(user)
    try:
        session.commit()
        session.refresh(user)
    except IntegrityError as error:
        session.rollback()
        raise HTTPException(
            status_code=409,
            detail="An account with that email or username already exists.",
        ) from error
    except SQLAlchemyError as error:
        session.rollback()
        logger.exception("Could not register a user.")
        raise HTTPException(
            status_code=503,
            detail="Registration is temporarily unavailable.",
        ) from error
    return user


@router.post("/login", response_model=UserRead)
def login(
    request: LoginRequest,
    http_request: Request,
    response: Response,
    session: Session = Depends(get_db),
):
    ip_hashes = auth_service.login_attempt_hashes(
        request.identifier,
        _client_ip(http_request),
    )
    identifier_hash, ip_hash = ip_hashes
    try:
        rate_limited = auth_service.login_is_rate_limited(
            session,
            identifier_hash,
            ip_hash,
        )
    except SQLAlchemyError as error:
        logger.exception("Could not check sign-in rate limits.")
        raise HTTPException(
            status_code=503,
            detail="Sign-in is temporarily unavailable.",
        ) from error
    if rate_limited:
        raise HTTPException(
            status_code=429,
            detail=LOGIN_RATE_LIMIT_MESSAGE,
            headers={"Retry-After": "900"},
        )

    try:
        user = auth_service.find_user_by_identifier(session, request.identifier)
    except SQLAlchemyError as error:
        logger.exception("Could not look up a sign-in account.")
        raise HTTPException(
            status_code=503,
            detail="Sign-in is temporarily unavailable.",
        ) from error
    password_matches = (
        auth_service.verify_password(request.password, user.password_hash)
        if user is not None
        else False
    )
    if user is None:
        auth_service.dummy_password_verification(request.password)

    if not password_matches or user is None or not user.is_active:
        try:
            auth_service.record_login_failure(
                session,
                identifier_hash,
                ip_hash,
            )
        except SQLAlchemyError as error:
            session.rollback()
            logger.exception("Could not record a failed sign-in attempt.")
            raise HTTPException(
                status_code=503,
                detail="Sign-in is temporarily unavailable.",
            ) from error
        raise HTTPException(status_code=401, detail="Invalid username/email or password.")

    if auth_service.password_hash_needs_rehash(user.password_hash):
        user.password_hash = auth_service.hash_password(request.password)

    secure_cookie = auth_service.secure_cookie_enabled()
    token, token_hash = auth_service.create_session_token()
    now = utc_now()
    session.add(
        UserSession(
            user_id=user.id,
            session_token_hash=token_hash,
            created_at=now,
            expires_at=auth_service.session_expiry(now),
        )
    )
    auth_service.clear_login_failures(session, identifier_hash)
    try:
        session.commit()
        session.refresh(user)
    except SQLAlchemyError as error:
        session.rollback()
        logger.exception("Could not create an authenticated session.")
        raise HTTPException(
            status_code=503,
            detail="Sign-in is temporarily unavailable.",
        ) from error

    response.set_cookie(
        key=auth_service.SESSION_COOKIE_NAME,
        value=token,
        max_age=auth_service.session_ttl_seconds(),
        httponly=True,
        secure=secure_cookie,
        samesite="strict",
        path="/api",
    )
    return user


@router.get("/me", response_model=UserRead)
def get_me(
    auth: AuthenticatedSession = Depends(get_current_session),
):
    return auth.user


@router.post("/logout", status_code=204)
def logout(
    response: Response,
    auth: AuthenticatedSession = Depends(get_current_session),
    session: Session = Depends(get_db),
):
    secure_cookie = auth_service.secure_cookie_enabled()
    auth.session.revoked_at = utc_now()
    try:
        session.commit()
    except SQLAlchemyError as error:
        session.rollback()
        logger.exception("Could not revoke the current session.")
        raise HTTPException(
            status_code=503,
            detail="Sign-out is temporarily unavailable.",
        ) from error

    response.delete_cookie(
        key=auth_service.SESSION_COOKIE_NAME,
        path="/api",
        httponly=True,
        secure=secure_cookie,
        samesite="strict",
    )
    response.status_code = 204
    return response
