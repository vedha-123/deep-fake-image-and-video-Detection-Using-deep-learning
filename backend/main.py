import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.routes.auth import router as auth_router
from backend.routes.detection import router as detection_router
from backend.routes.history import router as history_router
from backend.routes.metrics import router as metrics_router
from database.db import get_db, initialize_database


logger = logging.getLogger(__name__)


def _configured_cors_origins() -> list[str]:
    configured = os.environ.get(
        "DEEPFAKE_CORS_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501",
    )
    return [origin.strip() for origin in configured.split(",") if origin.strip()]


def create_app(
    database_initializer: Callable[[], None] = initialize_database,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        database_initializer()
        yield

    application = FastAPI(
        title="Deepfake Detection API",
        description="Local API for actual model inference and persisted results.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=_configured_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "Idempotency-Key"],
    )
    application.include_router(detection_router, prefix="/api")
    application.include_router(auth_router, prefix="/api")
    application.include_router(history_router, prefix="/api")
    application.include_router(metrics_router, prefix="/api")

    @application.get("/api/health")
    def health_check(session: Session = Depends(get_db)):
        try:
            session.execute(text("SELECT 1"))
        except SQLAlchemyError as error:
            logger.exception("Database health check failed.")
            raise HTTPException(
                status_code=503,
                detail="The database is unavailable.",
            ) from error
        return {"status": "ok", "database": "ok"}

    return application


app = create_app()
