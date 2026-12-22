import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.routes.auth import AuthenticatedSession, get_current_session
from backend.schemas.detection_schema import HistoryPageResponse
from database.db import get_db
from database.models import ApplicationLog, DetectionHistory
from database.schemas import (
    DetectionHistoryRead,
    DetectionStatus,
    DetectionType,
    PredictedClass,
)


logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/history", response_model=HistoryPageResponse)
def list_history(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    detection_type: DetectionType | None = None,
    predicted_class: PredictedClass | None = None,
    status: DetectionStatus | None = None,
    filename: str | None = Query(default=None, max_length=255),
    auth: AuthenticatedSession = Depends(get_current_session),
    session: Session = Depends(get_db),
):
    filters = [DetectionHistory.user_id == auth.user.id]
    if detection_type is not None:
        filters.append(DetectionHistory.detection_type == detection_type.value)
    if predicted_class is not None:
        filters.append(DetectionHistory.predicted_class == predicted_class.value)
    if status is not None:
        filters.append(DetectionHistory.status == status.value)
    if filename:
        filters.append(
            func.lower(DetectionHistory.filename).contains(
                filename.strip().lower(),
                autoescape=True,
            )
        )

    try:
        total = session.scalar(
            select(func.count(DetectionHistory.id)).where(*filters)
        )
        records = session.scalars(
            select(DetectionHistory)
            .where(*filters)
            .order_by(DetectionHistory.created_at.desc(), DetectionHistory.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        ).all()
    except SQLAlchemyError as error:
        logger.exception("Could not retrieve detection history.")
        raise HTTPException(
            status_code=503,
            detail="Detection history is temporarily unavailable.",
        ) from error

    return {
        "items": records,
        "page": page,
        "page_size": page_size,
        "total": total or 0,
    }


@router.get("/history/{history_id}", response_model=DetectionHistoryRead)
def get_history_record(
    history_id: int,
    auth: AuthenticatedSession = Depends(get_current_session),
    session: Session = Depends(get_db),
):
    record = session.scalar(
        select(DetectionHistory).where(
            DetectionHistory.id == history_id,
            DetectionHistory.user_id == auth.user.id,
        )
    )
    if record is None:
        raise HTTPException(status_code=404, detail="Detection record not found.")
    return record


@router.delete("/history/{history_id}", status_code=204)
def delete_history_record(
    history_id: int,
    auth: AuthenticatedSession = Depends(get_current_session),
    session: Session = Depends(get_db),
):
    record = session.scalar(
        select(DetectionHistory).where(
            DetectionHistory.id == history_id,
            DetectionHistory.user_id == auth.user.id,
        )
    )
    if record is None:
        raise HTTPException(status_code=404, detail="Detection record not found.")

    session.delete(record)
    session.add(
        ApplicationLog(
            event_type="HISTORY_DELETED",
            message=f"Detection history record {history_id} was deleted.",
        )
    )
    try:
        session.commit()
    except SQLAlchemyError as error:
        session.rollback()
        logger.exception("Could not delete detection history record.")
        raise HTTPException(
            status_code=503,
            detail="The history record could not be deleted.",
        ) from error
