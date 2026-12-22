import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.routes.auth import AuthenticatedSession, get_current_session
from backend.schemas.detection_schema import AvailableModel, MetricsResponse
from backend.services.detection_service import available_models
from database.db import get_db
from database.models import ModelMetrics


logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/metrics", response_model=MetricsResponse)
def list_metrics(
    model_name: str | None = Query(default=None, min_length=1, max_length=128),
    _auth: AuthenticatedSession = Depends(get_current_session),
    session: Session = Depends(get_db),
):
    query = select(ModelMetrics)
    count_query = select(func.count(ModelMetrics.id))
    if model_name is not None:
        query = query.where(ModelMetrics.model_name == model_name)
        count_query = count_query.where(ModelMetrics.model_name == model_name)

    try:
        records = session.scalars(
            query.order_by(
                ModelMetrics.evaluation_date.desc(),
                ModelMetrics.id.desc(),
            )
        ).all()
        total = session.scalar(count_query) or 0
    except SQLAlchemyError as error:
        logger.exception("Could not retrieve model evaluation metrics.")
        raise HTTPException(
            status_code=503,
            detail="Model metrics are temporarily unavailable.",
        ) from error

    return {"items": records, "total": total}


@router.get("/models", response_model=list[AvailableModel])
def list_models(_auth: AuthenticatedSession = Depends(get_current_session)):
    return available_models()
