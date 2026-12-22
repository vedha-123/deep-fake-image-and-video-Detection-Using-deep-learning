import logging
import tempfile
import time
from threading import BoundedSemaphore
from io import BytesIO
from pathlib import Path
from uuid import UUID

import cv2
from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from backend.routes.auth import AuthenticatedSession, get_current_session
from backend.schemas.detection_schema import DetectionResponse
from backend.services import detection_service
from backend.services.video_policy import (
    NoFacesDetectedError,
    VideoDecodeError,
    VideoLimitExceededError,
    VIDEO_PROCESSING_LIMITS,
    validate_video_dimensions,
    validate_video_metadata,
)
from database.db import get_db
from database.models import ApplicationLog, DetectionHistory


logger = logging.getLogger(__name__)
router = APIRouter()

MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024
VIDEO_PROCESSING_SEMAPHORE = BoundedSemaphore(
    VIDEO_PROCESSING_LIMITS.max_concurrent
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
IMAGE_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
}


def _safe_filename(upload: UploadFile, allowed_extensions: set[str]) -> tuple[str, str]:
    original_name = (upload.filename or "").replace("\\", "/")
    filename = original_name.rsplit("/", maxsplit=1)[-1].strip()
    extension = Path(filename).suffix.lower()
    if not filename or extension not in allowed_extensions:
        raise HTTPException(
            status_code=415,
            detail="The uploaded file type is not supported.",
        )
    if len(filename) > 255:
        raise HTTPException(
            status_code=422,
            detail="The uploaded filename is too long.",
        )
    return filename, extension


def _read_image_upload(upload: UploadFile, extension: str) -> Image.Image:
    payload = upload.file.read(MAX_IMAGE_BYTES + 1)
    if len(payload) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image files must be 25 MB or smaller.",
        )
    if not payload:
        raise HTTPException(status_code=422, detail="The uploaded image is empty.")

    try:
        with Image.open(BytesIO(payload)) as image:
            actual_format = image.format
            image.verify()
        with Image.open(BytesIO(payload)) as image:
            rgb_image = image.convert("RGB")
    except (
        Image.DecompressionBombError,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ) as error:
        raise HTTPException(
            status_code=422,
            detail="The upload is not a valid, decodable image.",
        ) from error

    if actual_format != IMAGE_FORMATS[extension]:
        raise HTTPException(
            status_code=422,
            detail="The image content does not match its filename extension.",
        )
    return rgb_image


def _validate_video_file(video_path: Path) -> None:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise HTTPException(
                status_code=422,
                detail="The uploaded video could not be opened for decoding.",
            )
        try:
            validate_video_metadata(
                fps=float(capture.get(cv2.CAP_PROP_FPS)),
                frame_count=float(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                width=float(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                limits=VIDEO_PROCESSING_LIMITS,
            )
        except VideoLimitExceededError as error:
            raise HTTPException(status_code=413, detail=str(error)) from error
        except VideoDecodeError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        has_frame, frame = capture.read()
        if not has_frame:
            raise HTTPException(
                status_code=422,
                detail="The uploaded video contains no readable frames.",
            )
        if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
            raise HTTPException(
                status_code=422,
                detail="The video decoder returned an invalid first frame.",
            )
        frame_height, frame_width = frame.shape[:2]
        try:
            validate_video_dimensions(
                frame_width,
                frame_height,
                VIDEO_PROCESSING_LIMITS,
            )
        except VideoLimitExceededError as error:
            raise HTTPException(status_code=413, detail=str(error)) from error
        except VideoDecodeError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
    except cv2.error as error:
        raise HTTPException(
            status_code=422,
            detail="The uploaded video could not be decoded.",
        ) from error
    finally:
        capture.release()


def _existing_request(
    session: Session,
    request_id: UUID | None,
    user_id: int,
) -> DetectionResponse | None:
    if request_id is None:
        return None
    try:
        existing = session.scalar(
            select(DetectionHistory).where(
                DetectionHistory.request_id == str(request_id),
                DetectionHistory.user_id == user_id,
            )
        )
    except SQLAlchemyError as error:
        logger.exception("Could not check detection idempotency.")
        raise HTTPException(
            status_code=503,
            detail="The database is temporarily unavailable.",
        ) from error
    if existing is None:
        return None
    return DetectionResponse.model_validate(existing)


def _persist_detection(
    session: Session,
    filename: str,
    outcome: dict,
    request_id: UUID | None,
    user_id: int,
) -> DetectionResponse:
    record = DetectionHistory(
        user_id=user_id,
        filename=filename,
        detection_type=outcome["detection_type"],
        predicted_class=outcome["predicted_class"],
        prediction_score=outcome["prediction_score"],
        model_name=outcome["model_name"],
        processing_time=outcome["processing_time"],
        status="SUCCESS",
        request_id=str(request_id) if request_id else None,
    )
    session.add(record)
    session.add(
        ApplicationLog(
            event_type="DETECTION_COMPLETED",
            message=(
                f"{outcome['detection_type']} detection completed "
                f"with {outcome['model_name']}."
            ),
        )
    )
    try:
        session.commit()
        session.refresh(record)
    except IntegrityError as error:
        session.rollback()
        existing = _existing_request(session, request_id, user_id)
        if existing is not None:
            return existing
        logger.warning("Detection request conflicted with an existing idempotency key.")
        raise HTTPException(
            status_code=409,
            detail="The detection result could not be saved due to a conflict.",
        ) from error
    except SQLAlchemyError as error:
        session.rollback()
        logger.exception("Could not save detection history.")
        raise HTTPException(
            status_code=503,
            detail="The database could not save the detection result.",
        ) from error

    response_data = DetectionResponse.model_validate(record).model_dump()
    for key in ("explanation", "explanation_error"):
        response_data.pop(key, None)
    response_data.update(
        raw_sigmoid_output=outcome.get("raw_sigmoid_output"),
        face_detections=outcome.get("face_detections"),
        score_variation=outcome.get("score_variation"),
        average_change=outcome.get("average_change"),
        explanation=outcome.get("explanation"),
        explanation_error=outcome.get("explanation_error"),
    )
    return DetectionResponse.model_validate(response_data)


def _persist_failure(
    session: Session,
    filename: str,
    detection_type: str,
    model_name: str,
    started_at: float,
    request_id: UUID | None,
    user_id: int,
) -> None:
    if _existing_request(session, request_id, user_id) is not None:
        return
    session.add(
        DetectionHistory(
            user_id=user_id,
            filename=filename,
            detection_type=detection_type,
            predicted_class=None,
            prediction_score=None,
            model_name=model_name,
            processing_time=max(0.0, time.perf_counter() - started_at),
            status="FAILED",
            request_id=str(request_id) if request_id else None,
        )
    )
    session.add(
        ApplicationLog(
            event_type="DETECTION_FAILED",
            message=f"{detection_type} detection failed during model analysis.",
        )
    )
    try:
        session.commit()
    except IntegrityError as error:
        session.rollback()
        if _existing_request(session, request_id, user_id) is not None:
            return
        raise HTTPException(
            status_code=409,
            detail="The failed detection could not be recorded due to a conflict.",
        ) from error
    except SQLAlchemyError as error:
        session.rollback()
        logger.exception("Could not save failed detection history.")
        raise HTTPException(
            status_code=503,
            detail="The failed detection could not be recorded.",
        ) from error


@router.post("/detect/image", response_model=DetectionResponse)
def detect_image(
    file: UploadFile = File(...),
    idempotency_key: UUID | None = Header(default=None, alias="Idempotency-Key"),
    auth: AuthenticatedSession = Depends(get_current_session),
    session: Session = Depends(get_db),
):
    filename, extension = _safe_filename(file, IMAGE_EXTENSIONS)
    image = _read_image_upload(file, extension)
    user_id = auth.user.id
    existing = _existing_request(session, idempotency_key, user_id)
    if existing is not None:
        return existing

    started_at = time.perf_counter()
    try:
        outcome = detection_service.detect_image(image)
    except FileNotFoundError as error:
        _persist_failure(
            session,
            filename,
            "IMAGE",
            detection_service.IMAGE_MODEL_NAME,
            started_at,
            idempotency_key,
            user_id,
        )
        raise HTTPException(
            status_code=503,
            detail="The configured image model is unavailable.",
        ) from error
    except (OSError, RuntimeError, ValueError) as error:
        logger.exception("Image model analysis failed.")
        _persist_failure(
            session,
            filename,
            "IMAGE",
            detection_service.IMAGE_MODEL_NAME,
            started_at,
            idempotency_key,
            user_id,
        )
        raise HTTPException(
            status_code=500,
            detail="Image analysis failed while running the configured model.",
        ) from error
    return _persist_detection(
        session,
        filename,
        outcome,
        idempotency_key,
        user_id,
    )


@router.post("/detect/video", response_model=DetectionResponse)
def detect_video(
    file: UploadFile = File(...),
    idempotency_key: UUID | None = Header(default=None, alias="Idempotency-Key"),
    auth: AuthenticatedSession = Depends(get_current_session),
    session: Session = Depends(get_db),
):
    filename, extension = _safe_filename(file, VIDEO_EXTENSIONS)
    user_id = auth.user.id
    started_at = time.perf_counter()
    if not VIDEO_PROCESSING_SEMAPHORE.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="Video processing is at capacity. Retry shortly.",
            headers={"Retry-After": "1"},
        )

    try:
        with tempfile.TemporaryDirectory(prefix="deepfake-upload-") as temp_dir:
            video_path = Path(temp_dir) / f"upload{extension}"
            total_bytes = 0
            with video_path.open("wb") as target:
                while True:
                    chunk = file.file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_VIDEO_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="Video files must be 200 MB or smaller.",
                        )
                    target.write(chunk)

            if total_bytes == 0:
                raise HTTPException(
                    status_code=422,
                    detail="The uploaded video is empty.",
                )
            _validate_video_file(video_path)
            existing = _existing_request(session, idempotency_key, user_id)
            if existing is not None:
                return existing

            try:
                outcome = detection_service.detect_video(video_path)
            except FileNotFoundError as error:
                _persist_failure(
                    session,
                    filename,
                    "VIDEO",
                    detection_service.VIDEO_MODEL_NAME,
                    started_at,
                    idempotency_key,
                    user_id,
                )
                raise HTTPException(
                    status_code=503,
                    detail="The configured video model is unavailable.",
                ) from error
            except NoFacesDetectedError as error:
                _persist_failure(
                    session,
                    filename,
                    "VIDEO",
                    detection_service.VIDEO_MODEL_NAME,
                    started_at,
                    idempotency_key,
                    user_id,
                )
                raise HTTPException(status_code=422, detail=str(error)) from error
            except VideoLimitExceededError as error:
                _persist_failure(
                    session,
                    filename,
                    "VIDEO",
                    detection_service.VIDEO_MODEL_NAME,
                    started_at,
                    idempotency_key,
                    user_id,
                )
                raise HTTPException(status_code=413, detail=str(error)) from error
            except VideoDecodeError as error:
                _persist_failure(
                    session,
                    filename,
                    "VIDEO",
                    detection_service.VIDEO_MODEL_NAME,
                    started_at,
                    idempotency_key,
                    user_id,
                )
                raise HTTPException(status_code=422, detail=str(error)) from error
            except (cv2.error, OSError, RuntimeError, ValueError) as error:
                logger.exception("Video model analysis failed.")
                _persist_failure(
                    session,
                    filename,
                    "VIDEO",
                    detection_service.VIDEO_MODEL_NAME,
                    started_at,
                    idempotency_key,
                    user_id,
                )
                raise HTTPException(
                    status_code=422,
                    detail="Video analysis could not complete using the configured model.",
                ) from error

        return _persist_detection(
            session,
            filename,
            outcome,
            idempotency_key,
            user_id,
        )
    finally:
        VIDEO_PROCESSING_SEMAPHORE.release()
