from datetime import datetime, timezone
from enum import Enum
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class DetectionType(str, Enum):
    IMAGE = "IMAGE"
    VIDEO = "VIDEO"


class PredictedClass(str, Enum):
    REAL = "REAL"
    FAKE = "FAKE"


class DetectionStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"


class DetectionHistoryCreate(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    filename: str = Field(min_length=1, max_length=255)
    detection_type: DetectionType
    predicted_class: PredictedClass | None
    prediction_score: float | None = Field(default=None, ge=0.0, le=1.0)
    model_name: str = Field(min_length=1, max_length=128)
    processing_time: float = Field(ge=0.0)
    status: DetectionStatus
    request_id: UUID | None = None

    @model_validator(mode="after")
    def validate_result_for_status(self):
        has_result = (
            self.predicted_class is not None
            and self.prediction_score is not None
        )
        if self.status is DetectionStatus.SUCCESS and not has_result:
            raise ValueError("Successful detections require a class and score.")
        if self.status is DetectionStatus.FAILED and (
            self.predicted_class is not None or self.prediction_score is not None
        ):
            raise ValueError("Failed detections cannot include a class or score.")
        return self


class DetectionHistoryRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    detection_type: DetectionType
    predicted_class: PredictedClass | None
    prediction_score: float | None
    model_name: str
    processing_time: float
    created_at: datetime
    status: DetectionStatus
    request_id: UUID | None

    @field_serializer("created_at")
    def serialize_created_at(self, value: datetime) -> datetime:
        return _as_utc(value)


class ModelMetricsCreate(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    model_name: str = Field(min_length=1, max_length=128)
    accuracy: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1_score: float = Field(ge=0.0, le=1.0)
    roc_auc: float | None = Field(default=None, ge=0.0, le=1.0)
    evaluation_date: datetime
    evaluation_source: str | None = Field(default=None, max_length=1024)

    @field_validator("evaluation_date")
    @classmethod
    def normalize_evaluation_date(cls, value: datetime) -> datetime:
        return _as_utc(value)

    @field_serializer("evaluation_date")
    def serialize_evaluation_date(self, value: datetime) -> datetime:
        return _as_utc(value)


class ModelMetricsRead(ModelMetricsCreate):
    model_config = ConfigDict(from_attributes=True)

    id: int


class ApplicationLogCreate(BaseModel):
    event_type: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=2000)


class ApplicationLogRead(ApplicationLogCreate):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime

    @field_serializer("created_at")
    def serialize_created_at(self, value: datetime) -> datetime:
        return _as_utc(value)
