from pydantic import BaseModel, ConfigDict, Field

from database.schemas import DetectionHistoryRead, ModelMetricsRead


class GradCAMResponse(BaseModel):
    heatmap_png_base64: str
    overlay_png_base64: str
    layer: str


class DetectionResponse(DetectionHistoryRead):
    raw_sigmoid_output: float | None = None
    face_detections: int | None = None
    score_variation: float | None = None
    average_change: float | None = None
    explanation: GradCAMResponse | None = None
    explanation_error: str | None = None


class HistoryPageResponse(BaseModel):
    items: list[DetectionHistoryRead]
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)
    total: int = Field(ge=0)


class MetricsResponse(BaseModel):
    items: list[ModelMetricsRead]
    total: int = Field(ge=0)


class AvailableModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    task: str
    architecture: str
    available: bool
