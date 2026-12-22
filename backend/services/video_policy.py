import math
import os
from collections.abc import Mapping
from dataclasses import dataclass


class VideoProcessingError(ValueError):
    pass


class VideoDecodeError(VideoProcessingError):
    pass


class VideoLimitExceededError(VideoProcessingError):
    pass


class NoFacesDetectedError(VideoProcessingError):
    pass


@dataclass(frozen=True)
class VideoProcessingLimits:
    max_duration_seconds: int = 60
    max_decoded_frames: int = 1800
    max_pixels: int = 2_073_600
    max_concurrent: int = 1

    @classmethod
    def from_environment(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> "VideoProcessingLimits":
        values = os.environ if environ is None else environ

        def positive_integer(name: str, default: int) -> int:
            raw_value = values.get(name, str(default))
            try:
                parsed_value = int(raw_value)
            except ValueError as error:
                raise ValueError(f"{name} must be a positive integer.") from error
            if parsed_value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
            return parsed_value

        return cls(
            max_duration_seconds=positive_integer(
                "DEEPFAKE_MAX_VIDEO_DURATION_SECONDS",
                60,
            ),
            max_decoded_frames=positive_integer(
                "DEEPFAKE_MAX_VIDEO_FRAMES",
                1800,
            ),
            max_pixels=positive_integer(
                "DEEPFAKE_MAX_VIDEO_PIXELS",
                2_073_600,
            ),
            max_concurrent=positive_integer(
                "DEEPFAKE_MAX_CONCURRENT_VIDEO_PROCESSING",
                1,
            ),
        )


def validate_video_dimensions(
    width: int,
    height: int,
    limits: VideoProcessingLimits,
) -> None:
    if width <= 0 or height <= 0:
        raise VideoDecodeError("The video contains a frame with invalid dimensions.")
    if width * height > limits.max_pixels:
        raise VideoLimitExceededError(
            "Video resolution exceeds the configured maximum of "
            f"{limits.max_pixels:,} pixels per frame."
        )


def validate_video_metadata(
    *,
    fps: float,
    frame_count: float,
    width: float,
    height: float,
    limits: VideoProcessingLimits,
) -> int | None:
    if not math.isfinite(fps) or fps <= 0:
        raise VideoDecodeError(
            "The video's frame rate could not be verified for duration limits."
        )

    expected_frames = None
    if math.isfinite(frame_count) and frame_count > 0:
        expected_frames = int(round(frame_count))
        if expected_frames > limits.max_decoded_frames:
            raise VideoLimitExceededError(
                "Video exceeds the configured maximum of "
                f"{limits.max_decoded_frames:,} decoded frames."
            )
        if expected_frames / fps > limits.max_duration_seconds:
            raise VideoLimitExceededError(
                "Video exceeds the configured maximum duration of "
                f"{limits.max_duration_seconds} seconds."
            )

    if (
        math.isfinite(width)
        and math.isfinite(height)
        and width > 0
        and height > 0
    ):
        validate_video_dimensions(round(width), round(height), limits)

    return expected_frames


VIDEO_PROCESSING_LIMITS = VideoProcessingLimits.from_environment()
