import unittest
from unittest.mock import patch

import numpy as np

from backend.services.video_policy import (
    NoFacesDetectedError,
    VideoDecodeError,
    VideoLimitExceededError,
    VideoProcessingLimits,
    validate_video_dimensions,
    validate_video_metadata,
)
from src import video_detection


class _FakeCapture:
    def __init__(self, frame_count=1, frames=(), opened=True):
        self.expected_frames = frame_count
        self.frames = list(frames)
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, property_id):
        values = {
            video_detection.cv2.CAP_PROP_FPS: 30.0,
            video_detection.cv2.CAP_PROP_FRAME_COUNT: float(self.expected_frames),
            video_detection.cv2.CAP_PROP_FRAME_WIDTH: 8.0,
            video_detection.cv2.CAP_PROP_FRAME_HEIGHT: 8.0,
            video_detection.cv2.CAP_PROP_POS_MSEC: 0.0,
        }
        return values.get(property_id, 0.0)

    def read(self):
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def release(self):
        self.released = True


class VideoPolicyTests(unittest.TestCase):
    def test_limits_have_project_safe_defaults_and_allow_positive_overrides(self):
        defaults = VideoProcessingLimits.from_environment({})
        self.assertEqual(defaults.max_duration_seconds, 60)
        self.assertEqual(defaults.max_decoded_frames, 1800)
        self.assertEqual(defaults.max_pixels, 2_073_600)
        self.assertEqual(defaults.max_concurrent, 1)

        configured = VideoProcessingLimits.from_environment(
            {
                "DEEPFAKE_MAX_VIDEO_DURATION_SECONDS": "45",
                "DEEPFAKE_MAX_VIDEO_FRAMES": "1200",
                "DEEPFAKE_MAX_VIDEO_PIXELS": "1000000",
                "DEEPFAKE_MAX_CONCURRENT_VIDEO_PROCESSING": "2",
            }
        )
        self.assertEqual(configured.max_duration_seconds, 45)
        self.assertEqual(configured.max_decoded_frames, 1200)
        self.assertEqual(configured.max_pixels, 1_000_000)
        self.assertEqual(configured.max_concurrent, 2)

    def test_invalid_limit_configuration_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "DEEPFAKE_MAX_VIDEO_FRAMES"):
            VideoProcessingLimits.from_environment(
                {"DEEPFAKE_MAX_VIDEO_FRAMES": "0"}
            )

    def test_video_metadata_enforces_duration_frame_and_pixel_caps(self):
        limits = VideoProcessingLimits(
            max_duration_seconds=10,
            max_decoded_frames=300,
            max_pixels=100_000,
            max_concurrent=1,
        )
        with self.assertRaises(VideoLimitExceededError):
            validate_video_metadata(
                fps=10,
                frame_count=101,
                width=100,
                height=100,
                limits=limits,
            )
        with self.assertRaises(VideoLimitExceededError):
            validate_video_metadata(
                fps=30,
                frame_count=301,
                width=100,
                height=100,
                limits=limits,
            )
        with self.assertRaises(VideoLimitExceededError):
            validate_video_dimensions(400, 300, limits)

    def test_missing_frame_rate_is_rejected_when_duration_cannot_be_checked(self):
        with self.assertRaises(VideoDecodeError):
            validate_video_metadata(
                fps=0,
                frame_count=100,
                width=320,
                height=240,
                limits=VideoProcessingLimits(),
            )

    def test_video_pipeline_reports_no_faces_without_claiming_temporal_metrics(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        capture = _FakeCapture(frames=[frame])
        cascade = type("NoFaces", (), {"detectMultiScale": lambda *_args, **_kwargs: []})()

        with (
            patch.object(video_detection.cv2, "VideoCapture", return_value=capture),
            patch.object(video_detection, "FACE_CASCADE", cascade),
        ):
            with self.assertRaisesRegex(NoFacesDetectedError, "No detectable faces"):
                video_detection.detect_video("unused.mp4", model=object())

        self.assertTrue(capture.released)

    def test_video_pipeline_rejects_decode_that_stops_before_reported_end(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        capture = _FakeCapture(frame_count=6, frames=[frame])

        with patch.object(video_detection.cv2, "VideoCapture", return_value=capture):
            with self.assertRaisesRegex(VideoDecodeError, "stopped before"):
                video_detection.detect_video("unused.mp4", model=object())

        self.assertTrue(capture.released)

    def test_video_pipeline_releases_capture_when_metadata_exceeds_limits(self):
        capture = _FakeCapture(frame_count=100)
        limits = VideoProcessingLimits(
            max_duration_seconds=60,
            max_decoded_frames=10,
            max_pixels=2_073_600,
            max_concurrent=1,
        )

        with patch.object(video_detection.cv2, "VideoCapture", return_value=capture):
            with self.assertRaises(VideoLimitExceededError):
                video_detection.detect_video("unused.mp4", model=object(), limits=limits)

        self.assertTrue(capture.released)

    def test_video_pipeline_releases_capture_when_video_cannot_be_opened(self):
        capture = _FakeCapture(opened=False)

        with patch.object(video_detection.cv2, "VideoCapture", return_value=capture):
            with self.assertRaisesRegex(VideoDecodeError, "could not be opened"):
                video_detection.detect_video("unused.mp4", model=object())

        self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
