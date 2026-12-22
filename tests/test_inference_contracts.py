import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from backend.services import detection_service
from src import video_detection


class _FixedModel:
    def __init__(self, value: float):
        self.value = value

    def predict(self, _batch, verbose=0):
        return np.array([[self.value]], dtype=np.float32)


class InferenceContractTests(unittest.TestCase):
    def test_mobile_image_preprocessing_preserves_rgb_size_and_normalization(self):
        image = Image.new("RGBA", (2, 1))
        image.putpixel((0, 0), (255, 0, 0, 32))
        image.putpixel((1, 0), (0, 255, 64, 224))

        actual = detection_service._prepare_image(image)

        from keras.applications.mobilenet_v2 import preprocess_input

        expected_rgb = image.convert("RGB").resize(
            (224, 224),
            Image.Resampling.BILINEAR,
        )
        expected = preprocess_input(
            np.expand_dims(np.asarray(expected_rgb, dtype=np.float32), axis=0)
        )
        self.assertEqual(actual.shape, (1, 224, 224, 3))
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.isfinite(actual).all())
        self.assertGreaterEqual(float(actual.min()), -1.0)
        self.assertLessEqual(float(actual.max()), 1.0)
        np.testing.assert_allclose(actual, expected)

    def test_video_face_preprocessing_converts_bgr_to_rgb_and_scales(self):
        bgr_frame = np.empty((8, 8, 3), dtype=np.uint8)
        bgr_frame[:, :] = (10, 20, 30)

        actual = video_detection._prepare_face(bgr_frame, 0, 0, 8, 8)

        self.assertEqual(actual.shape, (1, 224, 224, 3))
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(
            actual[0, 0, 0],
            np.array([30, 20, 10], dtype=np.float32) / 255.0,
        )

    def test_image_sigmoid_label_mapping_is_fake_below_half_and_real_at_half(self):
        image = Image.new("RGB", (4, 4), (30, 80, 120))
        cases = ((0.49, "FAKE", 0.51), (0.50, "REAL", 0.50), (0.8, "REAL", 0.8))

        for raw_score, expected_class, expected_score in cases:
            with self.subTest(raw_score=raw_score):
                with (
                    patch.object(
                        detection_service,
                        "image_model_path",
                        return_value=Path("unused-checkpoint.keras"),
                    ),
                    patch.object(
                        detection_service,
                        "_model_at",
                        return_value=_FixedModel(raw_score),
                    ),
                    patch.object(
                        detection_service,
                        "_make_gradcam",
                        return_value=None,
                    ),
                ):
                    result = detection_service.detect_image(image)

                self.assertEqual(result["predicted_class"], expected_class)
                self.assertAlmostEqual(
                    result["prediction_score"],
                    expected_score,
                    places=6,
                )
                self.assertAlmostEqual(
                    result["raw_sigmoid_output"],
                    raw_score,
                    places=6,
                )


if __name__ == "__main__":
    unittest.main()
