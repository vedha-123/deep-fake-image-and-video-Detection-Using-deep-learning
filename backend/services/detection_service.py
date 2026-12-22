import base64
import logging
import os
import time
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from backend.services.video_policy import VIDEO_PROCESSING_LIMITS


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE_MODEL_PATH = Path(
    r"D:\Deepfake_Project\models\mobilenetv2_deepfake.keras"
)
VIDEO_MODEL_PATH = PROJECT_ROOT / "models" / "deepfake_model.keras"
IMAGE_SIZE = (224, 224)
IMAGE_MODEL_NAME = "MobileNetV2"
VIDEO_MODEL_NAME = "Custom CNN (video)"


def image_model_path() -> Path:
    configured_path = Path(
        os.environ.get(
            "DEEPFAKE_MOBILENETV2_MODEL",
            str(DEFAULT_IMAGE_MODEL_PATH),
        )
    ).expanduser()
    if not configured_path.is_absolute():
        return PROJECT_ROOT / configured_path
    return configured_path


@lru_cache(maxsize=4)
def _load_keras_model(model_path: str):
    if not Path(model_path).is_file():
        raise FileNotFoundError("The configured model checkpoint is unavailable.")

    import keras

    return keras.models.load_model(model_path)


def _model_at(path: Path):
    return _load_keras_model(str(path.resolve()))


def _prepare_image(image: Image.Image) -> np.ndarray:
    from keras.applications.mobilenet_v2 import preprocess_input

    resized_image = image.convert("RGB").resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR,
    )
    image_array = np.asarray(resized_image, dtype=np.float32)
    image_batch = np.expand_dims(image_array, axis=0)
    return preprocess_input(image_batch)


def _make_gradcam(
    model,
    image_batch: np.ndarray,
    image: Image.Image,
    target_class: str,
) -> dict[str, str]:
    import cv2
    import tensorflow as tf
    from keras import Model, layers

    convolution_types = (layers.Conv2D, layers.DepthwiseConv2D)
    backbone_index = next(
        (
            index
            for index in range(len(model.layers) - 1, -1, -1)
            if isinstance(model.layers[index], Model)
            and any(
                isinstance(layer, convolution_types)
                and len(layer.output.shape) == 4
                for layer in model.layers[index].layers
            )
        ),
        None,
    )

    if backbone_index is None:
        convolution_layers = [
            layer
            for layer in model.layers
            if isinstance(layer, convolution_types) and len(layer.output.shape) == 4
        ]
        if not convolution_layers:
            raise ValueError("No suitable convolutional layer was found.")

        last_convolution = convolution_layers[-1]
        grad_model = Model(
            inputs=model.inputs,
            outputs=[last_convolution.output, model.output],
        )
    else:
        backbone = model.layers[backbone_index]
        convolution_layers = [
            layer
            for layer in backbone.layers
            if isinstance(layer, convolution_types) and len(layer.output.shape) == 4
        ]
        if not convolution_layers:
            raise ValueError("No suitable convolutional layer was found.")

        last_convolution = convolution_layers[-1]
        classifier_output = backbone.output
        for layer in model.layers[backbone_index + 1 :]:
            if isinstance(layer, layers.Dropout):
                classifier_output = layer(classifier_output, training=False)
            else:
                classifier_output = layer(classifier_output)

        grad_model = Model(
            inputs=backbone.input,
            outputs=[last_convolution.output, classifier_output],
        )

    with tf.GradientTape() as tape:
        activations, prediction = grad_model(image_batch, training=False)
        if prediction.shape[-1] != 1:
            raise ValueError("Grad-CAM requires a model with one sigmoid output.")
        class_score = (
            prediction[:, 0]
            if target_class == "REAL"
            else 1.0 - prediction[:, 0]
        )

    gradients = tape.gradient(class_score, activations)
    if gradients is None:
        raise ValueError(
            f"Gradients are not connected to layer '{last_convolution.name}'."
        )
    if not bool(tf.reduce_all(tf.math.is_finite(gradients)).numpy()):
        raise ValueError("The model produced non-finite Grad-CAM gradients.")

    channel_weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmap = tf.nn.relu(
        tf.reduce_sum(channel_weights * activations, axis=-1)
    )[0]
    maximum_activation = float(tf.reduce_max(heatmap).numpy())
    if not np.isfinite(maximum_activation) or maximum_activation <= 0:
        raise ValueError("Grad-CAM produced no positive activation.")

    heatmap = np.clip((heatmap / maximum_activation).numpy(), 0.0, 1.0)
    visualization_image = image.convert("RGB").copy()
    visualization_image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    original_rgb = np.asarray(visualization_image, dtype=np.uint8)
    height, width = original_rgb.shape[:2]
    heatmap = cv2.resize(
        heatmap,
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    heatmap = np.asarray(np.clip(heatmap * 255, 0, 255), dtype=np.uint8)
    colored_heatmap = cv2.cvtColor(
        cv2.applyColorMap(heatmap, cv2.COLORMAP_TURBO),
        cv2.COLOR_BGR2RGB,
    )
    overlay = cv2.addWeighted(original_rgb, 0.58, colored_heatmap, 0.42, 0)

    heatmap_buffer = BytesIO()
    overlay_buffer = BytesIO()
    Image.fromarray(colored_heatmap).save(heatmap_buffer, format="PNG")
    Image.fromarray(overlay).save(overlay_buffer, format="PNG")
    return {
        "heatmap_png_base64": base64.b64encode(heatmap_buffer.getvalue()).decode(
            "ascii"
        ),
        "overlay_png_base64": base64.b64encode(overlay_buffer.getvalue()).decode(
            "ascii"
        ),
        "layer": last_convolution.name,
    }


def detect_image(image: Image.Image) -> dict:
    started_at = time.perf_counter()
    model_path = image_model_path()
    model = _model_at(model_path)
    image_batch = _prepare_image(image)
    output = np.asarray(model.predict(image_batch, verbose=0))

    if output.size != 1:
        raise ValueError("The image model did not return one sigmoid output.")
    sigmoid_output = float(output.reshape(-1)[0])
    if not np.isfinite(sigmoid_output) or not 0.0 <= sigmoid_output <= 1.0:
        raise ValueError("The image model returned an invalid sigmoid output.")

    predicted_class = "REAL" if sigmoid_output >= 0.5 else "FAKE"
    prediction_score = (
        sigmoid_output if predicted_class == "REAL" else 1.0 - sigmoid_output
    )
    explanation = None
    explanation_error = None
    try:
        explanation = _make_gradcam(
            model,
            image_batch,
            image,
            predicted_class,
        )
    except Exception as error:
        logger.exception("Grad-CAM generation failed for an image detection.")
        explanation_error = type(error).__name__

    return {
        "detection_type": "IMAGE",
        "predicted_class": predicted_class,
        "prediction_score": prediction_score,
        "raw_sigmoid_output": sigmoid_output,
        "model_name": IMAGE_MODEL_NAME,
        "processing_time": time.perf_counter() - started_at,
        "explanation": explanation,
        "explanation_error": explanation_error,
    }


def detect_video(video_path: Path) -> dict:
    from src.video_detection import detect_video as run_video_pipeline

    started_at = time.perf_counter()
    model = _model_at(VIDEO_MODEL_PATH)
    (
        predicted_class,
        prediction_score,
        face_detections,
        score_variation,
    ) = run_video_pipeline(
        video_path,
        model=model,
        limits=VIDEO_PROCESSING_LIMITS,
    )

    return {
        "detection_type": "VIDEO",
        "predicted_class": predicted_class,
        "prediction_score": float(prediction_score),
        "model_name": VIDEO_MODEL_NAME,
        "processing_time": time.perf_counter() - started_at,
        "face_detections": int(face_detections),
        "score_variation": float(score_variation),
        "average_change": None,
    }


def available_models() -> list[dict[str, str | bool]]:
    return [
        {
            "model_name": IMAGE_MODEL_NAME,
            "task": "IMAGE",
            "architecture": "MobileNetV2",
            "available": image_model_path().is_file(),
        },
        {
            "model_name": VIDEO_MODEL_NAME,
            "task": "VIDEO",
            "architecture": "Custom CNN",
            "available": VIDEO_MODEL_PATH.is_file(),
        },
    ]
