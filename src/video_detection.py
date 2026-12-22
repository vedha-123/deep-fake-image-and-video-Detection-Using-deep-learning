import cv2
from cv2 import data as cv2_data
import keras
import numpy as np
import tensorflow as tf
from pathlib import Path

from backend.services.video_policy import (
    NoFacesDetectedError,
    VideoDecodeError,
    VideoLimitExceededError,
    VideoProcessingLimits,
    VIDEO_PROCESSING_LIMITS,
    validate_video_dimensions,
    validate_video_metadata,
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "deepfake_model.keras"
VIDEO_PATH = BASE_DIR / "sample_video.mp4"

IMG_SIZE = 224
FRAME_INTERVAL = 2

# Load OpenCV face detector
FACE_CASCADE = cv2.CascadeClassifier(
    cv2_data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


def _prepare_face(frame, x, y, width, height):
    face = frame[y : y + height, x : x + width]
    if face.size == 0:
        return None

    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    resized_face = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE))
    normalized_face = resized_face.astype("float32") / 255.0
    return np.expand_dims(normalized_face, axis=0)


def detect_video(
    video_path,
    model=None,
    limits: VideoProcessingLimits = VIDEO_PROCESSING_LIMITS,
):

    # Load trained CNN model
    if model is None:
        model = keras.models.load_model(str(MODEL_PATH))

    # Open video
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise VideoDecodeError("The uploaded video could not be opened for decoding.")

    predictions = []
    frame_count = 0
    detected_faces = 0

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        reported_frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        reported_width = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        reported_height = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        expected_frames = validate_video_metadata(
            fps=fps,
            frame_count=reported_frame_count,
            width=reported_width,
            height=reported_height,
            limits=limits,
        )

        while True:
            success, frame = cap.read()
            if not success:
                if frame_count == 0:
                    raise VideoDecodeError(
                        "The uploaded video contains no readable frames."
                    )
                if (
                    expected_frames is not None
                    and frame_count < expected_frames - 1
                ):
                    raise VideoDecodeError(
                        "Video decoding stopped before the reported end of the clip."
                    )
                break

            if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
                raise VideoDecodeError("The video decoder returned an invalid frame.")

            frame_height, frame_width = frame.shape[:2]
            validate_video_dimensions(frame_width, frame_height, limits)
            decoded_frames = frame_count + 1
            if decoded_frames > limits.max_decoded_frames:
                raise VideoLimitExceededError(
                    "Video exceeds the configured maximum of "
                    f"{limits.max_decoded_frames:,} decoded frames."
                )
            frame_timestamp = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            elapsed_seconds = max(
                decoded_frames / fps,
                frame_timestamp / 1000.0
                if np.isfinite(frame_timestamp) and frame_timestamp > 0
                else 0.0,
            )
            if elapsed_seconds > limits.max_duration_seconds:
                raise VideoLimitExceededError(
                    "Video exceeds the configured maximum duration of "
                    f"{limits.max_duration_seconds} seconds."
                )

            if frame_count % FRAME_INTERVAL == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = FACE_CASCADE.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(40, 40)
                )

                for (x, y, width, height) in faces:
                    image_batch = _prepare_face(frame, x, y, width, height)
                    if image_batch is None:
                        continue

                    score = model.predict(image_batch, verbose=0)[0][0]

                    predictions.append(float(score))
                    detected_faces += 1

            frame_count += 1

    finally:
        cap.release()

    if len(predictions) == 0:
        raise NoFacesDetectedError(
            "No detectable faces were found in this video. "
            "Try a clip containing a clearly visible face."
        )

    average_score = float(np.mean(predictions))
    score_variation = float(np.std(predictions))
    result = "REAL" if average_score >= 0.5 else "FAKE"
    confidence = average_score if result == "REAL" else 1 - average_score

    return (
        result,
        confidence,
        detected_faces,
        score_variation,
    )


# Main program
if __name__ == "__main__":

    try:

        result, confidence, faces, variation = (
            detect_video(VIDEO_PATH)
        )

        print("\nVIDEO DETECTION RESULT")
        print("----------------------")

        print("Prediction:", result)
        print(
            "Model score:",
            round(confidence * 100, 2),
            "%"
        )

        print("Faces analysed:", faces)

        print(
            "Across-face score spread (not temporal):",
            round(variation, 4)
        )

    except (NoFacesDetectedError, VideoDecodeError, VideoLimitExceededError) as error:

        print("\nERROR:", error)  