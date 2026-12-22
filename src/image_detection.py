from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "deepfake_model.keras"
IMG_SIZE = 224


def detect_deepfake(image_path):
    model = tf.keras.models.load_model(MODEL_PATH)

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read image. Check the image path.")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)

    prediction = float(model.predict(image, verbose=0)[0][0])

    # Training labels: FAKE = 0, REAL = 1
    if prediction >= 0.5:
        result = "REAL"
        confidence = prediction
    else:
        result = "FAKE"
        confidence = 1 - prediction

    return result, confidence


if __name__ == "__main__":
    print("Deepfake Image Detection")
    print("Model:", MODEL_PATH)

    test_image = input("Enter image path: ").strip().strip('"')

    try:
        result, confidence = detect_deepfake(test_image)
        print("Prediction:", result)
        print(f"Confidence: {confidence * 100:.2f}%")
    except Exception as error:
        print("Error:", error)