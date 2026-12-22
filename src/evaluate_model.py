from pathlib import Path
import tensorflow as tf
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
VAL_DIR = BASE_DIR / "dataset" / "validation"
MODEL_PATH = BASE_DIR / "models" / "deepfake_model.keras"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Load validation dataset
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["fake", "real"],
    shuffle=False
)

# Normalize images
normalization = tf.keras.layers.Rescaling(1.0 / 255)

val_ds = val_ds.map(
    lambda images, labels: (normalization(images), labels)
)

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Actual labels
y_true = np.concatenate([
    labels.numpy().ravel() for _, labels in val_ds
]).astype(int)

# Predicted probabilities and labels
predictions = model.predict(val_ds, verbose=1).ravel()
y_pred = (predictions >= 0.5).astype(int)

# Calculate evaluation metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

# Display results
print("\n===== DEEPFAKE MODEL EVALUATION =====")
print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1-score : {f1 * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["FAKE", "REAL"],
    zero_division=0
))