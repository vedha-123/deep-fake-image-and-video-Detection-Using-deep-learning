import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_FOLDER = BASE_DIR / "dataset" / "validation" / "fake"
OUTPUT_VIDEO = BASE_DIR / "sample_video.mp4"

images = sorted(IMAGE_FOLDER.glob("*.jpg"))

if len(images) == 0:
    print("No JPG images found!")
    raise SystemExit

first = cv2.imread(str(images[0]))

if first is None:
    print("Unable to read image!")
    raise SystemExit

height, width = first.shape[:2]

video = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    cv2.VideoWriter_fourcc(*"mp4v"),
    2,
    (width, height)
)

for image_path in images[:10]:
    frame = cv2.imread(str(image_path))

    if frame is not None:
        frame = cv2.resize(frame, (width, height))
        video.write(frame)

video.release()

print("Sample video created successfully!")
print(OUTPUT_VIDEO)