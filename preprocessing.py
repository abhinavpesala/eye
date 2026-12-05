
import numpy as np
import cv2
from PIL import Image, ImageOps

IMAGE_SIZE = 224


def prepare_image(image):
    """Convert an uploaded image into a normalized RGB tensor array."""

    if image is None:
        raise ValueError("No image was provided.")

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype("uint8"))

    image = ImageOps.exif_transpose(image).convert("RGB")

    original = np.array(image)

    # Basic eye-region detection; this is not a clinical measurement.
    gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)

    cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
    detector = cv2.CascadeClassifier(cascade_path)

    detections = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(20, 20)
    )

    if len(detections):
        x, y, w, h = max(detections, key=lambda box: box[2] * box[3])
        margin = int(max(w, h) * 0.25)

        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(original.shape[1], x + w + margin)
        y2 = min(original.shape[0], y + h + margin)

        cropped = original[y1:y2, x1:x2]
        eye_detected = True
    else:
        cropped = original
        eye_detected = False

    processed = Image.fromarray(cropped).resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(processed, dtype=np.float32) / 255.0
    tensor_array = np.transpose(array, (2, 0, 1))

    return {
        "original_image": image,
        "processed_image": processed,
        "input_array": tensor_array,
        "eye_detected": eye_detected,
        "crop_status": "Eye region detected" if eye_detected
                       else "No eye detected; full image used"
    }
