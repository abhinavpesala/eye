
# ============================================================
# inference.py
# EYE IMAGE PREPROCESSING + HUGGING FACE CHECKPOINT
# ============================================================

import os
from pathlib import Path

import cv2
import numpy as np

from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

HF_REPO_ID = os.getenv(
    "HF_REPO_ID",
    "Abhipesala/astigmatism-model"
)

HF_MODEL_FILENAME = os.getenv(
    "HF_MODEL_FILENAME",
    "phase2_teacher_student_weights.pt"
)

HF_REVISION = os.getenv("HF_REVISION", "main")


# ============================================================
# 1. DOWNLOAD CHECKPOINT
# ============================================================

def download_model_checkpoint():

    token = os.getenv("HF_TOKEN") or None

    try:

        model_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_MODEL_FILENAME,
            repo_type="model",
            revision=HF_REVISION,
            token=token
        )

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                "Downloaded checkpoint does not exist."
            )

        print("Checkpoint available:", model_path)

        return str(model_path)

    except Exception as error:

        raise RuntimeError(
            "Hugging Face checkpoint download failed. "
            "Verify repository ID, filename, revision "
            "and HF_TOKEN if private. "
            f"Details: {error}"
        ) from error


# ============================================================
# 2. CONVERT INPUT IMAGE TO RGB
# ============================================================

def convert_to_rgb(image):

    if isinstance(image, (str, Path)):
        image = Image.open(image)

    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))

    if not isinstance(image, Image.Image):
        raise ValueError("Unsupported image format.")

    image = ImageOps.exif_transpose(image)

    return image.convert("RGB")


# ============================================================
# 3. IMAGE QUALITY ASSESSMENT
# ============================================================

def calculate_image_quality(image):

    image_array = np.array(image)

    gray = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2GRAY
    )

    sharpness = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )

    brightness = float(np.mean(gray))

    contrast = float(np.std(gray))

    height, width = gray.shape

    quality_flags = []

    if min(height, width) < 100:
        quality_flags.append("Image resolution is too low.")

    if brightness < 30 or brightness > 225:
        quality_flags.append("Image brightness is unsuitable.")

    if contrast < 10:
        quality_flags.append("Image contrast is too low.")

    if sharpness < 20:
        quality_flags.append("Image may be blurry.")

    return {
        "resolution": {
            "width": width,
            "height": height
        },
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "quality_flags": quality_flags
    }


# ============================================================
# 4. DETECT EYE REGION
# ============================================================

def detect_eye_region(image):

    gray = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2GRAY
    )

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_eye.xml"
    )

    eye_detector = cv2.CascadeClassifier(
        cascade_path
    )

    if eye_detector.empty():
        raise RuntimeError("Eye detector could not be loaded.")

    eyes = eye_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(20, 20)
    )

    if len(eyes) == 0:
        return image, False, [], "Eye region not detected."

    eyes = sorted(
        eyes,
        key=lambda box: box[2] * box[3],
        reverse=True
    )[:2]

    x_min = min(x for x, y, w, h in eyes)
    y_min = min(y for x, y, w, h in eyes)

    x_max = max(x + w for x, y, w, h in eyes)
    y_max = max(y + h for x, y, w, h in eyes)

    margin = 20

    x_min = max(0, x_min - margin)
    y_min = max(0, y_min - margin)

    x_max = min(image.width, x_max + margin)
    y_max = min(image.height, y_max + margin)

    cropped = image.crop(
        (x_min, y_min, x_max, y_max)
    )

    boxes = [
        [int(x), int(y), int(w), int(h)]
        for x, y, w, h in eyes
    ]

    return (
        cropped,
        True,
        boxes,
        "Eye region detected."
    )


# ============================================================
# 5. STANDARDIZE IMAGE SIZE
# ============================================================

def prepare_model_image(eye_crop):

    width, height = eye_crop.size

    side = max(width, height)

    canvas = Image.new(
        "RGB",
        (side, side),
        (0, 0, 0)
    )

    x_offset = (side - width) // 2
    y_offset = (side - height) // 2

    canvas.paste(
        eye_crop,
        (x_offset, y_offset)
    )

    resized = canvas.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        resized,
        dtype=np.float32
    ) / 255.0

    model_input = np.transpose(
        image_array,
        (2, 0, 1)
    )

    return resized, model_input


# ============================================================
# 6. COMPLETE IMAGE PREPROCESSING
# ============================================================

def preprocess_user_image(image):

    original = convert_to_rgb(image)

    quality = calculate_image_quality(original)

    eye_crop, eye_detected, boxes, crop_status = (
        detect_eye_region(original)
    )

    processed_image, model_input = prepare_model_image(
        eye_crop
    )

    return {
        "original_image": original,
        "processed_image": processed_image,
        "model_input": model_input,
        "eye_detected": eye_detected,
        "eye_boxes": boxes,
        "crop_status": crop_status,
        "quality": quality
    }


# ============================================================
# 7. INFERENCE ENTRY POINT
# ============================================================

def run_inference(image):

    result = preprocess_user_image(image)

    if not result["eye_detected"]:
        raise ValueError(result["crop_status"])

    if result["quality"]["quality_flags"]:
        raise ValueError(
            "Image quality checks failed: "
            + "; ".join(
                result["quality"]["quality_flags"]
            )
        )

    checkpoint_path = download_model_checkpoint()

    result["checkpoint_path"] = checkpoint_path

    # IMPORTANT:
    # Actual neural network loading and prediction
    # are pending architecture integration.

    result["clinical_diopter_estimate"] = None

    result["prediction_status"] = (
        "Image preprocessing completed and checkpoint "
        "downloaded. Neural network inference is pending."
    )

    return result
