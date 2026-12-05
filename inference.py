
# ============================================================
# inference.py
# EYE IMAGE INPUT + PREPROCESSING PIPELINE
# Clinical diopter prediction is not enabled without validation.
# ============================================================

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

IMAGE_SIZE = 224

CASCADE_PATH = (
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

EYE_DETECTOR = cv2.CascadeClassifier(CASCADE_PATH)

if EYE_DETECTOR.empty():
    raise RuntimeError("Unable to load OpenCV eye detector.")


# ------------------------------------------------------------
# IMAGE CONVERSION
# ------------------------------------------------------------

def convert_to_rgb(image):
    """
    Convert uploaded PIL / NumPy image into RGB format.
    Correct image orientation using EXIF metadata.
    """

    if image is None:
        raise ValueError("Please upload an eye image.")

    if isinstance(image, np.ndarray):

        if image.ndim == 2:
            image = cv2.cvtColor(
                image.astype(np.uint8),
                cv2.COLOR_GRAY2RGB
            )

        elif image.shape[-1] == 4:
            image = cv2.cvtColor(
                image.astype(np.uint8),
                cv2.COLOR_RGBA2RGB
            )

        elif image.shape[-1] == 3:
            image = image.astype(np.uint8)

        else:
            raise ValueError("Unsupported image format.")

        return image

    if isinstance(image, (str, Path)):
        image = Image.open(image)

    if isinstance(image, Image.Image):

        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        return np.asarray(image)

    raise TypeError("Unsupported input. Use PIL or NumPy image.")


# ------------------------------------------------------------
# IMAGE QUALITY ANALYSIS
# ------------------------------------------------------------

def calculate_image_quality(image):

    gray = cv2.cvtColor(
        image,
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

    if min(height, width) < 160:
        quality_flags.append(
            "Image resolution is too low."
        )

    if sharpness < 35:
        quality_flags.append(
            "Image may be blurry."
        )

    if brightness < 35:
        quality_flags.append(
            "Image may be too dark."
        )

    if brightness > 220:
        quality_flags.append(
            "Image may be overexposed."
        )

    return {
        "image_width": int(width),
        "image_height": int(height),
        "sharpness_score": round(sharpness, 2),
        "brightness_mean": round(brightness, 2),
        "contrast_score": round(contrast, 2),
        "quality_flags": quality_flags,
        "quality_status": (
            "Review required"
            if quality_flags
            else "Basic image quality checks passed"
        )
    }


# ------------------------------------------------------------
# EYE REGION DETECTION
# ------------------------------------------------------------

def detect_eye_region(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    gray = cv2.equalizeHist(gray)

    detected = EYE_DETECTOR.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(25, 25)
    )

    if len(detected) == 0:
        return None, []

    # Select at most two largest candidate regions.
    detected = sorted(
        detected,
        key=lambda box: box[2] * box[3],
        reverse=True
    )[:2]

    boxes = [
        tuple(map(int, box))
        for box in detected
    ]

    # Combine the detected regions.
    x_min = min(x for x, y, w, h in boxes)
    y_min = min(y for x, y, w, h in boxes)

    x_max = max(x + w for x, y, w, h in boxes)
    y_max = max(y + h for x, y, w, h in boxes)

    height, width = image.shape[:2]

    # Add margins around the detected eye regions.
    margin_x = int((x_max - x_min) * 0.40)
    margin_y = int((y_max - y_min) * 0.60)

    x1 = max(0, x_min - margin_x)
    y1 = max(0, y_min - margin_y)

    x2 = min(width, x_max + margin_x)
    y2 = min(height, y_max + margin_y)

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        return None, boxes

    return crop, boxes


# ------------------------------------------------------------
# SQUARE IMAGE PREPARATION
# ------------------------------------------------------------

def prepare_model_image(eye_crop):

    height, width = eye_crop.shape[:2]

    # Preserve the original aspect ratio.
    side = max(height, width)

    square = np.zeros(
        (side, side, 3),
        dtype=np.uint8
    )

    y_offset = (side - height) // 2
    x_offset = (side - width) // 2

    square[
        y_offset:y_offset + height,
        x_offset:x_offset + width
    ] = eye_crop

    resized = cv2.resize(
        square,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    # Standard RGB normalization.
    normalized = resized.astype(
        np.float32
    ) / 255.0

    # HWC -> CHW, for a typical PyTorch image model.
    model_input = np.transpose(
        normalized,
        (2, 0, 1)
    )

    return resized, model_input


# ------------------------------------------------------------
# MAIN USER INPUT PREPROCESSING
# ------------------------------------------------------------

def preprocess_user_image(image):

    rgb_image = convert_to_rgb(image)

    if rgb_image.size == 0:
        raise ValueError("Uploaded image is empty.")

    original_height, original_width = rgb_image.shape[:2]

    if min(original_height, original_width) < 100:
        raise ValueError(
            "Image is too small. Please upload a clearer image."
        )

    # Assess the original image.
    quality_report = calculate_image_quality(
        rgb_image
    )

    # Detect the visible eye region.
    eye_crop, detected_boxes = detect_eye_region(
        rgb_image
    )

    detection_success = eye_crop is not None

    if detection_success:

        display_image, model_input = prepare_model_image(
            eye_crop
        )

        crop_status = "Eye region detected."

    else:

        # Preserve image for inspection, but do not claim
        # that an eye region was successfully detected.
        display_image = cv2.resize(
            rgb_image,
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        model_input = None

        crop_status = (
            "Eye region could not be detected reliably. "
            "Please upload a closer, clearer eye photograph."
        )

    return {
        "original_image": rgb_image,
        "processed_image": display_image,
        "model_input": model_input,
        "eye_detected": detection_success,
        "detected_regions": detected_boxes,
        "crop_status": crop_status,
        "quality": quality_report
    }


# ------------------------------------------------------------
# INFERENCE ENTRY POINT
# ------------------------------------------------------------

def run_inference(image):

    result = preprocess_user_image(image)

    if not result["eye_detected"]:
        raise ValueError(
            result["crop_status"]
        )

    if result["quality"]["quality_flags"]:
        raise ValueError(
            "Image quality checks failed: "
            + "; ".join(
                result["quality"]["quality_flags"]
            )
        )

    # --------------------------------------------------------
    # MODEL INTEGRATION POINT
    # --------------------------------------------------------
    #
    # Load the exact Phase 2 student checkpoint here.
    # Apply the exact training-time preprocessing.
    # Extract embeddings and use the trained Huber regressor.
    #
    # The architecture, checkpoint format, feature ordering
    # and regression artifact must be verified first.
    #
    # Do NOT convert an image-quality score into diopters.
    # --------------------------------------------------------

    result["prediction_status"] = (
        "Preprocessing successful. "
        "Trained model inference is not yet connected."
    )

    result["clinical_diopter_estimate"] = None

    return result
