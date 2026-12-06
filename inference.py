
# ============================================================
# inference.py
# EYE IMAGE PREPROCESSING + STUDENT MODEL + GEOMETRY REGRESSION
# ============================================================

import os
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download

from model import StudentModel


# ============================================================
# 1. CONFIGURATION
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

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. DOWNLOAD STUDENT CHECKPOINT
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

        if not model_path.is_file():
            raise FileNotFoundError(
                "Downloaded checkpoint does not exist."
            )

        print("Student checkpoint available:", model_path)

        return str(model_path)

    except Exception as error:
        raise RuntimeError(
            "Hugging Face checkpoint download failed. "
            "Check repository ID, filename, revision "
            "and HF_TOKEN if the repository is private. "
            f"Details: {error}"
        ) from error


# ============================================================
# 3. CONVERT IMAGE TO RGB
# ============================================================

def convert_to_rgb(image):

    if isinstance(image, (str, Path)):
        image = Image.open(image)

    elif isinstance(image, np.ndarray):
        image = Image.fromarray(
            image.astype(np.uint8)
        )

    if not isinstance(image, Image.Image):
        raise ValueError("Unsupported image format.")

    image = ImageOps.exif_transpose(image)

    return image.convert("RGB")


# ============================================================
# 4. IMAGE QUALITY ASSESSMENT
# ============================================================

def calculate_image_quality(image):

    image_array = np.asarray(image)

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
        quality_flags.append(
            "Image resolution is too low."
        )

    if brightness < 30 or brightness > 225:
        quality_flags.append(
            "Image brightness is unsuitable."
        )

    if contrast < 10:
        quality_flags.append(
            "Image contrast is too low."
        )

    if sharpness < 20:
        quality_flags.append(
            "Image may be blurry."
        )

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
# 5. EYE REGION DETECTION
# ============================================================

def detect_eye_region(image):

    gray = cv2.cvtColor(
        np.asarray(image),
        cv2.COLOR_RGB2GRAY
    )

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_eye.xml"
    )

    detector = cv2.CascadeClassifier(cascade_path)

    if detector.empty():
        raise RuntimeError(
            "OpenCV eye detector could not be loaded."
        )

    eyes = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(20, 20)
    )

    if len(eyes) == 0:
        return (
            image,
            False,
            [],
            "Eye region not detected."
        )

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
# 6. IMAGE STANDARDIZATION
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
# 7. COMPLETE IMAGE PREPROCESSING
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
# 8. LOAD TRAINED STUDENT MODEL
# ============================================================

def load_student_model(checkpoint_path):

    model = StudentModel()

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Unsupported checkpoint format."
        )

    if "student_state_dict" in checkpoint:
        state_dict = checkpoint["student_state_dict"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    else:
        state_dict = checkpoint

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# 9. STUDENT MODEL PREDICTION
# ============================================================

def predict_student(model, model_input):

    tensor = torch.from_numpy(
        np.asarray(
            model_input,
            dtype=np.float32
        )
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        output = model(tensor)

    if not isinstance(output, torch.Tensor):
        raise TypeError(
            "StudentModel must return a torch.Tensor."
        )

    if output.ndim == 1:
        output = output.unsqueeze(0)

    if output.ndim != 2:
        raise ValueError(
            "Expected a 2D student feature output. "
            f"Received shape: {tuple(output.shape)}"
        )

    features = output.detach().cpu().numpy()

    if not np.isfinite(features).all():
        raise ValueError(
            "Student model produced invalid features."
        )

    return features


# ============================================================
# 10. GEOMETRY REGRESSION
# ============================================================

def predict_geometry_from_student(student_features):

    try:
        from geometry_inference import predict_geometry

    except Exception as error:
        raise RuntimeError(
            "Could not load geometry inference artifacts. "
            "Verify that all four geometry artifacts are "
            "available beside geometry_inference.py. "
            f"Details: {error}"
        ) from error

    return predict_geometry(student_features)


# ============================================================
# 11. COMPLETE INFERENCE PIPELINE
# ============================================================

def run_inference(image):

    # Step 1: Preprocess uploaded image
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

    # Step 2: Download checkpoint
    checkpoint_path = download_model_checkpoint()

    # Step 3: Load student model
    model = load_student_model(checkpoint_path)

    # Step 4: Extract student output/features
    student_features = predict_student(
        model,
        result["model_input"]
    )

    # Step 5: Huber geometry regression
    geometry_prediction = predict_geometry_from_student(
        student_features
    )

    # Step 6: Return results
    result["checkpoint_path"] = checkpoint_path

    result["student_feature_shape"] = list(
        student_features.shape
    )

    result["geometry_prediction"] = (
        np.asarray(geometry_prediction).tolist()
    )

    result["prediction_status"] = (
        "Student model and geometry regression "
        "executed successfully."
    )

    # Never interpret this proxy as clinical diopters.
    result["clinical_diopter_estimate"] = None

    return result


# ============================================================
# 12. MODULE TEST
# ============================================================

if __name__ == "__main__":

    print("Device:", DEVICE)
    print("Hugging Face repository:", HF_REPO_ID)
    print("Checkpoint filename:", HF_MODEL_FILENAME)
    print("Inference module loaded successfully.")
