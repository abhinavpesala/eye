
# ============================================================
# PHASE 2: GEOMETRY REGRESSION INFERENCE
# ============================================================

import json
from pathlib import Path

import joblib
import numpy as np


# ============================================================
# 1. ARTIFACT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

REGRESSOR_PATH = BASE_DIR / "phase2_final_huber_regressor.joblib"
IMPUTER_PATH = BASE_DIR / "phase2_geometry_imputer.joblib"
SCALER_PATH = BASE_DIR / "phase2_geometry_scaler.joblib"
FEATURES_PATH = BASE_DIR / "effective_feature_columns.json"


# ============================================================
# 2. LOAD PHASE 2 ARTIFACTS
# ============================================================

def load_geometry_artifacts():

    required_files = [
        REGRESSOR_PATH,
        IMPUTER_PATH,
        SCALER_PATH,
        FEATURES_PATH
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required Phase 2 artifact missing: {path}"
            )

    regressor = joblib.load(REGRESSOR_PATH)
    imputer = joblib.load(IMPUTER_PATH)
    scaler = joblib.load(SCALER_PATH)

    with open(FEATURES_PATH, "r", encoding="utf-8") as file:
        feature_columns = json.load(file)

    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError(
            "Invalid effective feature columns."
        )

    return regressor, imputer, scaler, feature_columns


# ============================================================
# 3. INITIALIZE ARTIFACTS
# ============================================================

REGRESSOR, IMPUTER, SCALER, FEATURE_COLUMNS = (
    load_geometry_artifacts()
)


# ============================================================
# 4. GEOMETRY PREDICTION
# ============================================================

def predict_geometry(student_features):

    features = np.asarray(
        student_features,
        dtype=np.float64
    )

    if features.ndim == 1:
        features = features.reshape(1, -1)

    if features.ndim != 2:
        raise ValueError(
            "Student features must be a 1D or 2D array."
        )

    if features.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError(
            f"Expected {len(FEATURE_COLUMNS)} features, "
            f"received {features.shape[1]}."
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "Student features contain invalid values."
        )

    # Phase 2 preprocessing order
    imputed_features = IMPUTER.transform(features)

    scaled_features = SCALER.transform(imputed_features)

    # Huber regression prediction
    predictions = REGRESSOR.predict(scaled_features)

    predictions = np.asarray(predictions)

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Geometry prediction contains invalid values."
        )

    return predictions


# ============================================================
# 5. MODULE TEST
# ============================================================

if __name__ == "__main__":

    print("Phase 2 geometry artifacts loaded successfully.")

    print("Expected feature count:", len(FEATURE_COLUMNS))

    print("Feature columns:", FEATURE_COLUMNS)

    print("Regressor:", type(REGRESSOR).__name__)

    print("Imputer:", type(IMPUTER).__name__)

    print("Scaler:", type(SCALER).__name__)
