
# ============================================================
# HUGGING FACE MODEL DOWNLOADER
# ============================================================

import os
from pathlib import Path

from huggingface_hub import hf_hub_download


HF_REPO_ID = os.getenv(
    "HF_REPO_ID",
    "Abhipesala/astigmatism-model"
)

HF_MODEL_FILENAME = os.getenv(
    "HF_MODEL_FILENAME",
    "phase2_teacher_student_weights.pt"
)

HF_REVISION = os.getenv(
    "HF_REVISION",
    "main"
)


def download_model_checkpoint():

    """
    Download the trained PyTorch checkpoint from
    Hugging Face and return its local cached path.

    Supports public and private model repositories.
    """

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
                "Downloaded model checkpoint was not found."
            )

        print(
            f"Model checkpoint available: {model_path}"
        )

        return str(model_path)

    except Exception as error:

        raise RuntimeError(
            "Unable to download the Hugging Face checkpoint. "
            "Check repository visibility, filename, revision "
            "and HF_TOKEN if the repository is private. "
            f"Original error: {error}"
        ) from error
