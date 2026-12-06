
import os
import torch
import numpy as np

from model import StudentModel
from huggingface_hub import hf_hub_download

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_student_model(checkpoint_path):

    model = StudentModel()

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    # Adjust this key to match the actual saved checkpoint.
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)

    model.to(DEVICE)
    model.eval()

    return model


def predict_student(model, model_input):

    tensor = torch.from_numpy(
        np.asarray(model_input, dtype=np.float32)
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prediction = model(tensor)

    return prediction.cpu().numpy()
