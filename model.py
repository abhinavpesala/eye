
import torch
import torch.nn as nn


class StudentModel(nn.Module):
    """
    Placeholder only.

    Replace this class with the exact student architecture
    used during Phase 2 training before loading the checkpoint.
    """

    def __init__(self):
        super().__init__()

        raise NotImplementedError(
            "Insert the exact Phase 2 student architecture here. "
            "Do not use an invented architecture to load trained weights."
        )

    def forward(self, x):
        raise NotImplementedError
