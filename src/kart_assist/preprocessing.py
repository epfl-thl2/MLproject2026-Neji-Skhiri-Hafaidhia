"""Image preprocessing shared by training and inference: resize and scale to [0, 1]."""

import numpy as np
from PIL import Image
import torch


class FramePreprocessor:
    """Apply identical full-screen RGB preprocessing at training and inference."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height

    def __call__(self, image: Image.Image) -> torch.Tensor:
        resized = image.convert("RGB").resize(
            (self.width, self.height), Image.Resampling.BILINEAR
        )
        pixels = np.array(resized, dtype=np.float32) / 255.0
        return torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
