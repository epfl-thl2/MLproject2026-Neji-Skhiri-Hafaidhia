"""The steering CNN: three convolution blocks and a small classifier, optionally with a hop output."""

import torch
from torch import nn

from kart_assist.labels import CLASSES


class SteeringCNN(nn.Module):
    """A small image classifier for left, straight and right steering.

    With frames > 1, the input is that many consecutive screenshots stacked on
    the colour axis (oldest first), so the network can see motion.
    """

    def __init__(self, frames: int = 1, hop: bool = False) -> None:
        super().__init__()
        self.frames = frames
        self.hop = hop
        self.features = nn.Sequential(
            nn.Conv2d(3 * frames, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, len(CLASSES)),
        )
        # Second output: should R (hop / power-slide) be held? One logit.
        self.hop_head = nn.Linear(128, 1) if hop else None

    def forward_all(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Steering logits and, for hop models, the hop logit."""
        hidden = self.classifier[:-1](self.features(images))
        steering = self.classifier[-1](hidden)
        hop = self.hop_head(hidden).squeeze(1) if self.hop_head is not None else None
        return steering, hop

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Steering logits only (left, straight, right)."""
        return self.forward_all(images)[0]


def resolve_device(requested: str = "auto") -> torch.device:
    """The torch device for "auto": CUDA, then Apple MPS, then CPU."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
