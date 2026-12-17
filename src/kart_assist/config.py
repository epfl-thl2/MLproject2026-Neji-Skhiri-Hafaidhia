"""Training settings, read from the [training] table of a TOML file in configs/."""

from dataclasses import dataclass
from pathlib import Path
import tomllib
import math


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters of an imitation training run (see configs/baseline.toml)."""
    image_width: int = 128
    image_height: int = 112
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 0.001
    validation_fraction: float = 0.2
    seed: int = 42
    device: str = "auto"
    splits_file: str = ""  # CSV assigning each session to train/validation/test; empty = random split
    class_weighting: str = "inverse"  # "inverse", "sqrt" (gentler) or "none"
    label_shift: int = 0  # predict the input this many sampled frames later (1 = 0.1 s)
    frame_stack: int = 1  # number of consecutive screenshots (0.1 s apart) given to the model
    predict_hop: bool = False  # second output: hold R (hop / power-slide) or not
    hop_loss_weight: float = 1.0  # weight of the hop loss next to the steering loss

    def __post_init__(self) -> None:
        if min(self.image_width, self.image_height) < 16:
            raise ValueError("Image dimensions must be at least 16 pixels.")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("Epochs and batch size must be positive.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("Validation fraction must be between 0 and 1.")
        if self.class_weighting not in ("inverse", "sqrt", "none"):
            raise ValueError('class_weighting must be "inverse", "sqrt" or "none".')
        if not 0 <= self.label_shift <= 20:
            raise ValueError("label_shift must be between 0 and 20 sampled frames.")
        if not 1 <= self.frame_stack <= 4:
            raise ValueError("frame_stack must be between 1 and 4.")
        if self.hop_loss_weight < 0:
            raise ValueError("hop_loss_weight must be zero or positive.")

    @classmethod
    def from_file(cls, path: Path) -> "TrainingConfig":
        with path.open("rb") as file:
            config = tomllib.load(file)
        return cls(**config["training"])
