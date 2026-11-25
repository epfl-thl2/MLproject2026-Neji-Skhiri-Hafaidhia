from dataclasses import dataclass
from pathlib import Path
import tomllib
import math


@dataclass(frozen=True)
class TrainingConfig:
    image_width: int = 128
    image_height: int = 112
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 0.001
    validation_fraction: float = 0.2
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if min(self.image_width, self.image_height) < 16:
            raise ValueError("Image dimensions must be at least 16 pixels.")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("Epochs and batch size must be positive.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("Validation fraction must be between 0 and 1.")

    @classmethod
    def from_file(cls, path: Path) -> "TrainingConfig":
        with path.open("rb") as file:
            config = tomllib.load(file)
        return cls(**config["training"])
