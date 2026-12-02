from dataclasses import dataclass
from enum import Enum


class Steering(str, Enum):
    LEFT = "left"
    STRAIGHT = "straight"
    RIGHT = "right"


# Persist this order in checkpoints so training and inference agree.
CLASSES = tuple(Steering)
CLASS_TO_INDEX = {label: index for index, label in enumerate(CLASSES)}


def steering_from_buttons(left: bool, right: bool) -> Steering | None:
    if left and right:
        return None
    if left:
        return Steering.LEFT
    if right:
        return Steering.RIGHT
    return Steering.STRAIGHT


@dataclass(frozen=True)
class Prediction:
    steering: Steering
    confidence: float
    hop: bool | None = None               # hop models only: hold R?
    hop_probability: float | None = None
    probabilities: tuple[float, float, float] | None = None  # CLASSES order; legacy constructors supported
