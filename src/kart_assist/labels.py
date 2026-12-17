"""Steering classes shared by data, training and inference, and the prediction type."""

from dataclasses import dataclass
from enum import Enum


class Steering(str, Enum):
    """The three steering classes predicted by the model."""
    LEFT = "left"
    STRAIGHT = "straight"
    RIGHT = "right"


# Persist this order in checkpoints so training and inference agree.
CLASSES = tuple(Steering)
CLASS_TO_INDEX = {label: index for index, label in enumerate(CLASSES)}


def steering_from_buttons(left: bool, right: bool) -> Steering | None:
    """Steering label from the D-pad state; None when left and right are both held."""
    if left and right:
        return None
    if left:
        return Steering.LEFT
    if right:
        return Steering.RIGHT
    return Steering.STRAIGHT


@dataclass(frozen=True)
class Prediction:
    """One prediction: steering, its probability, and the optional hop output."""
    steering: Steering
    confidence: float
    hop: bool | None = None               # hop models only: hold R?
    hop_probability: float | None = None
    probabilities: tuple[float, float, float] | None = None  # in CLASSES order
