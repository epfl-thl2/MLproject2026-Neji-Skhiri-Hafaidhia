"""Optional probability-based steering stabilization, not an obstacle detector."""

from dataclasses import dataclass
import math
from typing import Sequence

from kart_assist.labels import CLASSES, CLASS_TO_INDEX, Steering


@dataclass(frozen=True)
class ControlConfig:
    """Thresholds of SteeringController: probability margins in [0, 1], times in seconds."""
    enter_margin: float = 0.12
    exit_margin: float = 0.03
    reversal_margin: float = 0.15
    smoothing_seconds: float = 0.0
    reset_gap_seconds: float = 0.5

    def __post_init__(self):
        values = (self.enter_margin, self.exit_margin, self.reversal_margin,
                  self.smoothing_seconds, self.reset_gap_seconds)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Controller parameters must be finite.")
        if not 0 <= self.exit_margin <= self.enter_margin <= 1:
            raise ValueError("Require 0 <= exit_margin <= enter_margin <= 1.")
        if not 0 <= self.reversal_margin <= 1:
            raise ValueError("reversal_margin must be in [0, 1].")
        if self.smoothing_seconds < 0 or self.reset_gap_seconds <= 0:
            raise ValueError("Smoothing must be nonnegative and reset gap positive.")


class SteeringController:
    """Use turn-vs-straight margins and hysteresis on ordered class probabilities.

    This is an experimental control heuristic: choosing straight does not imply
    the road is clear. No low-confidence 'safe action' is inferred. Smoothing is
    disabled by default; enabling it delays responses. Timestamps use seconds.
    """

    def __init__(self, config: ControlConfig | None = None):
        self.config = config or ControlConfig()
        self.reset()

    def reset(self):
        self.action = Steering.STRAIGHT
        self.probabilities = None
        self.timestamp = None

    def update(self, probabilities: Sequence[float], timestamp: float) -> Steering:
        values = tuple(float(value) for value in probabilities)
        if (len(values) != len(CLASSES) or
                not all(math.isfinite(value) and 0 <= value <= 1 for value in values) or
                not math.isclose(sum(values), 1.0, abs_tol=1e-5)):
            raise ValueError("Expected left, straight, right probabilities summing to one.")
        if not math.isfinite(timestamp):
            raise ValueError("Timestamp must be finite.")
        if self.timestamp is not None and timestamp <= self.timestamp:
            raise ValueError("Timestamps must increase; reset at the start of a new race.")
        cfg = self.config
        dt = None if self.timestamp is None else timestamp - self.timestamp
        if dt is not None and dt > cfg.reset_gap_seconds:
            self.reset()
        if self.probabilities is not None and cfg.smoothing_seconds > 0:
            alpha = -math.expm1(-dt / cfg.smoothing_seconds)
            values = tuple(old + alpha * (new - old)
                           for old, new in zip(self.probabilities, values))
        self.probabilities, self.timestamp = values, timestamp
        left, straight, right = values
        candidate = Steering.LEFT if left > right else Steering.RIGHT
        turn = max(left, right)
        # Do not invent a preferred turn when left and right tie.
        can_enter = left != right and turn > straight + cfg.enter_margin
        if self.action is Steering.STRAIGHT:
            self.action = candidate if can_enter else Steering.STRAIGHT
        else:
            current = values[CLASS_TO_INDEX[self.action]]
            if candidate != self.action and can_enter and turn > current + cfg.reversal_margin:
                self.action = candidate
            elif current <= straight + cfg.exit_margin:
                self.action = Steering.STRAIGHT
        return self.action


def action_statistics(actions: Sequence[str]) -> dict:
    """Count adjacent action changes; straight-separated turns are not direct reversals."""
    pairs = list(zip(actions, actions[1:]))
    return {
        "action_changes": sum(a != b for a, b in pairs),
        "direct_reversals": sum({a, b} == {"left", "right"} for a, b in pairs),
    }
