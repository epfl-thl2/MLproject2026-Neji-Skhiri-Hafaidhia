"""Convert confident predictions to rate-limited audio cues."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import wave
import math

from kart_assist.labels import Prediction, Steering


class CuePolicy:
    def __init__(self, threshold: float = 0.65, min_interval: float = 0.25,
                 repeat_interval: float = 1.0, stable_frames: int = 1) -> None:
        if not all(math.isfinite(value) for value in (threshold, min_interval, repeat_interval)):
            raise ValueError("Cue thresholds and intervals must be finite.")
        if not isinstance(stable_frames, int) or stable_frames < 1:
            raise ValueError("Stable frames must be a positive integer.")
        if not 0 <= threshold <= 1 or not 0 <= min_interval <= repeat_interval:
            raise ValueError("Invalid cue threshold or intervals.")
        self.stable_frames = stable_frames
        self.candidate = None
        self.candidate_count = 0
        self.threshold = threshold
        self.min_interval = min_interval
        self.repeat_interval = repeat_interval
        self.last_steering = None
        self.last_time = float("-inf")

    def update(self, prediction: Prediction, timestamp: float) -> Steering | None:
        if not math.isfinite(timestamp):
            raise ValueError("Cue timestamp must be finite.")
        if not math.isfinite(prediction.confidence) or not self.threshold <= prediction.confidence <= 1:
            self.candidate = None
            self.candidate_count = 0
            return None

        if prediction.steering == self.candidate:
            self.candidate_count += 1
        else:
            self.candidate = prediction.steering
            self.candidate_count = 1
        if self.candidate_count < self.stable_frames:
            return None

        elapsed = timestamp - self.last_time
        changed = prediction.steering != self.last_steering
        interval = self.min_interval if changed else self.repeat_interval
        if elapsed < interval:
            return None

        self.last_steering = prediction.steering
        self.last_time = timestamp
        return prediction.steering


LEVELS = ("slight", "normal", "hard")


@dataclass(frozen=True)
class GradedCue:
    """A turn cue with how much to steer: on a D-pad, how long/often to hold the direction."""
    steering: Steering           # LEFT or RIGHT (straight is never announced)
    level: str                   # "slight", "normal" or "hard"

    @property
    def text(self) -> str:
        return self.steering.value if self.level == "normal" else f"{self.level} {self.steering.value}"


class GradedCuePolicy:
    """Like CuePolicy, but for turns only, and graded by how much the model is steering.

    A turn starts with a plain cue ("left"): its strength cannot be known yet. Once the
    turn has lasted `window` decisions (0.1 s each), the level is the share of those
    decisions that steer in its direction: below `slight_below` -> "slight left" (the
    model only taps the direction, a gentle curve), from `hard_from` -> "hard left"
    (it holds it), else "left". A turn ends after `gap` decisions without that
    direction. A change of level counts as a new cue (announced after min_interval);
    the same cue is repeated at most every repeat_interval.
    """

    def __init__(self, threshold: float = 0.65, min_interval: float = 0.25,
                 repeat_interval: float = 1.0, stable_frames: int = 2, window: int = 8,
                 slight_below: float = 0.55, hard_from: float = 0.8, gap: int = 4) -> None:
        if not all(math.isfinite(v) for v in (threshold, min_interval, repeat_interval,
                                               slight_below, hard_from)):
            raise ValueError("Cue thresholds and intervals must be finite.")
        if not isinstance(stable_frames, int) or stable_frames < 1:
            raise ValueError("Stable frames must be a positive integer.")
        if not isinstance(window, int) or window < stable_frames:
            raise ValueError("The window must be an integer of at least stable_frames decisions.")
        if not 0 <= threshold <= 1 or not 0 <= min_interval <= repeat_interval:
            raise ValueError("Invalid cue threshold or intervals.")
        if not 0 < slight_below <= hard_from <= 1:
            raise ValueError("Require 0 < slight_below <= hard_from <= 1.")
        self.threshold, self.min_interval, self.repeat_interval = threshold, min_interval, repeat_interval
        self.stable_frames, self.slight_below, self.hard_from = stable_frames, slight_below, hard_from
        self.history = deque(maxlen=window)
        self.gap = gap
        self.step = 0
        self.turn, self.turn_start, self.turn_seen = None, 0, -10**9
        self.candidate, self.candidate_count = None, 0
        self.last_cue, self.last_time = None, float("-inf")

    def level(self, steering: Steering) -> str:
        if steering is not self.turn or self.step - self.turn_start + 1 < self.history.maxlen:
            return "normal"   # too early in the turn to judge its strength
        share = sum(s is steering for s in self.history) / self.history.maxlen
        return "slight" if share < self.slight_below else "hard" if share >= self.hard_from else "normal"

    def update(self, prediction: Prediction, timestamp: float) -> GradedCue | None:
        if not math.isfinite(timestamp):
            raise ValueError("Cue timestamp must be finite.")
        self.step += 1
        self.history.append(prediction.steering)
        if prediction.steering is not Steering.STRAIGHT:
            if prediction.steering is not self.turn or self.step - self.turn_seen > self.gap:
                self.turn, self.turn_start = prediction.steering, self.step   # a new turn begins
            self.turn_seen = self.step
        confident = math.isfinite(prediction.confidence) and self.threshold <= prediction.confidence <= 1
        if not confident or prediction.steering is Steering.STRAIGHT:
            self.candidate, self.candidate_count = None, 0
            return None
        if prediction.steering == self.candidate:
            self.candidate_count += 1
        else:
            self.candidate, self.candidate_count = prediction.steering, 1
        if self.candidate_count < self.stable_frames:
            return None
        cue = GradedCue(prediction.steering, self.level(prediction.steering))
        interval = self.repeat_interval if cue == self.last_cue else self.min_interval
        if timestamp - self.last_time < interval:
            return None
        self.last_cue, self.last_time = cue, timestamp
        return cue


class TonePlayer:
    """Play brief, distinct tones. Headphones are optional."""

    def __init__(self) -> None:
        import numpy as np
        import sounddevice as sd

        self.sd = sd
        self.sample_rate = 44100
        time = np.arange(int(self.sample_rate * 0.12)) / self.sample_rate
        envelope = np.sin(np.pi * np.arange(len(time)) / len(time)) ** 2
        self.tones = {}
        for label, frequency in [(Steering.LEFT, 440), (Steering.STRAIGHT, 660), (Steering.RIGHT, 880)]:
            signal = 0.15 * envelope * np.sin(2 * np.pi * frequency * time)
            self.tones[label] = signal.astype(np.float32)

    def play(self, steering: Steering) -> None:
        self.sd.play(self.tones[steering], self.sample_rate, blocking=False)

    def close(self) -> None:
        self.sd.stop()


class WavCuePlayer:
    """Play pre-recorded speech from left.wav, straight.wav and right.wav."""

    def __init__(self, directory: Path) -> None:
        import numpy as np
        import sounddevice as sd

        self.sd = sd
        self.clips = {}
        for label in Steering:
            path = directory / f"{label.value}.wav"
            with wave.open(str(path), "rb") as file:
                if file.getsampwidth() != 2 or file.getnchannels() not in (1, 2):
                    raise ValueError(f"{path}: use 16-bit mono or stereo PCM WAV.")
                samples = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
                samples = samples.reshape(-1, file.getnchannels()).astype(np.float32) / 32768
                self.clips[label] = (samples, file.getframerate())

    def play(self, steering: Steering) -> None:
        samples, sample_rate = self.clips[steering]
        self.sd.play(samples, sample_rate, blocking=False)

    def close(self) -> None:
        self.sd.stop()
