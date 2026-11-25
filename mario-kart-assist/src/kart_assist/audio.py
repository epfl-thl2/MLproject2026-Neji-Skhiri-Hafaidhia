"""Convert confident predictions to rate-limited audio cues."""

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
