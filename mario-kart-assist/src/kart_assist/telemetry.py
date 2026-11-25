"""Bounded-memory local processing latency measurements (not capture latency)."""

from collections import deque
import math


class LiveTelemetry:
    def __init__(self, window_size: int = 10000):
        self.latencies = deque(maxlen=window_size)
        self.predictions = 0
        self.cues = 0

    def record(self, duration: float, emitted: bool):
        self.latencies.append(duration * 1000)
        self.predictions += 1
        self.cues += int(emitted)

    def report(self) -> dict:
        values = sorted(self.latencies)
        return {
            "predictions": self.predictions,
            "cues": self.cues,
            "latency_scope": "rectification through cue dispatch; excludes capture, transport and audio output latency",
            "latency_window_samples": len(values),
            "processing_ms": {
                "mean": sum(values) / len(values) if values else None,
                "p50": values[math.ceil(0.50 * len(values)) - 1] if values else None,
                "p95": values[math.ceil(0.95 * len(values)) - 1] if values else None,
                "max": max(values) if values else None,
            },
        }
