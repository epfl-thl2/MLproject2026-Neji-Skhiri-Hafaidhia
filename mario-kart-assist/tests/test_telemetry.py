import unittest
from kart_assist.telemetry import LiveTelemetry


class TelemetryTests(unittest.TestCase):
    def test_bounded_window_and_total_counts(self):
        stats = LiveTelemetry(window_size=2)
        self.assertIsNone(stats.report()["processing_ms"]["mean"])
        for duration in [0.01, 0.02, 0.03]:
            stats.record(duration, True)
        report = stats.report()
        self.assertEqual(report["predictions"], 3)
        self.assertEqual(report["cues"], 3)
        self.assertEqual(report["latency_window_samples"], 2)
        self.assertEqual(report["processing_ms"]["mean"], 25)
        self.assertEqual(report["processing_ms"]["p95"], 30)
