"""Tests for the rule-based cue filter (kart_assist.audio.CuePolicy)."""

import unittest

from kart_assist.audio import CuePolicy
from kart_assist.labels import Prediction, Steering


class CuePolicyTests(unittest.TestCase):
    def test_confidence_and_cooldowns(self):
        policy = CuePolicy(threshold=0.7, min_interval=0.25, repeat_interval=1.0)
        left = Prediction(Steering.LEFT, 0.9)
        right = Prediction(Steering.RIGHT, 0.8)
        self.assertIsNone(policy.update(Prediction(Steering.LEFT, 0.5), 0.0))
        self.assertEqual(policy.update(left, 0.1), Steering.LEFT)
        self.assertIsNone(policy.update(left, 0.2))
        self.assertIsNone(policy.update(right, 0.3))
        self.assertEqual(policy.update(right, 0.4), Steering.RIGHT)
        self.assertEqual(policy.update(right, 1.5), Steering.RIGHT)

    def test_unstable_predictions_and_uncertainty(self):
        policy = CuePolicy(stable_frames=2)
        left = Prediction(Steering.LEFT, 0.9)
        right = Prediction(Steering.RIGHT, 0.9)
        self.assertIsNone(policy.update(left, 0))
        self.assertIsNone(policy.update(right, 0.1))
        self.assertIsNone(policy.update(left, 0.2))
        self.assertEqual(policy.update(left, 0.3), Steering.LEFT)
        self.assertIsNone(policy.update(Prediction(Steering.LEFT, 0.1), 0.4))
        self.assertIsNone(policy.update(left, 0.5))
        self.assertIsNone(policy.update(left, 0.6))  # uncertainty does not reset cooldown
        self.assertEqual(policy.update(left, 1.4), Steering.LEFT)

    def test_nonfinite_confidence_never_emits(self):
        policy = CuePolicy()
        for confidence in [float("nan"), float("inf"), -0.1, 1.1]:
            self.assertIsNone(policy.update(Prediction(Steering.LEFT, confidence), 0))
        with self.assertRaises(ValueError):
            CuePolicy(stable_frames=0)
        with self.assertRaises(ValueError):
            CuePolicy(repeat_interval=float("inf"))


if __name__ == "__main__":
    unittest.main()
