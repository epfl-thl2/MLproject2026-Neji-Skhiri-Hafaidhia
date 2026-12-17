"""Tests for graded cues (slight / normal / hard) derived from a driving model."""

import unittest

from kart_assist.audio import GradedCue, GradedCuePolicy
from kart_assist.labels import Prediction, Steering

L, S, R = Steering.LEFT, Steering.STRAIGHT, Steering.RIGHT


def feed(policy, steps, confidence=0.9):
    cues = []
    for i, steering in enumerate(steps):
        cue = policy.update(Prediction(steering, confidence), i * 0.1)
        if cue is not None:
            cues.append((round(i * 0.1, 1), cue.text))
    return cues


class GradedCueTests(unittest.TestCase):
    def test_straight_is_never_announced(self):
        self.assertEqual(feed(GradedCuePolicy(), [S] * 30), [])

    def test_short_correction_is_a_plain_cue(self):
        cues = feed(GradedCuePolicy(), [S] * 10 + [L, L] + [S] * 10)
        self.assertEqual(cues, [(1.1, "left")])

    def test_held_turn_starts_plain_then_becomes_hard(self):
        texts = [t for _, t in feed(GradedCuePolicy(), [S] * 8 + [R] * 12)]
        self.assertEqual(texts[0], "right")
        self.assertEqual(texts[-1], "hard right")
        self.assertNotIn("slight right", texts)

    def test_tapping_through_a_gentle_curve_becomes_slight(self):
        tapping = ([L, L, S, S, S] * 6)
        texts = [t for _, t in feed(GradedCuePolicy(), [S] * 8 + tapping)]
        self.assertEqual(texts[0], "left")
        self.assertIn("slight left", texts)
        self.assertNotIn("hard left", texts)

    def test_unconfident_predictions_are_ignored(self):
        self.assertEqual(feed(GradedCuePolicy(), [L] * 10, confidence=0.5), [])

    def test_same_cue_repeats_only_after_interval(self):
        cues = feed(GradedCuePolicy(repeat_interval=1.0), [L] * 30)
        hard = [t for t, text in cues if text == "hard left"]
        self.assertTrue(all(b - a >= 1.0 - 1e-9 for a, b in zip(hard, hard[1:])))

    def test_cue_text(self):
        self.assertEqual(GradedCue(L, "normal").text, "left")
        self.assertEqual(GradedCue(R, "hard").text, "hard right")

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            GradedCuePolicy(window=1, stable_frames=2)
        with self.assertRaises(ValueError):
            GradedCuePolicy(slight_below=0.8, hard_from=0.5)


if __name__ == "__main__":
    unittest.main()
