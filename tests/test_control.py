"""Tests for the optional steering stabilization (kart_assist.control)."""

import unittest

from kart_assist.control import ControlConfig, SteeringController, action_statistics
from kart_assist.labels import Steering


class ControlTests(unittest.TestCase):
    def test_ambiguous_turn_does_not_start_turn(self):
        controller = SteeringController()
        for i, probabilities in enumerate([(0.36, 0.35, 0.29), (0.30, 0.35, 0.35), (0.45, 0.10, 0.45)]):
            self.assertEqual(controller.update(probabilities, i / 10), Steering.STRAIGHT)

    def test_hysteresis_keeps_turn_then_releases(self):
        controller = SteeringController()
        self.assertEqual(controller.update((0.7, 0.2, 0.1), 0), Steering.LEFT)
        # Too weak to start a new turn, but enough to continue the established turn.
        self.assertEqual(controller.update((0.48, 0.40, 0.12), 0.1), Steering.LEFT)
        self.assertEqual(controller.update((0.43, 0.42, 0.15), 0.2), Steering.STRAIGHT)
        self.assertEqual(controller.update((0.48, 0.40, 0.12), 0.3), Steering.STRAIGHT)

    def test_reversal_requires_margin_but_strong_reversal_is_immediate(self):
        controller = SteeringController()
        controller.update((0.8, 0.1, 0.1), 0)
        self.assertEqual(controller.update((0.40, 0.15, 0.45), 0.1), Steering.LEFT)
        self.assertEqual(controller.update((0.1, 0.1, 0.8), 0.2), Steering.RIGHT)
        self.assertEqual(controller.update((0.1, 0.8, 0.1), 0.3), Steering.STRAIGHT)

    def test_smoothing_uses_elapsed_time_and_reset_clears_history(self):
        config = ControlConfig(smoothing_seconds=0.2, reset_gap_seconds=2)
        a, b = SteeringController(config), SteeringController(config)
        for controller in (a, b):
            controller.update((0.8, 0.1, 0.1), 0)
        a.update((0.1, 0.1, 0.8), 0.1)
        a.update((0.1, 0.1, 0.8), 0.2)
        b.update((0.1, 0.1, 0.8), 0.2)
        for x, y in zip(a.probabilities, b.probabilities):
            self.assertAlmostEqual(x, y)
        a.reset()
        self.assertEqual(a.update((0.1, 0.1, 0.8), 0), Steering.RIGHT)

    def test_long_gap_resets_smoothing_and_turn_state(self):
        controller = SteeringController(ControlConfig(smoothing_seconds=1))
        controller.update((0.8, 0.1, 0.1), 0)
        self.assertEqual(controller.update((0.48, 0.40, 0.12), 1), Steering.STRAIGHT)
        self.assertEqual(controller.probabilities, (0.48, 0.40, 0.12))

    def test_invalid_inputs_do_not_mutate_state(self):
        controller = SteeringController()
        controller.update((0.8, 0.1, 0.1), 0)
        for probabilities in [(0.8, 0.1), (0.8, 0.1, 0.2), (float('nan'), 0, 1), (-0.1, 0.2, 0.9)]:
            with self.assertRaises(ValueError):
                controller.update(probabilities, 0.1)
        for timestamp in [0, -1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                controller.update((0.1, 0.8, 0.1), timestamp)
        self.assertEqual(controller.action, Steering.LEFT)
        self.assertEqual(controller.timestamp, 0)

    def test_invalid_parameters(self):
        for kwargs in [dict(enter_margin=-0.1), dict(exit_margin=0.2), dict(reversal_margin=2),
                       dict(smoothing_seconds=-1), dict(reset_gap_seconds=0),
                       dict(enter_margin=float('nan'))]:
            with self.assertRaises(ValueError):
                ControlConfig(**kwargs)

    def test_statistics_distinguish_reversals_from_changes(self):
        self.assertEqual(action_statistics(['left', 'straight', 'right', 'left', 'left']),
                         {'action_changes': 3, 'direct_reversals': 1})
        self.assertEqual(action_statistics([]), {'action_changes': 0, 'direct_reversals': 0})
