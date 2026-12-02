"""Exercise the actual driver entry point without a ROM or emulator installation."""
from contextlib import redirect_stdout
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HAS_ML = all(importlib.util.find_spec(m) for m in ['numpy', 'PIL', 'torch'])


@unittest.skipUnless(HAS_ML, 'ML dependencies not installed')
class DriverControlTests(unittest.TestCase):
    def test_raw_and_stable_execute_and_log_different_actions(self):
        import numpy as np
        from kart_assist.labels import Prediction, Steering
        path = Path(__file__).resolve().parents[1] / 'scripts' / 'drive_retro.py'
        spec = importlib.util.spec_from_file_location('drive_under_test', path)
        driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver)

        class FakeEnv:
            buttons = ['B', 'LEFT', 'RIGHT', 'R']
            def __init__(self):
                self.steps = 0
                self.actions = []
                self.closed = False
            def observation(self):
                return np.zeros((224, 256, 3), dtype=np.uint8)
            def reset(self):
                return self.observation(), {}
            def step(self, action):
                self.steps += 1
                self.actions.append(action.copy())
                return self.observation(), 0, False, False, {
                    'lap': 133 if self.steps >= 14 else 128,
                    'current_checkpoint': self.steps, 'lapsize': 30, 'surface': 0x40}
            def close(self):
                self.closed = True

        class FakePredictor:
            def __init__(self, *_):
                self.index = 0
            def reset(self):
                self.index = 0
            def predict(self, _):
                probabilities = [(0.40, 0.38, 0.22), (0.8, 0.1, 0.1), (0.1, 0.1, 0.8)][self.index]
                self.index += 1
                direction = Steering.LEFT if self.index < 3 else Steering.RIGHT
                return Prediction(direction, max(probabilities), True, 0.9, probabilities)

        with TemporaryDirectory() as folder:
            for mode in ['raw', 'stable']:
                env = FakeEnv()
                out = Path(folder) / mode
                argv = ['drive_retro.py', '--checkpoint', 'fake.pt', '--controller', mode,
                        '--no-video', '--out', str(out)]
                with patch.object(sys, 'argv', argv), patch.object(driver, 'SteeringPredictor', FakePredictor), \
                     patch.dict(sys.modules, {'stable_retro': SimpleNamespace(make=lambda *a, **k: env)}), \
                     redirect_stdout(io.StringIO()):
                    driver.main()
                report = json.loads((out / 'fake.summary.json').read_text())
                with (out / 'fake.decisions.csv').open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), 3)
                self.assertEqual(rows[0]['raw_action'], 'left')
                self.assertEqual(rows[0]['executed_action'], 'left' if mode == 'raw' else 'straight')
                self.assertAlmostEqual(float(rows[0]['p_straight']), 0.38)
                self.assertEqual(report['controller_interventions'], 0 if mode == 'raw' else 1)
                self.assertEqual(report['executed_action_statistics']['direct_reversals'], 1)
                self.assertTrue(env.closed)
                self.assertEqual(int(env.actions[1][1]), 1 if mode == 'raw' else 0)
                self.assertEqual(int(env.actions[1][0]), 1)  # accelerator retained
                self.assertEqual(int(env.actions[1][3]), 1)  # hop retained
                self.assertEqual(float(rows[0]['confidence']), 0.4 if mode == 'raw' else 0.38)
