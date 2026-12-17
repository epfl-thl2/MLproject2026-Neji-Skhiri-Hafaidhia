"""Tests for classification metrics and held-out evaluation."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch"), "ML dependencies not installed")
class EvaluationTests(unittest.TestCase):
    def test_known_confusion_matrix(self):
        from kart_assist.evaluation import classification_metrics
        metrics = classification_metrics([[3, 1, 0], [0, 2, 0], [1, 0, 3]])
        self.assertAlmostEqual(metrics["accuracy"], 0.8)
        self.assertAlmostEqual(metrics["per_class_precision"]["straight"], 2 / 3)
        self.assertEqual(metrics["per_class_recall"]["straight"], 1)
        self.assertEqual(metrics["per_class_f1"]["left"], 0.75)
        self.assertEqual(metrics["support"], {"left": 4, "straight": 2, "right": 4})

    def test_empty_and_absent_classes(self):
        from kart_assist.evaluation import classification_metrics
        with self.assertRaisesRegex(ValueError, "empty"):
            classification_metrics([[0] * 3] * 3)
        metrics = classification_metrics([[2, 0, 0], [0, 0, 0], [0, 0, 0]])
        self.assertEqual(metrics["macro_f1"], 1 / 3)

    def test_baseline_uses_training_majority(self):
        from pathlib import Path
        from kart_assist.evaluation import majority_metrics
        from kart_assist.manifest import FrameSample
        from kart_assist.labels import Steering
        train = [FrameSample("train", 0, Path("unused"), Steering.LEFT)]
        test = [FrameSample("test", 0, Path("unused"), Steering.RIGHT)]
        report = majority_metrics(train, test)
        self.assertEqual(report["predicted_class"], "left")
        self.assertEqual(report["accuracy"], 0)
