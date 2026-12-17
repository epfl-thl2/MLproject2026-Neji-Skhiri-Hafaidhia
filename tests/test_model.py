"""Tests for the steering CNN, checkpoints and the predictor."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(all(find_spec(name) for name in ["torch", "numpy", "PIL"]), "ML dependencies not installed")
class ModelTests(unittest.TestCase):
    def test_training_and_prediction_smoke(self):
        import torch
        from PIL import Image
        from kart_assist.config import TrainingConfig
        from kart_assist.inference import SteeringPredictor
        from kart_assist.labels import CLASSES
        from kart_assist.model import SteeringCNN
        from kart_assist.training import train

        self.assertEqual(tuple(SteeringCNN()(torch.zeros(2, 3, 32, 32)).shape), (2, 3))
        self.assertEqual(tuple(SteeringCNN(3)(torch.zeros(2, 9, 32, 32)).shape), (2, 3))
        # Synthetic solid images exercise the plumbing without requiring game data.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for session in ["a", "b"]:
                rows = ["session_id,frame_index,frame_path,steering"]
                for index, label in enumerate(CLASSES):
                    filename = f"{session}_{index}.png"
                    Image.new("RGB", (32, 32), (index * 100, 0, 0)).save(root / filename)
                    rows.append(f"{session},{index},{filename},{label.value}")
                (root / f"{session}_manifest.csv").write_text("\n".join(rows) + "\n")
            checkpoint = root / "smoke.pt"
            config = TrainingConfig(image_width=32, image_height=32, batch_size=3, epochs=1, device="cpu")
            report = train(root, checkpoint, config)
            self.assertTrue(checkpoint.is_file())
            self.assertIn("macro_f1", report["best_validation"])
            from kart_assist.evaluation import evaluate_checkpoint
            self.assertIn("majority_baseline", report)
            with self.assertRaisesRegex(ValueError, "already used"):
                evaluate_checkpoint(checkpoint, root, "cpu")
            diagnostic = evaluate_checkpoint(checkpoint, root, "cpu", allow_overlap=True)
            self.assertFalse(diagnostic["held_out"])
            unseen = root / "unseen"
            unseen.mkdir()
            Image.new("RGB", (32, 32)).save(unseen / "frame.png")
            (unseen / "test_manifest.csv").write_text(
                "session_id,frame_index,frame_path,steering\ntest,0,frame.png,left\n"
            )
            held_out = evaluate_checkpoint(checkpoint, unseen, "cpu")
            self.assertTrue(held_out["held_out"])
            self.assertEqual(held_out["metrics"], held_out["per_session"]["test"])
            self.assertEqual(held_out["majority_baseline"]["predicted_class"], "left")
            predictor = SteeringPredictor(checkpoint, "cpu")
            prediction = predictor.predict(Image.new("RGB", (32, 32)))
            self.assertIsNotNone(prediction.probabilities)
            self.assertEqual(len(prediction.probabilities), 3)
            self.assertAlmostEqual(sum(prediction.probabilities), 1, places=5)
            self.assertAlmostEqual(max(prediction.probabilities), prediction.confidence)
            self.assertIn(prediction.steering, CLASSES)
            self.assertGreaterEqual(prediction.confidence, 0)
            self.assertLessEqual(prediction.confidence, 1)


if __name__ == "__main__":
    unittest.main()
