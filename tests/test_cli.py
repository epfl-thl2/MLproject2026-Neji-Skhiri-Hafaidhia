"""Tests for the command-line interface."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(all(find_spec(name) for name in ["torch", "PIL"]), "torch and Pillow needed")
class CliTests(unittest.TestCase):
    def test_predict_one_screenshot(self):
        import torch
        from PIL import Image
        from kart_assist.cli import main
        from kart_assist.labels import CLASSES
        from kart_assist.model import SteeringCNN

        with TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "test.pt"
            torch.save({"format_version": 1, "classes": [label.value for label in CLASSES],
                        "image_width": 32, "image_height": 32,
                        "model_state_dict": SteeringCNN().state_dict()}, checkpoint)
            image = root / "frame.png"
            Image.new("RGB", (256, 224), "gray").save(image)
            output = io.StringIO()
            with redirect_stdout(output):
                main(["predict", "--checkpoint", str(checkpoint), "--image", str(image), "--device", "cpu"])
            result = json.loads(output.getvalue())
            self.assertIn(result["steering"], [label.value for label in CLASSES])
            self.assertTrue(0 <= result["confidence"] <= 1)

    def test_missing_checkpoint_has_clean_cli_error(self):
        from kart_assist.cli import main
        error = io.StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit) as caught:
            main(["predict", "--checkpoint", "missing.pt", "--image", "missing.png", "--device", "cpu"])
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("Error:", error.getvalue())
