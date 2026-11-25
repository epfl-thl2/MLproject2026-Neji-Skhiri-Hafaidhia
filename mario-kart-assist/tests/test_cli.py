from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(all(find_spec(name) for name in ["torch", "cv2", "PIL"]), "ML/live dependencies not installed")
class CliTests(unittest.TestCase):
    def test_calibrate_and_silent_video_metrics(self):
        import cv2
        import numpy as np
        import torch
        from PIL import Image
        from kart_assist.cli import main
        from kart_assist.labels import CLASSES
        from kart_assist.model import SteeringCNN

        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            checkpoint = root / "test.pt"
            torch.save({"format_version": 1, "classes": [label.value for label in CLASSES],
                        "image_width": 32, "image_height": 32,
                        "model_state_dict": SteeringCNN().state_dict()}, checkpoint)
            still = root / "camera.png"
            Image.new("RGB", (64, 48), "red").save(still)
            calibration = root / "screen.json"
            preview = root / "preview.png"
            main(["calibrate", "--image", str(still), "--corners", "0", "0", "1", "0", "1", "1", "0", "1",
                  "--output", str(calibration), "--preview", str(preview)])
            with Image.open(preview) as image:
                self.assertEqual(image.size, (256, 224))
            video = root / "test.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(5):
                    writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            finally:
                writer.release()
            metrics = root / "live.json"
            main(["live", "--checkpoint", str(checkpoint), "--source", str(video),
                  "--device", "cpu", "--silent", "--confidence", "0", "--stable-frames", "1",
                  "--calibration", str(calibration), "--metrics", str(metrics)])
            report = json.loads(metrics.read_text())
            self.assertGreater(report["predictions"], 0)
            self.assertGreater(report["cues"], 0)
            self.assertGreater(report["processing_ms"]["p95"], 0)

    def test_invalid_frequency_has_clean_cli_error(self):
        from kart_assist.cli import main
        from contextlib import redirect_stderr
        error = io.StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit) as caught:
            main(["live", "--checkpoint", "missing.pt", "--source", "0", "--hz", "nan"])
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("frequency must be positive", error.getvalue())
