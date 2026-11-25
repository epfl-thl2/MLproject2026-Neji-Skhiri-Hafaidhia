from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("cv2"), "Live dependencies not installed")
class VideoTests(unittest.TestCase):
    def test_calibration_and_color_order(self):
        import numpy as np
        from kart_assist.video import ScreenRectifier, save_calibration, load_calibration
        corners = [0, 0, 1, 0, 1, 1, 0, 1]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "screen.json"
            save_calibration(path, corners)
            self.assertEqual(load_calibration(path), corners)
            frame = np.zeros((24, 32, 3), dtype=np.uint8)
            frame[:, :, 2] = 255
            result = ScreenRectifier(load_calibration(path))(frame)
            self.assertEqual(result.size, (256, 224))
            self.assertEqual(result.getpixel((128, 112)), (255, 0, 0))
            path.write_text('{"format_version": 1, "corners": null}')
            with self.assertRaises(ValueError):
                load_calibration(path)

    def test_invalid_corners(self):
        from kart_assist.video import ScreenRectifier
        for corners in [[0] * 8, [0, 0, 1, 1, 1, 0, 0, 1], [float("nan")] * 8]:
            with self.assertRaises(ValueError):
                ScreenRectifier(corners)

    def test_disconnected_camera_is_not_silent_eof(self):
        from kart_assist.video import VideoSource
        with patch("kart_assist.video.cv2.VideoCapture") as capture:
            capture.return_value.isOpened.return_value = True
            capture.return_value.get.return_value = 30
            capture.return_value.read.return_value = (False, None)
            with self.assertRaisesRegex(RuntimeError, "stopped delivering"):
                with VideoSource("0") as source:
                    list(source)
            capture.return_value.release.assert_called_once()
