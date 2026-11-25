"""Read webcam, phone-stream or video frames and rectify a fixed TV screen."""

from pathlib import Path
import time
import json
import math

import cv2
import numpy as np
from PIL import Image


class VideoSource:
    def __init__(self, source: str) -> None:
        self.source = int(source) if source.isdecimal() else source
        self.capture = cv2.VideoCapture(self.source)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(f"Unable to open video source: {source}")
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.is_file = isinstance(self.source, str) and Path(self.source).is_file()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.capture.release()

    def __iter__(self):
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        frame_interval = 1 / fps if self.is_file and math.isfinite(fps) and fps > 0 else 0
        start_time = time.monotonic()
        frame_index = 0
        while True:
            success, frame = self.capture.read()
            if not success:
                if not self.is_file:
                    raise RuntimeError("Video source stopped delivering frames.")
                return
            if frame_interval:
                delay = start_time + frame_index * frame_interval - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            yield frame
            frame_index += 1


class ScreenRectifier:
    """Use four manually calibrated, normalized TV corners (TL, TR, BR, BL)."""

    def __init__(self, corners: list[float] | None = None) -> None:
        self.corners = None
        if corners is not None:
            if len(corners) != 8 or not all(0 <= value <= 1 for value in corners):
                raise ValueError("Corners must be eight normalized coordinates in [0, 1].")
            self.corners = np.array(corners, dtype=np.float32).reshape(4, 2)
            if not cv2.isContourConvex(self.corners) or cv2.contourArea(self.corners) < 0.01:
                raise ValueError("TV corners must form a non-degenerate quadrilateral.")

    def __call__(self, frame: np.ndarray) -> Image.Image:
        if self.corners is not None:
            height, width = frame.shape[:2]
            source = self.corners * np.array([width - 1, height - 1], dtype=np.float32)
            target = np.array([[0, 0], [255, 0], [255, 223], [0, 223]], dtype=np.float32)
            transform = cv2.getPerspectiveTransform(source, target)
            frame = cv2.warpPerspective(frame, transform, (256, 224))
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))



def save_calibration(path: Path, corners: list[float]) -> None:
    ScreenRectifier(corners)  # validate before saving
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format_version": 1, "corners": corners}, indent=2) + "\n",
                    encoding="utf-8")


def load_calibration(path: Path) -> list[float]:
    calibration = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(calibration, dict) or calibration.get("format_version") != 1:
        raise ValueError("Unsupported calibration format.")
    corners = calibration.get("corners")
    if not isinstance(corners, list) or not all(isinstance(v, (int, float)) for v in corners):
        raise ValueError("Calibration must contain a list of normalized corners.")
    ScreenRectifier(corners)
    return corners
