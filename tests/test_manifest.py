"""Tests for reading recording manifests, shifting labels and splitting by session."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kart_assist.labels import Steering, steering_from_buttons
from kart_assist.manifest import load_samples, split_by_session, summarize


class ManifestTests(unittest.TestCase):
    def test_manifest_and_session_split(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for session in ["a", "b", "c"]:
                directory = root / session
                directory.mkdir()
                (directory / "frame.png").touch()
                (directory / f"{session}_manifest.csv").write_text(
                    "session_id,frame_index,frame_path,steering\n"
                    f"{session},1,frame.png,left\n"
                )
            samples = load_samples(root)
            training, validation = split_by_session(samples, 0.33, 42)
            self.assertEqual(summarize(samples)["class_counts"]["left"], 3)
            self.assertEqual(len(training) + len(validation), 3)
            self.assertFalse({s.session_id for s in training} & {s.session_id for s in validation})
            self.assertEqual((training, validation), split_by_session(samples, 0.33, 42))

    def test_invalid_manifest(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad_manifest.csv"
            path.write_text("session_id,frame_index,frame_path,steering\na,1,missing.png,right\n")
            with self.assertRaisesRegex(ValueError, "Missing screenshot"):
                load_samples(path)

    def test_controller_label_mapping(self):
        self.assertEqual(steering_from_buttons(True, False), Steering.LEFT)
        self.assertEqual(steering_from_buttons(False, True), Steering.RIGHT)
        self.assertEqual(steering_from_buttons(False, False), Steering.STRAIGHT)
        self.assertIsNone(steering_from_buttons(True, True))

    def test_reject_parent_path(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "frames").mkdir()
            (root / "frame.png").touch()
            path = root / "frames" / "bad_manifest.csv"
            path.write_text("session_id,frame_index,frame_path,steering\na,1,../frame.png,left\n")
            with self.assertRaisesRegex(ValueError, "Invalid"):
                load_samples(path)

    def test_image_audit_detects_duplicates_and_corruption(self):
        from PIL import Image
        from kart_assist.manifest import audit_images
        with TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (32, 24)).save(root / "frame.png")
            path = root / "test_manifest.csv"
            path.write_text("session_id,frame_index,frame_path,steering\n"
                            "a,0,frame.png,left\nb,0,frame.png,right\n")
            samples = load_samples(root)
            report = audit_images(samples)
            self.assertEqual(report["image_dimensions"], {"32x24": 2})
            self.assertEqual(len(report["cross_session_duplicate_images"]), 1)
            (root / "frame.png").write_bytes(b"corrupt image")
            with self.assertRaisesRegex(ValueError, "Unreadable screenshot"):
                audit_images(samples)


if __name__ == "__main__":
    unittest.main()
