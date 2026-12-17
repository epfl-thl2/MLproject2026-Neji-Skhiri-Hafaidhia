"""Tests for loading and validating training configurations."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kart_assist.config import TrainingConfig


class ConfigTests(unittest.TestCase):
    def test_splits_file_from_toml(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.toml"
            path.write_text('[training]\nsplits_file = "data/splits.csv"\n')
            self.assertEqual(TrainingConfig.from_file(path).splits_file, "data/splits.csv")
            self.assertEqual(TrainingConfig().splits_file, "")

    def test_repository_config_uses_splits_file(self):
        root = Path(__file__).resolve().parent.parent
        config = TrainingConfig.from_file(root / "configs" / "baseline.toml")
        self.assertEqual(config.splits_file, "data/splits.csv")

    def test_weighting_and_shift_validation(self):
        with self.assertRaises(ValueError):
            TrainingConfig(class_weighting="cubic")
        with self.assertRaises(ValueError):
            TrainingConfig(label_shift=-1)
        self.assertEqual(TrainingConfig(class_weighting="sqrt", label_shift=2).label_shift, 2)


if __name__ == "__main__":
    unittest.main()
