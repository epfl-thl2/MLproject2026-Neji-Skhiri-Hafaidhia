"""Tests for the fixed train / validation / test assignment of sessions."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from kart_assist.config import TrainingConfig
from kart_assist.evaluation import evaluate_checkpoint
from kart_assist.labels import Steering
from kart_assist.manifest import FrameSample, load_samples, shift_labels
from kart_assist.training import class_weights
from kart_assist.splits import CYCLE, SplitEntry, add_sessions, partition, read_splits, write_splits
from kart_assist.training import train
from collections import Counter


def make_sessions(root: Path, names: list[str], buttons: bool = False) -> None:
    rng = np.random.default_rng(0)
    for name in names:
        folder = root / name
        folder.mkdir(parents=True)
        lines = ["session_id,frame_index,frame_path,steering" + (",pressed_buttons" if buttons else "")]
        for i, label in enumerate(["left", "straight", "right"] * 2):
            Image.fromarray(rng.integers(0, 255, (224, 256, 3), dtype=np.uint8)).save(folder / f"{i}.png")
            pressed = "b|" + ("r|" if i % 2 else "") + ("" if label == "straight" else label)
            lines.append(f"{name},{i},{i}.png,{label}" + (f",{pressed}" if buttons else ""))
        (folder / f"{name}_manifest.csv").write_text("\n".join(lines) + "\n")


class SplitTests(unittest.TestCase):
    def test_cycle_per_driver_and_style(self):
        entries = {}
        add_sessions(entries, {f"ann_{i:03d}": "clean" for i in range(1, 8)})
        add_sessions(entries, {"ann_100": "messy", "bob_001": "clean"})
        self.assertEqual([entries[f"ann_{i:03d}"].split for i in range(1, 8)], list(CYCLE) + ["train"])
        self.assertEqual(entries["ann_100"].split, CYCLE[0])   # first messy race of ann
        self.assertEqual(entries["bob_001"].split, CYCLE[0])   # first race of bob
        self.assertEqual(entries["bob_001"].driver, "bob")

    def test_existing_sessions_never_move(self):
        entries = {}
        add_sessions(entries, {f"ann_{i:03d}": "clean" for i in range(1, 5)})
        before = dict(entries)
        add_sessions(entries, {f"ann_{i:03d}": "clean" for i in range(1, 9)})
        for session_id, entry in before.items():
            self.assertEqual(entries[session_id], entry)

    def test_file_round_trip_and_unknown_sessions(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "splits.csv"
            entries = {}
            add_sessions(entries, {"a_001": "clean", "a_002": "messy"})
            write_splits(path, entries)
            self.assertEqual(read_splits(path), entries)

            data = Path(folder) / "data"
            make_sessions(data, ["a_001", "a_003"])
            with self.assertRaisesRegex(ValueError, "a_003"):
                partition(load_samples(data), entries)

    def test_training_uses_splits_and_excludes_test(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            names = [f"ann_{i:03d}" for i in range(1, 5)] + ["ann_901"]
            make_sessions(root / "data", names)
            entries = {}
            add_sessions(entries, {name: "clean" for name in names[:4]})   # train, validation, train, test
            add_sessions(entries, {"ann_901": "messy"})                     # train
            splits = root / "splits.csv"
            write_splits(splits, entries)

            config = TrainingConfig(epochs=1, batch_size=8, splits_file=str(splits))
            report = train(root / "data", root / "m.pt", config)
            self.assertEqual(report["validation_sessions"], ["ann_002"])
            self.assertEqual(report["test_sessions_excluded"], ["ann_004"])
            self.assertNotIn("ann_004", report["training_sessions"])
            self.assertIn("clean", report["validation_by_style"])

            result = evaluate_checkpoint(root / "m.pt", root / "data", "cpu",
                                         split="test", splits_file=splits)
            self.assertEqual(result["sessions"], ["ann_004"])
            self.assertTrue(result["held_out"])
            self.assertIn("clean", result["per_style"])

    def test_warm_start_and_leakage_guard(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            names = [f"ann_{i:03d}" for i in range(1, 5)]
            make_sessions(root / "data", names)
            entries = {}
            add_sessions(entries, {name: "clean" for name in names})   # train, validation, train, test
            splits = root / "splits.csv"
            write_splits(splits, entries)
            config = TrainingConfig(epochs=1, batch_size=8, splits_file=str(splits))
            train(root / "data", root / "v1.pt", config)

            report = train(root / "data", root / "v2.pt", config, init=root / "v1.pt")
            self.assertEqual(report["initialized_from"], str(root / "v1.pt"))
            result = evaluate_checkpoint(root / "v2.pt", root / "data", "cpu",
                                         split="test", splits_file=splits)
            self.assertTrue(result["held_out"])

            with self.assertRaisesRegex(ValueError, "must differ"):
                train(root / "data", root / "v2.pt", config, init=root / "v2.pt")

            # A model that trained on ann_004 must not seed a run where ann_004 is a test race.
            leaky = dict(entries)
            leaky["ann_004"] = SplitEntry("ann_004", "train", "ann", "clean")
            leaky_splits = root / "leaky.csv"
            write_splits(leaky_splits, leaky)
            train(root / "data", root / "leaky.pt",
                  TrainingConfig(epochs=1, batch_size=8, splits_file=str(leaky_splits)))
            with self.assertRaisesRegex(ValueError, "ann_004"):
                train(root / "data", root / "v3.pt", config, init=root / "leaky.pt")


class LabelShiftAndWeightTests(unittest.TestCase):
    def test_shift_uses_future_label_and_drops_the_end(self):
        L, S, R = Steering.LEFT, Steering.STRAIGHT, Steering.RIGHT
        frames = [FrameSample("a", 6 * i, Path(f"{i}.png"), label)
                  for i, label in enumerate([S, S, L, L, R], start=1)]
        frames.append(FrameSample("a", 60, Path("gap.png"), S))   # after a gap: no future label
        shifted = shift_labels(frames, 2)
        self.assertEqual([(s.frame_index, s.steering) for s in shifted],
                         [(6, L), (12, L), (18, R)])
        self.assertEqual(shift_labels(frames, 0), frames)

    def test_weighting_modes(self):
        counts = Counter({Steering.LEFT: 30, Steering.STRAIGHT: 60, Steering.RIGHT: 10})
        inverse = class_weights(counts, 100, "inverse")
        gentle = class_weights(counts, 100, "sqrt")
        self.assertAlmostEqual(inverse[2] / inverse[1], 6.0)
        self.assertAlmostEqual(gentle[2] / gentle[1], 6.0 ** 0.5)
        self.assertEqual(class_weights(counts, 100, "none"), [1.0, 1.0, 1.0])

    def test_training_and_evaluation_share_the_shift(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            names = [f"ann_{i:03d}" for i in range(1, 5)]
            make_sessions(root / "data", names)
            entries = {}
            add_sessions(entries, {name: "clean" for name in names})
            splits = root / "splits.csv"
            write_splits(splits, entries)
            config = TrainingConfig(epochs=1, batch_size=8, splits_file=str(splits),
                                    class_weighting="sqrt", label_shift=1)
            report = train(root / "data", root / "m.pt", config)
            self.assertEqual(report["training"]["frames"], 2 * 5)   # 6 frames per race, last one dropped
            result = evaluate_checkpoint(root / "m.pt", root / "data", "cpu",
                                         split="test", splits_file=splits)
            self.assertEqual(result["data"]["frames"], 5)


class FrameStackTests(unittest.TestCase):
    def test_histories_are_consecutive_and_padded(self):
        from kart_assist.dataset import frame_histories
        L = Steering.LEFT
        samples = [FrameSample("a", 6 * i, Path(f"{i}.png"), L) for i in (1, 2, 3, 5)]   # frame 24 missing
        histories = frame_histories(samples, 3)
        self.assertEqual(histories[0], [Path("1.png")] * 3)                       # race start: padded
        self.assertEqual(histories[2], [Path("1.png"), Path("2.png"), Path("3.png")])
        self.assertEqual(histories[3], [Path("5.png")] * 3)                       # after a gap: padded

    def test_stacked_training_prediction_and_evaluation(self):
        from kart_assist.inference import SteeringPredictor
        with TemporaryDirectory() as folder:
            root = Path(folder)
            names = [f"ann_{i:03d}" for i in range(1, 5)]
            make_sessions(root / "data", names)
            entries = {}
            add_sessions(entries, {name: "clean" for name in names})
            splits = root / "splits.csv"
            write_splits(splits, entries)
            config = TrainingConfig(epochs=1, batch_size=8, splits_file=str(splits), frame_stack=3)
            train(root / "data", root / "m.pt", config)

            predictor = SteeringPredictor(root / "m.pt", "cpu")
            self.assertEqual(predictor.frames, 3)
            image = Image.open(root / "data" / "ann_001" / "0.png")
            first = predictor.predict(image)          # padded history
            for _ in range(4):
                predictor.predict(image)              # full history of identical frames
            self.assertAlmostEqual(first.confidence, predictor.predict(image).confidence, places=5)
            result = evaluate_checkpoint(root / "m.pt", root / "data", "cpu",
                                         split="test", splits_file=splits)
            self.assertEqual(result["data"]["frames"], 6)

            with self.assertRaisesRegex(ValueError, "frame_stack"):
                train(root / "data", root / "m2.pt", TrainingConfig(epochs=1, batch_size=8,
                      splits_file=str(splits)), init=root / "m.pt")


class HopTests(unittest.TestCase):
    def test_hop_label_from_buttons_and_shift(self):
        with TemporaryDirectory() as folder:
            make_sessions(Path(folder), ["a_001"], buttons=True)
            samples = sorted(load_samples(Path(folder)), key=lambda s: s.frame_index)
            self.assertEqual([s.hop for s in samples], [False, True, False, True, False, True])
            self.assertEqual([s.hop for s in shift_labels(samples, 1)], [True, False, True, False, True])
            make_sessions(Path(folder), ["b_001"])
            self.assertIsNone(load_samples(Path(folder) / "b_001")[0].hop)

    def test_hop_model_trains_predicts_and_warm_starts(self):
        from kart_assist.inference import SteeringPredictor
        from kart_assist.model import SteeringCNN
        import torch
        model = SteeringCNN(2, hop=True)
        steering, hop = model.forward_all(torch.zeros(2, 6, 64, 64))
        self.assertEqual((tuple(steering.shape), tuple(hop.shape)), ((2, 3), (2,)))
        self.assertEqual(tuple(model(torch.zeros(2, 6, 64, 64)).shape), (2, 3))

        with TemporaryDirectory() as folder:
            root = Path(folder)
            names = [f"ann_{i:03d}" for i in range(1, 5)]
            make_sessions(root / "data", names, buttons=True)
            entries = {}
            add_sessions(entries, {name: "clean" for name in names})
            splits = root / "splits.csv"
            write_splits(splits, entries)
            plain = TrainingConfig(epochs=1, batch_size=8, splits_file=str(splits), frame_stack=2)
            train(root / "data", root / "plain.pt", plain)
            hop_config = TrainingConfig(epochs=1, batch_size=8, splits_file=str(splits),
                                        frame_stack=2, predict_hop=True)
            report = train(root / "data", root / "hop.pt", hop_config, init=root / "plain.pt")
            self.assertIn("hop", report["best_validation"])
            prediction = SteeringPredictor(root / "hop.pt", "cpu").predict(
                Image.open(root / "data" / "ann_001" / "0.png"))
            self.assertIsInstance(prediction.hop, bool)
            result = evaluate_checkpoint(root / "hop.pt", root / "data", "cpu",
                                         split="test", splits_file=splits)
            self.assertIn("hop", result["metrics"])
            with self.assertRaisesRegex(ValueError, "pressed_buttons"):
                make_sessions(root / "nobuttons", names)
                train(root / "nobuttons", root / "x.pt", hop_config)


if __name__ == "__main__":
    unittest.main()
