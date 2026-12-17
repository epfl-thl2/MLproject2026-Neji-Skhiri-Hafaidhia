"""Command-line interface: `python -m kart_assist inspect | train | evaluate | predict`."""

import argparse
import json
from pathlib import Path

from kart_assist.config import TrainingConfig
from kart_assist.manifest import audit_images, load_samples, summarize


def inspect_data(args):
    """Validate the manifests under --data and print class counts (and image checks)."""
    samples = load_samples(args.data)
    report = summarize(samples)
    if args.check_images:
        report.update(audit_images(samples))
    print(json.dumps(report, indent=2))


def train_model(args):
    """Train a steering CNN and print the best validation metrics."""
    from kart_assist.training import train

    config = TrainingConfig.from_file(args.config) if args.config else TrainingConfig()
    report = train(args.data, args.output, config, args.init)
    print(json.dumps(report["best_validation"], indent=2))
    print(f"Checkpoint: {args.output}")


def evaluate_model(args):
    """Score a checkpoint on races it was not trained on (or on one split of data/splits.csv)."""
    from kart_assist.evaluation import evaluate_checkpoint, write_report

    report = evaluate_checkpoint(args.checkpoint, args.data, args.device,
                                 args.batch_size, args.allow_overlap,
                                 args.split, args.splits_file)
    if args.output:
        write_report(args.output, report)
    print(json.dumps(report, indent=2))


def predict_image(args):
    """Print the predicted steering and its probability for one screenshot."""
    from PIL import Image
    from kart_assist.inference import SteeringPredictor

    predictor = SteeringPredictor(args.checkpoint, args.device)
    with Image.open(args.image) as image:
        prediction = predictor.predict(image)
    print(json.dumps({"steering": prediction.steering.value, "confidence": prediction.confidence}))


def build_parser() -> argparse.ArgumentParser:
    """Command-line arguments of every sub-command."""
    parser = argparse.ArgumentParser(description="Mario Kart Assist: data checks, training, evaluation")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser("inspect", help="Validate and summarize recording manifests")
    inspect.add_argument("--data", type=Path, default=Path("data/raw"))
    inspect.add_argument("--check-images", action="store_true", help="Decode images and find cross-session duplicates")
    inspect.set_defaults(handler=inspect_data)

    training = commands.add_parser("train", help="Train the baseline CNN")
    training.add_argument("--data", type=Path, default=Path("data/raw"))
    training.add_argument("--config", type=Path, help="Optional TOML training configuration")
    training.add_argument("--output", type=Path, default=Path("models/baseline.pt"))
    training.add_argument("--init", type=Path,
                          help="Start from this checkpoint's weights instead of a random model")
    training.set_defaults(handler=train_model)

    evaluation = commands.add_parser("evaluate", help="Evaluate a checkpoint on unseen sessions")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--data", type=Path, required=True)
    evaluation.add_argument("--device", default="auto")
    evaluation.add_argument("--batch-size", type=int, default=64)
    evaluation.add_argument("--output", type=Path, help="Save JSON metrics")
    evaluation.add_argument("--allow-overlap", action="store_true",
                            help="Allow diagnostic evaluation on known sessions or legacy checkpoints")
    evaluation.add_argument("--split", choices=["train", "validation", "test"],
                            help="Only score sessions of this split in the splits file (e.g. test)")
    evaluation.add_argument("--splits-file", type=Path, default=Path("data/splits.csv"))
    evaluation.set_defaults(handler=evaluate_model)

    image = commands.add_parser("predict", help="Predict steering for one clean screenshot")
    image.add_argument("--checkpoint", type=Path, required=True)
    image.add_argument("--image", type=Path, required=True)
    image.add_argument("--device", default="auto")
    image.set_defaults(handler=predict_image)

    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point of `python -m kart_assist` and of the `kart-assist` command."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")
