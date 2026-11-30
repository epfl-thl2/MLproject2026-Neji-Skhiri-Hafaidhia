import argparse
import json
import math
from pathlib import Path
import time

from kart_assist.config import TrainingConfig
from kart_assist.manifest import audit_images, load_samples, summarize


def inspect_data(args):
    samples = load_samples(args.data)
    report = summarize(samples)
    if args.check_images:
        report.update(audit_images(samples))
    print(json.dumps(report, indent=2))


def train_model(args):
    from kart_assist.training import train

    config = TrainingConfig.from_file(args.config) if args.config else TrainingConfig()
    report = train(args.data, args.output, config, args.init)
    print(json.dumps(report["best_validation"], indent=2))
    print(f"Checkpoint: {args.output}")


def evaluate_model(args):
    from kart_assist.evaluation import evaluate_checkpoint, write_report

    report = evaluate_checkpoint(args.checkpoint, args.data, args.device,
                                 args.batch_size, args.allow_overlap,
                                 args.split, args.splits_file)
    if args.output:
        write_report(args.output, report)
    print(json.dumps(report, indent=2))


def predict_image(args):
    from PIL import Image
    from kart_assist.inference import SteeringPredictor

    predictor = SteeringPredictor(args.checkpoint, args.device)
    with Image.open(args.image) as image:
        prediction = predictor.predict(image)
    print(json.dumps({"steering": prediction.steering.value, "confidence": prediction.confidence}))


def calibrate_screen(args):
    import cv2
    from kart_assist.video import ScreenRectifier, save_calibration

    frame = cv2.imread(str(args.image))
    if frame is None:
        raise ValueError(f"Cannot read calibration image: {args.image}")
    preview = ScreenRectifier(args.corners)(frame)
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        preview.save(args.preview)
    save_calibration(args.output, args.corners)
    print(f"Calibration: {args.output}")


def run_live(args):
    from kart_assist.audio import CuePolicy, TonePlayer, WavCuePlayer
    from kart_assist.inference import SteeringPredictor
    from kart_assist.video import ScreenRectifier, VideoSource, load_calibration

    from kart_assist.telemetry import LiveTelemetry

    if not math.isfinite(args.hz) or args.hz <= 0:
        raise ValueError("Prediction frequency must be positive.")
    predictor = SteeringPredictor(args.checkpoint, args.device)
    corners = load_calibration(args.calibration) if args.calibration else args.corners
    rectify = ScreenRectifier(corners)
    policy = CuePolicy(threshold=args.confidence, min_interval=args.min_interval,
                       repeat_interval=args.repeat_interval, stable_frames=args.stable_frames)
    telemetry = LiveTelemetry()
    player = None
    if not args.silent:
        player = WavCuePlayer(args.audio_dir) if args.audio_dir else TonePlayer()

    try:
        next_prediction = 0.0
        with VideoSource(args.source) as source:
            for frame in source:
                now = time.monotonic()
                if now < next_prediction:
                    continue
                next_prediction = now + 1 / args.hz
                started = time.monotonic()
                prediction = predictor.predict(rectify(frame))
                cue = policy.update(prediction, time.monotonic())
                if cue is not None:
                    print(f"{cue.value}: {prediction.confidence:.2f}", flush=True)
                    if player is not None:
                        player.play(cue)
                telemetry.record(time.monotonic() - started, cue is not None)
    except KeyboardInterrupt:
        pass
    finally:
        if player is not None:
            player.close()
        if args.metrics:
            from kart_assist.evaluation import write_report
            write_report(args.metrics, telemetry.report())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mario Kart audio steering assistant")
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

    calibration = commands.add_parser("calibrate", help="Save TV corners and optionally preview rectification")
    calibration.add_argument("--image", type=Path, required=True, help="Still image from the actual camera")
    calibration.add_argument("--corners", type=float, nargs=8, required=True, metavar="N",
                             help="Normalized TV corners: TLx TLy TRx TRy BRx BRy BLx BLy")
    calibration.add_argument("--output", type=Path, required=True)
    calibration.add_argument("--preview", type=Path, help="Save rectified preview image")
    calibration.set_defaults(handler=calibrate_screen)

    live = commands.add_parser("live", help="Produce audio cues from a camera or video")
    live.add_argument("--checkpoint", type=Path, required=True)
    live.add_argument("--source", required=True, help="Camera index, video file or stream URL")
    live.add_argument("--device", default="auto")
    live.add_argument("--hz", type=float, default=10.0)
    live.add_argument("--confidence", type=float, default=0.65)
    live.add_argument("--stable-frames", type=int, default=2, help="Consecutive confident predictions before a cue")
    live.add_argument("--min-interval", type=float, default=0.25)
    live.add_argument("--repeat-interval", type=float, default=1.0)
    live.add_argument("--metrics", type=Path, help="Write processing latency and cue counts on exit")
    screen = live.add_mutually_exclusive_group()
    screen.add_argument("--calibration", type=Path, help="Saved TV screen calibration JSON")
    screen.add_argument("--corners", type=float, nargs=8, metavar="N",
                      help="Normalized TV corners: TLx TLy TRx TRy BRx BRy BLx BLy")
    audio = live.add_mutually_exclusive_group()
    audio.add_argument("--audio-dir", type=Path, help="Directory containing three spoken WAV cues")
    audio.add_argument("--silent", action="store_true", help="Print cues without playing audio")
    live.set_defaults(handler=run_live)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")
