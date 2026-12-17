"""Let a trained model drive Super Mario Kart in stable-retro and measure how it does.

Run in the project environment (Linux, WSL or macOS), from the repository root:
    python scripts/drive_retro.py --checkpoint models/sqrt_shift0.pt
    python scripts/drive_retro.py --checkpoint models/sqrt_shift0.pt --live      # also watch it live

The model sees the same frames as in the Mesen recordings (colours converted the
way Mesen does), makes one decision every 6 frames (0.1 s), and always holds
accelerate. The race runs until 5 laps are done or the time limit is reached.

With --delay D, each decision reaches the kart D seconds after it is made, as for a
player who hears the advice and reacts (0.3 s is a quick reaction).

Outputs, in runs/drive/<controller>/ (or <controller>_delay<D>s/) by default:
    <model>.mp4            video with the decision and confidence on each frame
    <model>.summary.json   lap times, progress, time off the road, wall contacts
    <model>.decisions.csv  every decision with its confidence and game state
"""

import argparse
from collections import deque
import csv
from dataclasses import asdict
import math
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from kart_assist.inference import SteeringPredictor  # noqa: E402
from kart_assist.control import ControlConfig, SteeringController, action_statistics  # noqa: E402
from kart_assist.labels import CLASS_TO_INDEX  # noqa: E402

GAME = "SuperMarioKart-Snes"
FPS = 60.0988                      # SNES NTSC frame rate
LAPS = 5
ROAD = {0x40, 0x1E, 0x46, 0x16, 0x10, 0x14, 0x1A}   # road, start line, dirt road, boost, jump, ? box, coin
WALL = {0x80, 0x82, 0x84}


def mesen_colours(frame: np.ndarray) -> np.ndarray:
    """Expand SNES colours like Mesen does ((c << 3) | (c >> 2)); stable-retro uses c << 3."""
    return frame + (frame >> 5)


def progress(info: dict) -> int:
    """Checkpoints passed since the start line (30 per lap on Mario Circuit 1)."""
    return info["current_checkpoint"] + (info["lap"] - 128) * info["lapsize"]


def overlay(frame: np.ndarray, label: str, confidence: float, lap: int, seconds: float, off_road: bool,
            hop: bool = False, raw_label: str | None = None, applied: str | None = None) -> np.ndarray:
    image = Image.fromarray(frame).resize((512, 448), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    arrow = {"left": "<<< LEFT", "straight": "STRAIGHT", "right": "RIGHT >>>"}[label]
    draw.rectangle((0, 400, 512, 448), fill=(0, 0, 0))
    text = f"{arrow}  p(exec)={confidence:.2f}"
    text += f" raw={raw_label}" if raw_label else ""
    text += "   + HOP (R)" if hop else ""
    text += f"   applied: {applied}" if applied else ""
    draw.text((10, 406), text, fill=(255, 255, 0))
    draw.text((10, 426), f"lap {max(lap, 0) + 1}/{LAPS}   {seconds:6.1f} s"
              + ("   OFF ROAD" if off_road else ""), fill=(255, 120, 120) if off_road else (255, 255, 255))
    return np.asarray(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Let a model drive in stable-retro")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--state", default="MarioCircuit_M", help="Start state of the integration")
    parser.add_argument("--max-seconds", type=float, default=240.0)
    parser.add_argument("--out", type=Path, help="Output directory; default runs/drive/<controller>")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--live", action="store_true", help="Show a game window at normal speed")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Seconds between a decision and its effect on the kart (simulated "
                             "reaction time of a player following the advice); default 0")
    parser.add_argument("--controller", choices=["raw", "stable"], default="raw",
                        help="raw preserves argmax control; stable enables experimental hysteresis")
    parser.add_argument("--enter-margin", type=float, default=0.12)
    parser.add_argument("--exit-margin", type=float, default=0.03)
    parser.add_argument("--reversal-margin", type=float, default=0.15)
    parser.add_argument("--smoothing-seconds", type=float, default=0.0,
                        help="EMA time constant, zero disables smoothing")
    parser.add_argument("--reset-gap-seconds", type=float, default=0.5)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("--max-seconds must be finite and positive")
    if not math.isfinite(args.delay) or not 0 <= args.delay <= 5:
        parser.error("--delay must be between 0 and 5 seconds")
    try:
        control_config = ControlConfig(args.enter_margin, args.exit_margin, args.reversal_margin,
                                       args.smoothing_seconds, args.reset_gap_seconds)
    except ValueError as exc:
        parser.error(str(exc))
    controller = SteeringController(control_config) if args.controller == "stable" else None
    folder = args.controller + (f"_delay{args.delay:g}s" if args.delay > 0 else "")
    args.out = args.out or REPO_ROOT / "runs" / "drive" / folder
    delay_frames = round(args.delay * FPS)
    import stable_retro

    predictor = SteeringPredictor(args.checkpoint, args.device)
    env = stable_retro.make(GAME, state=args.state, render_mode="human" if args.live else None)
    buttons = env.buttons
    name = args.checkpoint.stem
    args.out.mkdir(parents=True, exist_ok=True)

    writer = None
    if not args.no_video:
        import imageio.v2 as imageio
        writer = imageio.get_writer(args.out / f"{name}.mp4", fps=30, macro_block_size=1)

    obs, info = env.reset()
    obs, _, _, _, info = env.step(np.zeros(len(buttons), dtype=np.int8))
    predictor.reset()
    label, confidence, hop = "straight", 1.0, False
    raw_label = label
    action = np.zeros(len(buttons), dtype=np.int8)
    # Decisions reach the kart delay_frames later. Until the first one arrives,
    # the kart just accelerates straight ahead.
    applied = np.zeros(len(buttons), dtype=np.int8)
    applied[buttons.index("B")] = 1
    applied_label = "straight"
    pending = deque()
    frames = 0
    lap_times = []
    surface_frames = {"road": 0, "off_road": 0, "wall": 0}
    wall_contacts = 0
    was_on_wall = False
    best_progress = progress(info)
    decisions = []
    started = time.time()
    max_frames = int(args.max_seconds * FPS)

    while frames < max_frames:
        if frames % 6 == 0:
            prediction = predictor.predict(Image.fromarray(mesen_colours(obs)))
            probabilities = prediction.probabilities
            if probabilities is None:
                raise ValueError("Driving logs require all three prediction probabilities.")
            raw_label = prediction.steering.value
            executed = (controller.update(probabilities, frames / FPS) if controller is not None
                        else prediction.steering)
            label = executed.value
            confidence = probabilities[CLASS_TO_INDEX[executed]]
            hop = bool(prediction.hop)   # always False for steering-only models
            action[:] = 0
            action[buttons.index("B")] = 1
            if label != "straight":
                action[buttons.index(label.upper())] = 1
            if hop:
                action[buttons.index("R")] = 1
            pending.append((frames + delay_frames, action.copy(), label))
            filtered = controller.probabilities if controller is not None else probabilities
            decisions.append({
                "frame": frames, "time_s": frames / FPS,
                "p_left": probabilities[0], "p_straight": probabilities[1], "p_right": probabilities[2],
                "filtered_p_left": filtered[0], "filtered_p_straight": filtered[1],
                "filtered_p_right": filtered[2],
                "raw_action": raw_label, "executed_action": label, "action": label,
                "confidence": confidence, "raw_confidence": prediction.confidence,
                "hop": int(hop), "surface": info["surface"], "progress": progress(info),
            })

        while pending and pending[0][0] <= frames:   # decisions whose delay has passed
            _, applied, applied_label = pending.popleft()

        if args.live:   # keep the window at normal game speed
            time.sleep(max(0.0, started + frames / FPS - time.time()))
        obs, _, _, _, info = env.step(applied)   # the integration's own "done" is ignored
        frames += 1

        lap = info["lap"] - 128
        if lap > len(lap_times):   # crossed the line: race time counts from the green light
            lap_times.append(round(frames / FPS - sum(lap_times), 2))
        surface = info["surface"]
        kind = "wall" if surface in WALL else "road" if surface in ROAD else "off_road"
        surface_frames[kind] += 1
        wall_contacts += kind == "wall" and not was_on_wall
        was_on_wall = kind == "wall"
        best_progress = max(best_progress, progress(info))

        if writer is not None and frames % 2 == 0:
            writer.append_data(overlay(mesen_colours(obs), label, confidence, lap,
                                       frames / FPS, kind != "road", hop, raw_label,
                                       applied_label if delay_frames else None))
        if lap >= LAPS:
            break

    env.close()
    if writer is not None:
        writer.close()

    total = sum(surface_frames.values()) or 1
    finished = len(lap_times) >= LAPS
    summary = {
        "checkpoint": str(args.checkpoint),
        "controller": args.controller,
        "controller_config": asdict(control_config) if controller is not None else None,
        "max_seconds": args.max_seconds,
        "delay_seconds": args.delay,
        "raw_action_statistics": action_statistics([d["raw_action"] for d in decisions]),
        "executed_action_statistics": action_statistics([d["executed_action"] for d in decisions]),
        "controller_interventions": sum(d["raw_action"] != d["executed_action"] for d in decisions),
        "state": args.state,
        "finished": finished,
        "race_time_s": round(sum(lap_times), 2) if finished else None,
        "lap_times_s": lap_times,
        "progress_checkpoints": best_progress,
        "progress_share": round(best_progress / (LAPS * info["lapsize"]), 3),
        "time_on_road_share": round(surface_frames["road"] / total, 3),
        "time_off_road_share": round(surface_frames["off_road"] / total, 3),
        "time_on_wall_share": round(surface_frames["wall"] / total, 3),
        "wall_contacts": wall_contacts,
        "seconds_driven": round(frames / FPS, 1),
        "decisions": {k: sum(1 for d in decisions if d["executed_action"] == k) for k in ("left", "straight", "right")},
        "hop_decisions": sum(1 for d in decisions if d["hop"]),
    }
    (args.out / f"{name}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.out / f"{name}.decisions.csv").open("w", encoding="utf-8", newline="") as file:
        fields = ["frame", "time_s", "p_left", "p_straight", "p_right", "filtered_p_left",
                  "filtered_p_straight", "filtered_p_right", "raw_action", "executed_action",
                  "action", "confidence", "raw_confidence", "hop", "surface", "progress"]
        out = csv.DictWriter(file, fieldnames=fields)
        out.writeheader()
        out.writerows(decisions)

    print(json.dumps(summary, indent=2))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
