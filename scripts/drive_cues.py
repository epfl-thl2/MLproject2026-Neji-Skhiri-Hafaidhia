"""Driving test for a cue model: the model speaks, a simulated player drives.

Runs one race in CueEnv with a checkpoint from `train_rl.py --cues` (or any driving
checkpoint, which then cues what it would do). The simulated player reacts to each
cue after --delay seconds and holds the direction (slight / normal / hard), exactly
as in training. Outputs, in runs/drive/cues/ by default:

    <model>.summary.json   progress, race time, off-road share, wall hits, number of cues
    <model>.cues.csv       every cue: time, cue, what the player was doing
    <model>.mp4            video with the cue and the player's action on screen, and the
                           cues as sound (spoken with --speech, otherwise tones; headphones:
                           left cues in the left ear, right cues in the right ear)

Usage (Linux, WSL or macOS, from the repository root):
    python scripts/drive_cues.py --checkpoint models/cues075_gp.pt
    python scripts/drive_cues.py --checkpoint models/cues075_gp.pt --speech --state MarioCircuit_M_50cc
    python scripts/drive_cues.py --checkpoint models/tone05.pt --seed 3 --delay-jitter 0.1
    python scripts/drive_cues.py --checkpoint models/stack2_all.pt --delay 0   # baseline

Speech needs espeak-ng or --audio-dir with slight_left.wav, left.wav, hard_left.wav
(and the same for right). Video needs ffmpeg. Tone models get a tone soundtrack.
"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import wave

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import torch  # noqa: E402

from advice_video import RATE, TONES, graded_tone, spoken_cues  # noqa: E402
from kart_assist.cues import DIRECTIONS, CueConfig, CueEnv, cue_parts, load_cue_policy  # noqa: E402
from kart_assist.labels import Steering  # noqa: E402
from kart_assist.rl import FPS_EMULATOR, RewardConfig, mesen_colours  # noqa: E402

VIDEO_FPS = 30   # every second emulated frame
TONE_SOUND = {"left": (400, 0), "right": (800, 1)}   # tone mode: (Hz, ear: 0 left, 1 right)


def overlay(frame, cue_text, player, seconds, progress, cues):
    image = Image.fromarray(mesen_colours(frame)).resize((512, 448), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 400, 512, 448), fill=(0, 0, 0))
    draw.text((10, 406), f"CUE: {cue_text.upper()}" if cue_text else "CUE: -",
              fill=(255, 255, 0) if cue_text else (120, 120, 120))
    draw.text((260, 406), f"player: {player}", fill=(255, 255, 255))
    draw.text((10, 426), f"{seconds:6.1f} s   progress {progress}/150   cues {cues}", fill=(200, 200, 200))
    return np.asarray(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Race with a cue model and a simulated player")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--delay", type=float, help="Player reaction time (default: the model's training delay)")
    parser.add_argument("--gap", type=float, help="Minimum seconds between heard cues (default: as trained)")
    parser.add_argument("--delay-jitter", type=float, default=0.0,
                        help="Player variability: each reaction is --delay +- up to this (s)")
    parser.add_argument("--hold-jitter", type=float, default=0.0, help="Each hold x (1 +- up to this)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the player variability")
    parser.add_argument("--release-delay", type=float, help="Tone models: reaction time to a tone stopping")
    parser.add_argument("--no-keep-map", action="store_true",
                        help="Do not replace a rear view in the lower screen by the last course map")
    parser.add_argument("--tone", action="store_true",
                        help="Tone cues (a driving checkpoint starts as tones; cue models keep their kind)")
    parser.add_argument("--hold", action="store_true",
                        help="Hold cues (a driving checkpoint starts as hold cues; cue models keep their kind)")
    parser.add_argument("--state", default="MarioCircuit_M")
    parser.add_argument("--max-seconds", type=float, default=240.0)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "drive" / "cues")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--speech", action="store_true", help="Spoken cues instead of tones in the video")
    parser.add_argument("--audio-dir", type=Path, help="--speech: recorded words instead of espeak-ng")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = source.get("config", {})
    frames, width, height = config.get("frame_stack", 1), source["image_width"], source["image_height"]
    trained = source.get("cue_config")
    cue_config = CueConfig(**trained) if trained else CueConfig()
    if args.delay is not None:
        cue_config.delay = args.delay
    if args.gap is not None:
        cue_config.gap = args.gap
    cue_config.delay_jitter, cue_config.hold_jitter = args.delay_jitter, args.hold_jitter
    if args.hold:
        cue_config.mode = "hold"
    if args.tone:
        cue_config.mode = "tone"
    if args.release_delay is not None:
        cue_config.release_delay = args.release_delay
    tone = cue_config.mode == "tone"
    policy, continued = load_cue_policy(source, frames, width, height, cue_config.mode)
    if not continued:
        print("Not a --cues checkpoint: cueing what this driving model would do")
    CUES = policy.cues
    policy.to(args.device).eval()

    env = CueEnv(state=args.state, frames=frames, width=width, height=height, cue=cue_config,
                 keep_map=not args.no_keep_map,
                 reward=RewardConfig(stuck_seconds=10.0, max_seconds=args.max_seconds))
    video_frames, log = [], []
    shown = {"text": "", "until": -1}
    status = {"seconds": 0.0, "progress": 0, "cues": 0}

    def on_frame(frame, frame_count):
        if args.no_video or frame_count % 2:
            return
        text = shown["text"] if frame_count < shown["until"] else ""
        player = ("LEFT", "straight", "RIGHT")[env.press]
        video_frames.append(overlay(frame, text, player, frame_count / FPS_EMULATOR,
                                    status["progress"], status["cues"]))

    env.on_frame = on_frame
    obs, info = env.reset(seed=args.seed)
    while True:
        with torch.no_grad():
            action, _, _ = policy.act(torch.as_tensor(obs).unsqueeze(0).to(args.device), greedy=True)
        cue = int(action.item())
        heard = (cue != env.signal) if tone else (cue and env.frame_count - env.last_cue_frame >= env.gap_frames)
        if heard and tone:
            shown["text"], shown["until"] = (f"{CUES[cue]} tone", 10**9) if cue != 1 else ("", -1)
            log.append((env.frame_count, CUES[cue], DIRECTIONS[env.press]))
            status["cues"] += cue != 1
        elif heard:
            shown["text"], shown["until"] = CUES[cue], env.frame_count + round(0.6 * FPS_EMULATOR)
            log.append((env.frame_count, CUES[cue], DIRECTIONS[env.press]))
            status["cues"] += 1
        obs, reward, finished, truncated, info = env.step(cue)
        status["seconds"], status["progress"] = info["seconds"], info["progress"]
        if finished or truncated:
            break
    env.close()

    name = args.checkpoint.stem if args.checkpoint.stem not in ("best", "last") else \
        f"{args.checkpoint.parent.name}_{args.checkpoint.stem}"
    name += f"_delay{cue_config.delay:g}s"
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "checkpoint": str(args.checkpoint), "cue_config": vars(cue_config), "state": args.state,
        "finished": bool(info["finished"]),
        "race_time_s": round(info["seconds"], 2) if info["finished"] else None,
        "progress_checkpoints": int(info["progress"]), "seconds_driven": round(info["seconds"], 1),
        "time_off_road_share": round(info["off_road_share"], 3), "wall_contacts": int(info["wall_hits"]),
        "cues": int(info["cues"]), "cues_per_minute": round(info["cues_per_minute"], 1),
        "ignored_cues": int(info.get("ignored_cues", 0)),
        "cue_counts": {c: sum(1 for _, text, _ in log if text == c) for c in CUES if c not in ("none", "straight")},
    }
    (args.out / f"{name}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.out / f"{name}.cues.csv").open("w", encoding="utf-8", newline="") as file:
        out = csv.writer(file)
        out.writerow(["seconds", "cue", "player_was"])
        out.writerows((f"{f / FPS_EMULATOR:.2f}", text, was) for f, text, was in log)
    print(json.dumps(summary, indent=2))

    if not args.no_video and video_frames:
        import imageio.v2 as imageio
        silent = args.out / f"{name}.silent.mp4"
        with imageio.get_writer(silent, fps=VIDEO_FPS, macro_block_size=1) as writer:
            for frame in video_frames:
                writer.append_data(frame)
        texts = sorted({text for _, text, _ in log if text in ("left", "right") or not tone}) or ["left"]
        words = spoken_cues(args.audio_dir, texts) if args.speech else None
        track = np.zeros((int((len(video_frames) / VIDEO_FPS + 2) * RATE), 2))
        if tone:   # a continuous tone in one ear while the signal is on
            changes = [(f, text) for f, text, _ in log] + [(len(video_frames) * 2, "straight")]
            for (f0, text), (f1, _) in zip(changes, changes[1:]):
                if text == "straight":
                    continue
                start, end = int(f0 / (2 * VIDEO_FPS) * RATE), min(int(f1 / (2 * VIDEO_FPS) * RATE), len(track))
                frequency, ear = TONE_SOUND[text]
                t = np.arange(end - start) / RATE
                track[start:end, ear] += 0.35 * np.sin(2 * np.pi * frequency * t)
            log_for_beeps = []
        else:
            log_for_beeps = log
        for frame_count, text, _ in log_for_beeps:
            direction, level = cue_parts(CUES.index(text), CUES)
            frequency, left, right = TONES[Steering(direction)]
            sound = words[text] if words else graded_tone(frequency, level)
            start = int(frame_count / (2 * VIDEO_FPS) * RATE)   # video time of that frame
            if words:
                track[start:] = 0   # a new cue interrupts the previous word
            end = min(start + len(sound), len(track))
            track[start:end, 0] += left * sound[: end - start]
            track[start:end, 1] += right * sound[: end - start]
        audio = args.out / f"{name}.wav"
        with wave.open(str(audio), "wb") as file:
            file.setnchannels(2)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes((np.clip(track, -1, 1) * 32767).astype("<i2").tobytes())
        video = args.out / f"{name}{'_speech' if args.speech else ''}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(audio),
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest",
                        str(video)], check=True)
        silent.unlink()
        audio.unlink()
        print(f"Video: {video}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
