"""Add the audio advice to a driving-test video: hear what the assistant would say.

Takes the outputs of drive_retro.py (<model>.mp4 and <model>.decisions.csv), feeds
every decision through the live assistant's cue rules (kart_assist.audio.CuePolicy,
same defaults as `kart_assist live`) and writes a copy of the video with the cues
as a stereo soundtrack: left cues in the left ear, right cues in the right ear,
straight cues quieter in the centre.

Usage (from the repository root):
    python scripts/drive_retro.py --checkpoint models/<model>.pt
    python scripts/advice_video.py --run runs/drive/raw/<model>

With --speech, the cues are spoken words ("left", "right", "straight") instead of
tones: from --audio-dir (left.wav, straight.wav, right.wav, as for `kart_assist live
--audio-dir`) or generated with espeak-ng (sudo apt install espeak-ng). A new cue
interrupts the previous one, as in the live assistant.

With --graded, cues say how much to turn, from GradedCuePolicy: "slight left",
"left" or "hard left" (straight is never announced). As tones: one soft beep,
one beep, or a double beep. Spoken: espeak-ng, or slight_left.wav, left.wav,
hard_left.wav (and the same for right) in --audio-dir.

Writes <model>.advice[_graded][_speech].mp4 and the matching .cues.csv. This shows
the advice given while the model drives itself; it is not a player following
the cues (see drive_retro.py --delay for reaction time).
"""

import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from kart_assist.audio import LEVELS, CuePolicy, GradedCue, GradedCuePolicy  # noqa: E402
from kart_assist.labels import Prediction, Steering  # noqa: E402

GAME_FPS = 60.0988
VIDEO_FPS = 30          # drive_retro keeps every second game frame
RATE = 44100
TONES = {  # frequency (Hz), left gain, right gain
    Steering.LEFT: (440, 1.0, 0.15),
    Steering.STRAIGHT: (660, 0.35, 0.35),
    Steering.RIGHT: (880, 0.15, 1.0),
}


def tone(frequency: float, seconds: float = 0.12) -> np.ndarray:
    t = np.arange(int(RATE * seconds)) / RATE
    envelope = np.sin(np.pi * t / seconds) ** 2
    return 0.3 * envelope * np.sin(2 * np.pi * frequency * t)


def graded_tone(frequency: float, level: str) -> np.ndarray:
    """slight: one soft short beep; normal: one beep; hard: two quick beeps."""
    if level == "slight":
        return 0.5 * tone(frequency, 0.08)
    if level == "normal":
        return tone(frequency)
    beep = tone(frequency, 0.08)
    return np.concatenate([beep, np.zeros(int(0.04 * RATE)), beep])


def load_wav(path: Path) -> np.ndarray:
    """Mono float samples at RATE, silence trimmed."""
    with wave.open(str(path), "rb") as file:
        rate, channels = file.getframerate(), file.getnchannels()
        samples = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2").astype(np.float32)
    samples = samples.reshape(-1, channels).mean(axis=1) / 32768
    loud = np.flatnonzero(np.abs(samples) > 0.02)
    if len(loud):
        samples = samples[loud[0]: loud[-1] + 1]
    positions = np.arange(int(len(samples) * RATE / rate)) * rate / RATE
    return 0.8 * np.interp(positions, np.arange(len(samples)), samples)


def spoken_cues(audio_dir: Path | None, texts: list[str]) -> dict:
    """text -> samples, from <text with _>.wav in audio_dir or generated with espeak-ng."""
    if audio_dir is None:
        if shutil.which("espeak-ng") is None:
            raise SystemExit("--speech needs --audio-dir or espeak-ng (sudo apt install espeak-ng)")
        audio_dir = Path(tempfile.mkdtemp())
        for text in texts:
            subprocess.run(["espeak-ng", "-v", "en-us", "-s", "210", "-w",
                            str(audio_dir / f"{text.replace(' ', '_')}.wav"), text], check=True)
    return {text: load_wav(audio_dir / f"{text.replace(' ', '_')}.wav") for text in texts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Video with the assistant's audio cues")
    parser.add_argument("--run", type=Path, required=True,
                        help="Path without extension, e.g. runs/drive/raw/stack2_all")
    parser.add_argument("--confidence", type=float, default=0.65)
    parser.add_argument("--stable-frames", type=int, default=2)
    parser.add_argument("--min-interval", type=float, default=0.25)
    parser.add_argument("--repeat-interval", type=float, default=1.0)
    parser.add_argument("--no-straight", action="store_true", help="Only left/right cues")
    parser.add_argument("--speech", action="store_true", help="Spoken words instead of tones")
    parser.add_argument("--graded", action="store_true",
                        help="Turn cues only, graded: slight left / left / hard left")
    parser.add_argument("--window", type=int, default=8, help="--graded: decisions used to grade (0.1 s each)")
    parser.add_argument("--audio-dir", type=Path, help="With --speech: left.wav, straight.wav, right.wav")
    args = parser.parse_args()

    video = args.run.with_suffix(".mp4")
    decisions = args.run.with_suffix(".decisions.csv")
    if not video.exists() or not decisions.exists():
        raise SystemExit(f"Need {video} and {decisions} (run drive_retro.py with video first)")

    if args.graded:
        policy = GradedCuePolicy(threshold=args.confidence, min_interval=args.min_interval,
                                 repeat_interval=args.repeat_interval,
                                 stable_frames=args.stable_frames, window=args.window)
    else:
        policy = CuePolicy(threshold=args.confidence, min_interval=args.min_interval,
                           repeat_interval=args.repeat_interval, stable_frames=args.stable_frames)
    cues = []
    with decisions.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            probabilities = (float(row["p_left"]), float(row["p_straight"]), float(row["p_right"]))
            index = int(np.argmax(probabilities))
            prediction = Prediction(list(Steering)[index], probabilities[index], probabilities=probabilities)
            seconds = int(row["frame"]) / GAME_FPS
            cue = policy.update(prediction, seconds)
            if cue is not None and not isinstance(cue, GradedCue):
                cue = GradedCue(cue, "normal")   # plain cues: one level, text = direction
            if cue is not None and not (args.no_straight and cue.steering is Steering.STRAIGHT):
                # The video shows game frame f at f / (2 * VIDEO_FPS) seconds.
                cues.append((int(row["frame"]) / (2 * VIDEO_FPS), cue, prediction.confidence))

    last = int(row["frame"]) / (2 * VIDEO_FPS) + 2
    track = np.zeros((int(last * RATE), 2))
    texts = sorted({c.text for _, c, _ in cues} | (
        {GradedCue(d, lv).text for d in (Steering.LEFT, Steering.RIGHT) for lv in LEVELS}
        if args.graded else {s.value for s in Steering}))
    words = spoken_cues(args.audio_dir, texts) if args.speech else None
    for at, cue, _ in cues:
        frequency, left, right = TONES[cue.steering]
        sound = words[cue.text] if words else (graded_tone(frequency, cue.level) if args.graded
                                                else tone(frequency))
        start = int(at * RATE)
        if words:
            track[start:] = 0   # a new cue interrupts the previous word, as sounddevice does live
        end = min(start + len(sound), len(track))
        track[start:end, 0] += left * sound[: end - start]
        track[start:end, 1] += right * sound[: end - start]
    track = (np.clip(track, -1, 1) * 32767).astype("<i2")

    audio = args.run.with_suffix(".cues.wav")
    with wave.open(str(audio), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(track.tobytes())
    with args.run.with_suffix(".cues.csv").open("w", encoding="utf-8", newline="") as file:
        out = csv.writer(file)
        out.writerow(["video_seconds", "cue", "confidence"])
        out.writerows((f"{t:.2f}", c.text, f"{p:.2f}") for t, c, p in cues)

    suffix = ".advice" + ("_graded" if args.graded else "") + ("_speech" if args.speech else "")
    output = args.run.with_suffix(suffix + ".mp4")
    args.run.with_suffix(".cues.csv").replace(args.run.with_suffix(suffix + ".cues.csv"))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(audio),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                    "-shortest", str(output)], check=True)
    audio.unlink()
    counts = {}
    for _, c, _ in cues:
        counts[c.text] = counts.get(c.text, 0) + 1
    print(f"{len(cues)} cues in {last - 2:.0f} s of video: {counts}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
