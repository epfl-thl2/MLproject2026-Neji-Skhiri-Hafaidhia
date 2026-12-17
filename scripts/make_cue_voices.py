"""Make a set of cue sounds with a nicer voice and an F1 "team radio" effect.

Writes one WAV per cue (left.wav, hard_left.wav, slight_right.wav, turn_around.wav, ...)
into a folder that play_human.py and advice_video.py read with --audio-dir.

Voices:
    --engine kokoro   Kokoro-82M, open weights (Apache 2.0), downloaded from Hugging Face
                      on first use:  uv pip install "kokoro>=0.9.2" soundfile
                      British male voices suit the race-engineer style: bm_george, bm_lewis,
                      bm_daniel, bm_fable; American: am_michael, am_adam, am_echo, ...
    --engine chatterbox  Chatterbox (Resemble AI, open, MIT), expressive with emotion control;
                      large model, best on a GPU. Use its own default voice, or --prompt with a
                      short recording of someone who agreed. Install in a separate venv:
                      uv venv ~/venvs/voices --python 3.11 && source ~/venvs/voices/bin/activate
                      && uv pip install chatterbox-tts numpy
    --engine edge     Microsoft's neural voices through the edge-tts package (online, no key,
                      unofficial route): uv pip install edge-tts ; needs ffmpeg.
                      British male: en-GB-RyanNeural, en-GB-ThomasNeural
    --engine espeak   espeak-ng (robotic, but nothing to download)
    --engine files    your own recordings: put left.wav, hard_left.wav, ... in --source
                      (record a teammate who agrees, then let this script add the radio effect)

Usage (WSL, venv active, from the repository root):
    python scripts/make_cue_voices.py --engine kokoro --voice bm_george --out audio_cues/engineer
    python scripts/play_human.py --checkpoint ... --audio-dir audio_cues/engineer --windows-audio

--plain skips the radio effect. --speed > 1 speaks faster (shorter words = earlier cues).

Each line has its own emotion (0 = flat .. 1 = dramatic), used by Chatterbox: calm for
"Slight left.", urgent for "Hard left!", alarmed for "Wrong way! Turn around.", celebrating
for "P one! Brilliant!". --emotion shifts them all (0.5 = as listed). To change the words or
the emotion of any line, write them in a CSV and pass --lines my_lines.csv:
    key,text,emotion
    hard left,Hard left now!,0.8
    event_finish_p1,P one! Get in there!,1.0
--write-lines my_lines.csv saves the current table as a starting point.
"""

import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

# Same names as kart_assist.cues.CUES; repeated here so this script runs in a separate
# voices venv without the game and training packages.
CUES = ("none", "slight left", "left", "hard left", "slight right", "right", "hard right", "straight")

RATE = 44100
TEXTS = list(CUES[1:]) + ["turn around"]

# --pack f1: race-engineer lines. Keys are the file names play_human.py looks for;
# values are what the voice says. Cues stay short (their timing matters).
F1_CUES = {
    "slight left": "Slight left.", "left": "Left.", "hard left": "Hard left!",
    "slight right": "Slight right.", "right": "Right.", "hard right": "Hard right!",
    "turn around": "Wrong way! Turn around.",
    "straight": "Straight.",
}
# Emotion per line (0 = flat .. 1 = dramatic): what the line means, not one level for all.
EMOTION = {
    "slight left": 0.25, "slight right": 0.25, "left": 0.4, "right": 0.4,
    "hard left": 0.75, "hard right": 0.75, "turn around": 0.85, "straight": 0.35,
    "event_start": 0.8, "event_final": 0.7, "event_finish": 0.5,
    "event_finish_p1": 0.95, "event_finish_p2": 0.8, "event_finish_p3": 0.75,
}


def emotion_of(key: str) -> float:
    if key in EMOTION:
        return EMOTION[key]
    if key.startswith("event_lap"):
        return 0.3                       # calm lap and position update
    if key.startswith("event_final"):
        return 0.7                       # push on the last lap
    if key.startswith("event_finish"):
        return 0.35                      # P4..P8: encouraging, low-key
    return 0.45
NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def f1_events() -> dict:
    """Race-engineer messages for play_human.py: start, laps (with position), finish."""
    # Short lines: real engineers keep it brief, and short lines sound more natural.
    events = {"event_start": "Lights out. Go!", "event_finish": "Chequered flag. Good job."}
    for lap in (2, 3, 4):
        events[f"event_lap{lap}"] = f"Lap {NUMBERS[lap]}."
        for pos in NUMBERS:
            events[f"event_lap{lap}_p{pos}"] = f"Lap {NUMBERS[lap]}. P {NUMBERS[pos]}."
    events["event_final"] = "Final lap. Push!"
    for pos in NUMBERS:
        events[f"event_final_p{pos}"] = f"Final lap. P {NUMBERS[pos]}. Push!"
        cheer = {1: "P one! Brilliant!", 2: "P two. Great drive.", 3: "P three. Podium!"}
        events[f"event_finish_p{pos}"] = cheer.get(pos, f"P {NUMBERS[pos]}. Good effort.")
    return events


def resample(samples: np.ndarray, rate: int) -> np.ndarray:
    if rate == RATE:
        return samples
    positions = np.arange(int(len(samples) * RATE / rate)) * rate / RATE
    return np.interp(positions, np.arange(len(samples)), samples)


def trim(samples: np.ndarray) -> np.ndarray:
    loud = np.flatnonzero(np.abs(samples) > 0.02 * max(np.abs(samples).max(), 1e-9))
    return samples[loud[0]: loud[-1] + 1] if len(loud) else samples


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as file:
        rate, channels, width = file.getframerate(), file.getnchannels(), file.getsampwidth()
        raw = file.readframes(file.getnframes())
    if width != 2:
        raise SystemExit(f"{path}: use 16-bit PCM WAV")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, channels).mean(axis=1) / 32768
    return resample(samples, rate)


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def speak_kokoro(texts: dict, voice: str, speed: float) -> dict:
    try:
        from kokoro import KPipeline
    except ImportError:
        raise SystemExit('Kokoro is not installed: uv pip install "kokoro>=0.9.2" soundfile')
    pipeline = KPipeline(lang_code="b" if voice.startswith("b") else "a")
    out = {}
    for key, line in texts.items():
        parts = [np.asarray(audio, dtype=np.float32) for _, _, audio in pipeline(line, voice=voice, speed=speed)]
        out[key] = resample(np.concatenate(parts), 24000)
    return out


def decode_with_ffmpeg(path: Path) -> np.ndarray:
    """Any audio file -> mono float samples at RATE (needs ffmpeg)."""
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "s16le", "-ac", "1",
                          "-ar", str(RATE), "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def speak_edge(texts: dict, voice: str, speed: float) -> dict:
    try:
        import asyncio
        import edge_tts
    except ImportError:
        raise SystemExit("edge-tts is not installed: uv pip install edge-tts")
    folder = Path(tempfile.mkdtemp())
    rate = f"{round((speed - 1) * 100):+d}%"

    async def one(line, path):
        await edge_tts.Communicate(line, voice, rate=rate).save(str(path))

    out = {}
    for key, line in texts.items():
        path = folder / "line.mp3"
        asyncio.run(one(line, path))
        out[key] = decode_with_ffmpeg(path)
    return out


def speak_chatterbox(texts: dict, emotions: dict, prompt: Path | None) -> dict:
    try:
        import torch
        from chatterbox.tts import ChatterboxTTS
    except ImportError:
        raise SystemExit("Chatterbox is not installed (see the --engine chatterbox note at the top)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Chatterbox on {device} (on CPU this takes a while: ~{len(texts)} lines)")
    model = ChatterboxTTS.from_pretrained(device=device)
    out = {}
    for key, line in texts.items():
        emotion = emotions[key]
        # More expressive lines get a lower cfg_weight, which keeps their pacing natural.
        wav = model.generate(line, audio_prompt_path=str(prompt) if prompt else None,
                             exaggeration=emotion, cfg_weight=0.5 - 0.2 * max(emotion - 0.5, 0) / 0.5)
        out[key] = resample(wav.squeeze(0).cpu().numpy().astype(np.float32), model.sr)
        print(f"  {key:16s} emotion {emotion:.2f}  {line}")
    return out


def speak_espeak(texts: dict, speed: float) -> dict:
    folder = Path(tempfile.mkdtemp())
    out = {}
    for key, line in texts.items():
        path = folder / "word.wav"
        subprocess.run(["espeak-ng", "-v", "en-gb", "-s", str(int(190 * speed)), "-w", str(path), line], check=True)
        out[key] = read_wav(path)
    return out


def bandpass(samples: np.ndarray, low: float = 350.0, high: float = 3200.0) -> np.ndarray:
    spectrum = np.fft.rfft(samples)
    freqs = np.fft.rfftfreq(len(samples), 1 / RATE)
    gain = 1 / (1 + (low / np.maximum(freqs, 1)) ** 4) / (1 + (freqs / high) ** 4)
    return np.fft.irfft(spectrum * gain, n=len(samples))


def radio_chirp() -> np.ndarray:
    """The two short beeps that open a team-radio message."""
    t = np.arange(int(0.045 * RATE)) / RATE
    beep = 0.35 * np.sin(2 * np.pi * 1250 * t) * np.sin(np.pi * t / t[-1]) ** 0.5
    return np.concatenate([beep, np.zeros(int(0.035 * RATE)), beep, np.zeros(int(0.06 * RATE))])


RADIO = {   # band (Hz), distortion drive, hiss level
    "full": (350.0, 3200.0, 3.0, 0.03),    # strong walkie-talkie sound
    "light": (220.0, 5000.0, 1.3, 0.012),  # radio feel, voice stays natural
}


def team_radio(samples: np.ndarray, rng: np.random.Generator, chirp: bool = False,
               strength: str = "light") -> np.ndarray:
    """Band-limited voice, some grit, a key-click (or the radio beeps) before and a squelch tail after."""
    low, high, drive, hiss_level = RADIO[strength]
    voice = bandpass(samples, low, high)
    voice = np.tanh(drive * voice / max(np.abs(voice).max(), 1e-9)) / np.tanh(drive) * 0.85   # soft clipping
    hiss = bandpass(rng.normal(0, 1, len(voice)), low, high) * hiss_level
    voice = voice + hiss
    click = np.zeros(int(0.012 * RATE))
    click[:int(0.002 * RATE)] = 0.5                                           # short key click
    tail = bandpass(rng.normal(0, 1, int(0.07 * RATE))) * np.linspace(0.25, 0, int(0.07 * RATE))
    out = np.concatenate([radio_chirp() if chirp else click, voice, tail])
    return 0.9 * out / max(np.abs(out).max(), 1e-9)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cue sounds with a better voice and a team-radio effect")
    parser.add_argument("--engine", choices=["kokoro", "chatterbox", "edge", "espeak", "files"], default="kokoro")
    parser.add_argument("--voice", help="Voice name: Kokoro (default bm_george) or edge (default en-GB-RyanNeural)")
    parser.add_argument("--prompt", type=Path,
                        help="chatterbox: short WAV of a consenting speaker whose voice to use (default: built-in voice)")
    parser.add_argument("--emotion", type=float, default=0.5,
                        help="chatterbox: shifts every line's emotion (0.5 = as in the table, 0.7 = more expressive)")
    parser.add_argument("--lines", type=Path, help="CSV key,text,emotion to change any line's words or emotion")
    parser.add_argument("--write-lines", type=Path, help="Save the current lines table as a CSV and stop")
    parser.add_argument("--source", type=Path, help="--engine files: folder with your recordings")
    parser.add_argument("--speed", type=float, default=1.15, help="Speaking speed (1 = normal)")
    parser.add_argument("--plain", action="store_true", help="No radio effect")
    parser.add_argument("--radio", choices=["light", "full"], default="light",
                        help="Radio effect strength: light keeps the voice natural, full is a harsh walkie-talkie")
    parser.add_argument("--pack", choices=["basic", "f1"], default="basic",
                        help="f1: race-engineer cue lines and messages (start, laps, position, finish)")
    parser.add_argument("--out", type=Path, required=True, help="Output folder, e.g. audio_cues/engineer")
    args = parser.parse_args()

    lines = dict(F1_CUES) if args.pack == "f1" else {t: t.capitalize() + "." for t in TEXTS}
    if args.pack == "f1" and args.engine != "files":
        lines.update(f1_events())
    emotions = {key: emotion_of(key) for key in lines}
    if args.lines:
        with args.lines.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                key = row["key"].strip()
                if row.get("text", "").strip():
                    lines[key] = row["text"].strip()
                if row.get("emotion", "").strip():
                    emotions[key] = float(row["emotion"])
    shift = args.emotion - 0.5
    emotions = {key: min(max(value + shift, 0.0), 1.0) for key, value in emotions.items()}
    if args.write_lines:
        with args.write_lines.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["key", "text", "emotion"])
            writer.writerows((key, lines[key], f"{emotions[key]:.2f}") for key in lines)
        print(f"Saved {len(lines)} lines to {args.write_lines}")
        return
    if args.engine == "kokoro":
        words = speak_kokoro(lines, args.voice or "bm_george", args.speed)
    elif args.engine == "edge":
        words = speak_edge(lines, args.voice or "en-GB-RyanNeural", args.speed)
    elif args.engine == "chatterbox":
        words = speak_chatterbox(lines, emotions, args.prompt)
    elif args.engine == "espeak":
        words = speak_espeak(lines, args.speed)
    else:
        if args.source is None:
            raise SystemExit("--engine files needs --source with left.wav, hard_left.wav, ...")
        words = {t: read_wav(args.source / f"{t.replace(' ', '_')}.wav") for t in TEXTS}
        for name in sorted(p.stem for p in args.source.glob("event_*.wav")):
            words[name] = read_wav(args.source / f"{name}.wav")   # optional recorded messages

    rng = np.random.default_rng(0)
    args.out.mkdir(parents=True, exist_ok=True)
    for text, samples in words.items():
        samples = trim(samples)
        event = text.startswith("event_")
        sound = samples * 0.9 / max(np.abs(samples).max(), 1e-9) if args.plain else team_radio(samples, rng, chirp=event,
                                                                                   strength=args.radio)
        write_wav(args.out / f"{text.replace(' ', '_')}.wav", sound)
        if not event or text in ("event_start", "event_lap2_p5", "event_final_p3", "event_finish_p1"):
            print(f"{text:16s} {len(sound) / RATE:.2f} s")
    # A short demo of the whole set, to listen to it once.
    gap = np.zeros(int(0.5 * RATE))
    showcase = TEXTS + [k for k in ("event_start", "event_lap2_p5", "event_final_p3", "event_finish_p1", "event_finish_p3")
                        if (args.out / f"{k}.wav").exists()]
    demo = np.concatenate([np.concatenate([read_wav(args.out / f"{t.replace(' ', '_')}.wav"), gap]) for t in showcase])
    write_wav(args.out / "_demo_all.wav", demo)
    print(f"Saved to {args.out} (listen to _demo_all.wav)")


if __name__ == "__main__":
    main()
