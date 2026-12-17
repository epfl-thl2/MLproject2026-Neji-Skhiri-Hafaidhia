"""Play the cues from Windows, without WSL's audio delay. Run with Windows Python.

play_human.py (in WSL) with --windows-audio writes each cue to runs/human/cue_bus.txt
and its sound to runs/human/cue_sounds/. This program watches that file and plays
the sound at once through Windows (winsound, part of Python; nothing to install).

Usage, in PowerShell from the repository folder, BEFORE starting the game in WSL:
    py -3.13 scripts\\cue_speaker_windows.py
Leave it running; Ctrl+C stops it. A new cue interrupts the previous one.
Tone models: "tone left" / "tone right" loop until "silence".
"""

from pathlib import Path
import sys
import time

try:
    import winsound
except ImportError:   # not Windows: only print (used for testing)
    winsound = None

FOLDER = Path(__file__).resolve().parent.parent / "runs" / "human"
BUS = FOLDER / "cue_bus.txt"
SOUNDS = FOLDER / "cue_sounds"


def play(text: str) -> None:
    if winsound is None:
        return
    if text == "silence":
        winsound.PlaySound(None, 0)   # stops the looping tone
        return
    sound = SOUNDS / f"{text.replace(' ', '_')}.wav"
    if not sound.exists():
        return
    flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
    if text.startswith("tone "):
        flags |= winsound.SND_LOOP
    winsound.PlaySound(str(sound), flags)


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    print(f"Listening for cues in {BUS}  (Ctrl+C to stop)")
    if winsound is None:
        print("winsound not available: printing cues only (run this with Windows Python)")
    last_seq = None
    last_stamp = None
    while True:
        try:
            stamp = BUS.stat().st_mtime_ns
        except FileNotFoundError:
            stamp = None
        if stamp is not None and stamp != last_stamp:
            last_stamp = stamp
            try:
                seq, _, text = BUS.read_text(encoding="utf-8").strip().partition(" ")
            except OSError:
                continue   # being replaced right now: read it on the next pass
            if seq and seq != last_seq:
                if last_seq is not None and text != "ready":
                    play(text)
                    print(f"{time.strftime('%H:%M:%S')}  {text}", flush=True)
                elif text == "ready":
                    print("Game connected.", flush=True)
                last_seq = seq
        time.sleep(0.002)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        if winsound is not None:
            winsound.PlaySound(None, 0)
        sys.exit(0)
