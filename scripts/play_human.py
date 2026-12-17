"""Play Super Mario Kart yourself while a cue model guides you.

The game runs in stable-retro, exactly as in training (same frames for the model),
in a window at normal speed. You steer with the arrow keys; accelerate is held for
you (as for the simulated player), so the only thing to do is follow the cues.
Every attempt is measured from the game's memory: race time, lap times, wall
contacts, time off the road, number of cues.

Tone models (train_rl.py --cues --tone), or --tone with any driving checkpoint: no words.
A low tone plays in the left ear while you should steer left, a high tone in the right ear
for right; silence = go straight. Press when a tone starts, let go when it stops. Your
reaction times (press after a tone starts, release after it stops) are measured and saved.

Three conditions for the experiment:
    --screen show              you see the game            (reference)
    --screen blind             black window, cues spoken   (what the project is about)
    --screen blind --no-cues   black window, no help       (baseline)

Word models can also speak as beeps (--tones): each beep lasts as long as you should
steer. With --audio-dir audio_cues/f1_basic a race-engineer voice adds the start, lap,
position and finish messages.

Usage (environment active, from the repository root; see SETUP.md and PLAYTEST.md):
    python scripts/play_human.py --checkpoint models/cues075_gp.pt --player NAME --screen blind
    python scripts/play_human.py --checkpoint models/tone05.pt --player NAME --screen blind \
        --state MarioCircuit_M_50cc --audio-dir audio_cues/f1_basic
On Windows with WSL, add --windows-audio and run scripts/cue_speaker_windows.py with
Windows Python first: sound played from WSL arrives late.

Keys: LEFT / RIGHT arrows (or A / D) steer, ESC quits (the attempt is still saved).
The race starts after a 3-second countdown in the window. Results go to
runs/human/<player>_<condition>_<time>.json, one line per attempt in runs/human/attempts.csv.
"""

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from advice_video import RATE, TONES, graded_tone, spoken_cues  # noqa: E402
from kart_assist.cues import CUES, CueConfig, CueEnv, cue_parts, load_cue_policy  # noqa: E402
from kart_assist.labels import Steering  # noqa: E402
from kart_assist.rl import FPS_EMULATOR, RewardConfig, mesen_colours  # noqa: E402

SCALE = 3
TURN_ALERT = "turn around"   # a fixed rule from the game's wrong-way flag, not the model
TONE_MODE = False            # set in main() for tone models
BEEP_SECONDS = {"slight": 0.2, "normal": 0.4, "hard": 0.8}   # --tones: beep length = steering time


def beep_for(frequency: float, level: str) -> np.ndarray:
    """--tones with a word model: one steady beep lasting as long as the cue asks you to steer
    (the model's hold times: slight 0.2 s, normal 0.4 s, hard 0.8 s). Steer while you hear it."""
    seconds = BEEP_SECONDS[level]
    t = np.arange(int(RATE * seconds)) / RATE
    fade = np.minimum(1.0, np.minimum(t, seconds - t) / 0.01)   # 10 ms fades, no clicks
    return 0.3 * fade * np.sin(2 * np.pi * frequency * t)
TONES_LOOP = {"tone left": (400, 1.0, 0.0), "tone right": (800, 0.0, 1.0)}   # Hz, left / right volume


def tone_loop(frequency: float, seconds: float = 0.5) -> np.ndarray:
    """A sine that loops without a click (a whole number of cycles)."""
    samples = int(RATE * seconds)
    cycles = round(frequency * seconds)
    return 0.35 * np.sin(2 * np.pi * cycles * np.arange(samples) / samples)


def reaction_times(cue_log: list, keys_log: list, limit: float = 1.5) -> dict:
    """Seconds from a cue (or a tone starting / stopping) to the matching key press / release.

    cue_log: (seconds, cue text); keys_log: (seconds, left held, right held) at each change.
    Only counted when the key was not already in the asked state, and within `limit` s.
    """
    def state_at(t):
        held = (0, 0)
        for when, l, r in keys_log:
            if when > t:
                break
            held = (l, r)
        return held

    def first_change(t, side, value):
        for when, l, r in keys_log:
            if when > t + limit:
                return None
            if when >= t and (l, r)[side] == value:
                return when - t
        return None

    press, release = [], []
    previous = None
    for t, text in cue_log:
        direction = text.split()[-1]
        if direction in ("left", "right"):
            side = 0 if direction == "left" else 1
            if state_at(t)[side] == 0 and (rt := first_change(t, side, 1)) is not None:
                press.append(rt)
        if TONE_MODE and previous in ("left", "right") and direction != previous:
            side = 0 if previous == "left" else 1
            if state_at(t)[side] == 1 and (rt := first_change(t, side, 0)) is not None:
                release.append(rt)
        previous = direction
    median = lambda values: round(float(np.median(values)), 3) if values else None
    return {"reaction_press_median_s": median(press), "reaction_press_count": len(press),
            "reaction_release_median_s": median(release), "reaction_release_count": len(release)}


def event_names(audio_dir: Path | None) -> list[str]:
    """Race-engineer messages available in an F1 pack (event_*.wav)."""
    return sorted(p.stem for p in audio_dir.glob("event_*.wav")) if audio_dir else []


def load_sounds(pygame, speech: bool, audio_dir: Path | None) -> dict:
    """cue text -> (pygame Sound, left volume, right volume)."""
    texts = [] if TONE_MODE else list(CUES[1:])
    spoken = speech or audio_dir is not None   # --tones with --audio-dir: beeps steer, the pack talks
    events = event_names(audio_dir) if spoken else []
    words = spoken_cues(audio_dir, (texts if speech else []) + [TURN_ALERT] + events) if spoken else None
    sounds = {}
    for text in events:
        stereo = (np.clip(np.stack([words[text]] * 2, axis=1), -1, 1) * 32767).astype(np.int16)
        sounds[text] = (pygame.sndarray.make_sound(np.ascontiguousarray(stereo)), 1.0, 1.0)
    for text in texts + [TURN_ALERT]:
        if text == TURN_ALERT:
            frequency, left, right, level = 220, 1.0, 1.0, "hard"
        else:
            direction, level = cue_parts(CUES.index(text), CUES)
            frequency, left, right = TONES[Steering(direction)]
        mono = words[text] if words and (speech or text == TURN_ALERT) else beep_for(frequency, level)
        stereo = (np.clip(np.stack([mono, mono], axis=1), -1, 1) * 32767).astype(np.int16)
        sounds[text] = (pygame.sndarray.make_sound(np.ascontiguousarray(stereo)), left, right)
    if TONE_MODE:
        for text, (frequency, left, right) in TONES_LOOP.items():
            mono = tone_loop(frequency)
            stereo = (np.stack([mono * left, mono * right], axis=1) * 32767).astype(np.int16)
            sounds[text] = (pygame.sndarray.make_sound(np.ascontiguousarray(stereo)), 1.0, 1.0)
    return sounds


def latency_test(pygame, speaker=None) -> None:
    """Press a key, hear a beep: the gap you feel is your setup's audio delay.
    With a WindowsSpeaker, the beep goes through cue_speaker_windows.py, as in the game."""
    screen = pygame.display.set_mode((640, 240))
    pygame.display.set_caption("Audio delay test")
    font = pygame.font.SysFont(None, 36)
    beep = (np.clip(np.stack([graded_tone(880, "normal")] * 2, axis=1), -1, 1) * 32767).astype(np.int16)
    sound = pygame.sndarray.make_sound(np.ascontiguousarray(beep))
    flash = 0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if speaker is not None:
                    speaker.say("latency beep")
                else:
                    sound.play()
                flash = time.perf_counter()
        screen.fill((255, 230, 0) if time.perf_counter() - flash < 0.1 else (0, 0, 0))
        screen.blit(font.render("Press a key: screen flashes and beeps. ESC quits.", True, (150, 150, 150)), (20, 20))
        screen.blit(font.render("Sound: " + ("Windows speaker" if speaker is not None else "this program (WSL / local)"),
                                True, (150, 150, 150)), (20, 60))
        pygame.display.flip()
        time.sleep(0.005)


class WindowsSpeaker:
    """Hand cues to scripts/cue_speaker_windows.py through a file in runs/human/."""

    def __init__(self, folder: Path, sounds: dict) -> None:
        import wave
        self.bus = folder / "cue_bus.txt"
        self.sounds_dir = folder / "cue_sounds"
        self.sounds_dir.mkdir(parents=True, exist_ok=True)
        for text, (samples, left, right) in sounds.items():
            stereo = np.stack([samples * left, samples * right], axis=1)
            with wave.open(str(self.sounds_dir / f"{text.replace(' ', '_')}.wav"), "wb") as file:
                file.setnchannels(2)
                file.setsampwidth(2)
                file.setframerate(RATE)
                file.writeframes((np.clip(stereo, -1, 1) * 32767).astype("<i2").tobytes())
        self.names = list(sounds)
        self.seq = int(time.time() * 1000)
        self.say("ready")

    def say(self, text: str) -> None:
        self.seq += 1
        temporary = self.bus.with_suffix(".tmp")
        temporary.write_text(f"{self.seq} {text}", encoding="utf-8")
        temporary.replace(self.bus)   # atomic: the speaker never reads half a line


def cue_samples(speech: bool, audio_dir: Path | None) -> dict:
    """cue text -> (mono samples, left volume, right volume)."""
    texts = [] if TONE_MODE else list(CUES[1:])
    spoken = speech or audio_dir is not None   # --tones with --audio-dir: beeps steer, the pack talks
    events = event_names(audio_dir) if spoken else []
    words = spoken_cues(audio_dir, (texts if speech else []) + [TURN_ALERT] + events) if spoken else None
    out = {text: (words[text], 1.0, 1.0) for text in events}
    for text in texts + [TURN_ALERT]:
        if text == TURN_ALERT:
            frequency, left, right, level = 220, 1.0, 1.0, "hard"
        else:
            direction, level = cue_parts(CUES.index(text), CUES)
            frequency, left, right = TONES[Steering(direction)]
        out[text] = (words[text] if words and (speech or text == TURN_ALERT) else beep_for(frequency, level),
                     left, right)
    if TONE_MODE:
        out.update({text: (tone_loop(frequency), left, right) for text, (frequency, left, right) in TONES_LOOP.items()})
    return out


def main() -> None:
    global CUES, TONE_MODE   # the cue list of the loaded model (tap, hold or tone cues)
    parser = argparse.ArgumentParser(description="Play with the cue model's spoken advice")
    parser.add_argument("--checkpoint", type=Path, required=True, help="A train_rl.py --cues checkpoint")
    parser.add_argument("--player", required=True, help="Player name, used in the results file names")
    parser.add_argument("--screen", choices=["show", "blind"], default="blind")
    parser.add_argument("--no-cues", action="store_true", help="No advice (baseline)")
    parser.add_argument("--tone", action="store_true",
                        help="Tones instead of words; needed only to turn a driving checkpoint into tones")
    parser.add_argument("--tone-delay", type=float, default=0.4,
                        help="--tone with a driving checkpoint: reaction time the simulated player assumes")
    parser.add_argument("--tones", action="store_true", help="Beeps instead of spoken words: each beep lasts as long as you should steer")
    parser.add_argument("--audio-dir", type=Path, help="Recorded words instead of espeak-ng")
    parser.add_argument("--state", default="MarioCircuit_M", help="MarioCircuit_M_50cc for the Grand Prix")
    parser.add_argument("--windows-audio", action="store_true",
                        help="Play the cues from Windows (no WSL audio delay): first run "
                             "scripts\\cue_speaker_windows.py with Windows Python")
    parser.add_argument("--show-cue", action="store_true",
                        help="Also show each cue on screen the moment the model decides it (for "
                             "checking audio delay: if the arrow comes before the voice, sound is late)")
    parser.add_argument("--latency-test", action="store_true",
                        help="No game: press any key to hear a beep, to feel the audio delay of your setup")
    parser.add_argument("--max-seconds", type=float, default=300.0)
    parser.add_argument("--stuck-seconds", type=float, default=20.0,
                        help="End the attempt after this long without progress (lost or stuck)")
    parser.add_argument("--autopilot", action="store_true",
                        help="Demo: the simulated player drives by following the cues (no keys needed)")
    parser.add_argument("--no-events", action="store_true",
                        help="No race-engineer messages (start, laps, position, finish) even if the "
                             "--audio-dir has them (scripts/make_cue_voices.py --pack f1)")
    parser.add_argument("--no-keep-map", action="store_true",
                        help="Give the model the real lower screen even when the game shows the rear "
                             "view there (by default it keeps seeing the last course map, as in training)")
    parser.add_argument("--no-turn-alert", action="store_true",
                        help="Do not say 'turn around' when the game flags driving the wrong way")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "human")
    parser.add_argument("--test-seconds", type=float, help=argparse.SUPPRESS)   # headless self-test
    args = parser.parse_args()

    if args.test_seconds:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    args.out.mkdir(parents=True, exist_ok=True)
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "cue_policy" not in source and not args.tone:
        raise SystemExit("Needs a checkpoint from train_rl.py --cues (or add --tone to a driving checkpoint)")
    frames = source.get("config", {}).get("frame_stack", 2)
    width, height = source["image_width"], source["image_height"]
    trained = source.get("cue_config") or {"mode": "tone", "delay": args.tone_delay}
    if args.tone and trained.get("mode") != "tone":
        trained = {"mode": "tone", "delay": args.tone_delay}
    cue_config = CueConfig(**{**trained, "delay_jitter": 0.0, "hold_jitter": 0.0})
    policy, _ = load_cue_policy(source, frames, width, height, cue_config.mode)
    policy.eval()
    CUES = policy.cues
    TONE_MODE = cue_config.mode == "tone"
    BEEP_SECONDS.update(slight=cue_config.hold_slight, normal=cue_config.hold_normal, hard=cue_config.hold_hard)
    if args.tones and not TONE_MODE and not args.no_cues:
        print("Beeps: steer for as long as you hear the beep (left ear = left, right ear = right). "
              + ", ".join(f"{k} {v:g} s" for k, v in BEEP_SECONDS.items()))
    if cue_config.mode == "hold":
        print("Hold cues: keep steering after a cue until the next one; 'straight' = stop steering.")
    if TONE_MODE:
        print("Tones: low tone in the LEFT ear = steer left, high tone in the RIGHT ear = steer right, "
              "silence = straight. Press when a tone starts, let go when it stops.")

    pygame.mixer.pre_init(RATE, -16, 2, 256)
    pygame.init()
    if args.latency_test:
        speaker = None
        if args.windows_audio:
            speaker = WindowsSpeaker(args.out, {"latency beep": (graded_tone(880, "normal"), 1.0, 1.0)})
            print("Beeps go to Windows: cue_speaker_windows.py must be running (it prints 'Game connected.')")
        latency_test(pygame, speaker)
        return
    screen = pygame.display.set_mode((256 * SCALE, 224 * SCALE))
    pygame.display.set_caption(f"Mario Kart Assist - {args.player} - {args.screen}"
                               + (" - no cues" if args.no_cues else ""))
    font = pygame.font.SysFont(None, 36)
    speaker = None
    if args.no_cues:
        sounds = {}
    elif args.windows_audio:
        speaker = WindowsSpeaker(args.out, cue_samples(not args.tones, args.audio_dir))
        sounds = {}
        print("Cues go to Windows: cue_speaker_windows.py must be running (it prints 'Game connected.')")
    else:
        sounds = load_sounds(pygame, not args.tones, args.audio_dir)
    channel = pygame.mixer.Channel(0)
    tone_channel = pygame.mixer.Channel(1)   # tone mode: the looping steering tone

    env = CueEnv(state=args.state, frames=frames, width=width, height=height, cue=cue_config,
                 keep_map=not args.no_keep_map,
                 reward=RewardConfig(stuck_seconds=args.max_seconds, max_seconds=args.max_seconds))
    left, right = env.buttons.index("LEFT"), env.buttons.index("RIGHT")
    held = {"left": False, "right": False, "quit": False}
    shown = {"text": "", "until": -1}
    big = pygame.font.SysFont(None, 120)
    keys_log = []
    started = [None]

    def human_buttons():
        if args.autopilot:                     # demo: the simulated player follows the cues
            pygame.event.pump()
            return env.simulated
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                held["quit"] = True
        pressed = pygame.key.get_pressed()
        held["left"] = pressed[pygame.K_LEFT] or pressed[pygame.K_a]
        held["right"] = pressed[pygame.K_RIGHT] or pressed[pygame.K_d]
        buttons = env._buttons(1)            # accelerate, straight
        if held["left"] and not held["right"]:
            buttons[left] = 1
        elif held["right"] and not held["left"]:
            buttons[right] = 1
        return buttons

    def on_frame(frame, frame_count):
        if started[0] is None:
            started[0] = time.perf_counter()
        if frame_count % 2 == 0:              # draw at 30 fps
            if args.screen == "show":
                surface = pygame.surfarray.make_surface(np.ascontiguousarray(mesen_colours(frame).swapaxes(0, 1)))
                screen.blit(pygame.transform.scale(surface, screen.get_size()), (0, 0))
            else:
                screen.fill((0, 0, 0))
                screen.blit(font.render(f"BLIND  {frame_count / FPS_EMULATOR:5.1f} s", True, (90, 90, 90)), (20, 20))
            if args.show_cue and frame_count < shown["until"]:
                text = shown["text"]
                label = ("<<< " + text.upper()) if text.endswith("left") else \
                    ("^ STRAIGHT ^" if text == "straight" else text.upper() + " >>>")
                rendered = big.render(label, True, (255, 230, 0))
                box = rendered.get_rect(center=(screen.get_width() // 2, screen.get_height() // 3))
                pygame.draw.rect(screen, (0, 0, 0), box.inflate(30, 20))
                screen.blit(rendered, box)
            pygame.display.flip()
        if not args.test_seconds:             # keep normal game speed
            wait = started[0] + frame_count / FPS_EMULATOR - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        if held["left"] != held.get("_l") or held["right"] != held.get("_r"):
            keys_log.append((round(frame_count / FPS_EMULATOR, 2), int(held["left"]), int(held["right"])))
            held["_l"], held["_r"] = held["left"], held["right"]

    # Countdown before the game starts, so the player is ready.
    for count in (3, 2, 1):
        screen.fill((0, 0, 0))
        screen.blit(font.render(f"Starting in {count}   (arrows steer, ESC quits)", True, (200, 200, 200)), (20, 20))
        pygame.display.flip()
        pygame.event.pump()
        if not args.test_seconds:
            time.sleep(1)

    env.human_buttons = human_buttons
    env.on_frame = on_frame
    obs, info = env.reset()
    cue_log, lap_times, last_lap_time, lap = [], [], 0.0, 0
    best_progress, best_progress_time, last_alert, alerts = -1, 0.0, -10.0, []
    grand_prix = "50cc" in args.state or "100cc" in args.state or "150cc" in args.state
    available = set(sounds) | (set(speaker.names) if speaker is not None else set())
    use_events = not args.no_events and not args.no_cues and "event_start" in available
    pending_events, events_played, last_cue_time, race_started = [], [], -10.0, False

    def say(name):
        if speaker is not None:
            speaker.say(name)
        else:
            sound, vol_left, vol_right = sounds[name]
            channel.play(sound)
            channel.set_volume(vol_left, vol_right)

    def position():
        return env.retro.data.lookup_value("rank") // 2 + 1
    shown["text"], shown["until"] = "", -1
    quiet = CUES.index("straight") if TONE_MODE else 0
    while True:
        cue = quiet
        if not args.no_cues:
            with torch.no_grad():
                cue = int(policy.act(torch.as_tensor(obs).unsqueeze(0), greedy=True)[0].item())
            if TONE_MODE and cue != env.signal:   # start, stop or switch the tone
                now_s = env.frame_count / FPS_EMULATOR
                name = "silence" if cue == quiet else f"tone {CUES[cue]}"
                if speaker is not None:
                    speaker.say(name)
                elif cue == quiet:
                    tone_channel.stop()
                else:
                    tone_channel.play(sounds[name][0], loops=-1)
                cue_log.append((round(now_s, 2), CUES[cue]))
                shown["text"], shown["until"] = (CUES[cue], 10**9) if cue != quiet else ("", -1)
            if TONE_MODE and cue != quiet:
                last_cue_time = env.frame_count / FPS_EMULATOR   # events wait for silence
            elif not TONE_MODE and cue and env.frame_count - env.last_cue_frame >= env.gap_frames:
                last_cue_time = env.frame_count / FPS_EMULATOR
                if speaker is not None:
                    speaker.say(CUES[cue])
                else:
                    sound, vol_left, vol_right = sounds[CUES[cue]]
                    channel.play(sound)           # a new cue interrupts the previous one
                    channel.set_volume(vol_left, vol_right)
                cue_log.append((round(env.frame_count / FPS_EMULATOR, 2), CUES[cue]))
                shown["text"], shown["until"] = CUES[cue], env.frame_count + round(0.5 * FPS_EMULATOR)
        obs, _, finished, truncated, info = env.step(cue)
        now = info["seconds"]
        if use_events and not race_started and env.retro.data.lookup_value("kart1_speed") > 0:
            race_started = True
            pending_events.append("event_start")
        if info["progress"] > best_progress:
            best_progress, best_progress_time = info["progress"], now
        turned = bool(env.retro.data.lookup_value("isTurnedAround"))
        if turned and not args.no_cues and not args.no_turn_alert and now - last_alert > 2.5:
            last_alert = now
            alerts.append(round(now, 2))
            if speaker is not None:
                speaker.say(TURN_ALERT)
            else:
                sound, vol_left, vol_right = sounds[TURN_ALERT]
                channel.play(sound)
                channel.set_volume(vol_left, vol_right)
        if info["progress"] // 30 > lap:          # 30 checkpoints per lap
            lap = info["progress"] // 30
            lap_times.append(round(info["seconds"] - last_lap_time, 2))
            last_lap_time = info["seconds"]
            if use_events and lap < 5:
                name = "event_final" if lap + 1 == 5 else f"event_lap{lap + 1}"
                if grand_prix and f"{name}_p{position()}" in available:
                    name = f"{name}_p{position()}"
                pending_events = [name]           # only the latest news matters
        # Messages wait for a quiet moment: a cue always has priority.
        if pending_events and now - last_cue_time > 0.4 and not finished:
            name = pending_events.pop(0)
            if name in available:
                say(name)
                events_played.append((round(now, 2), name))
        stuck = now - best_progress_time > args.stuck_seconds
        if finished or truncated or stuck or held["quit"] or (args.test_seconds and now >= args.test_seconds):
            if use_events and finished:
                name = f"event_finish_p{position()}" if grand_prix else "event_finish"
                if name in available:
                    say(name)
                    events_played.append((round(now, 2), name))
                    if speaker is None and not args.test_seconds:
                        time.sleep(sounds[name][0].get_length() + 0.2)   # let it play before closing
            break
    if TONE_MODE and speaker is not None:
        speaker.say("silence")
    final_position = position() if grand_prix else None
    env.close()
    pygame.quit()

    condition = args.screen + ("_nocues" if args.no_cues else "_cues")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result = {
        "player": args.player, "condition": condition, "state": args.state, "time": stamp,
        "checkpoint": str(args.checkpoint), "cue_delay_assumed_s": cue_config.delay,
        "finished": bool(info["finished"]), "race_time_s": round(info["seconds"], 2) if info["finished"] else None,
        "seconds_played": round(info["seconds"], 1), "progress_checkpoints": int(info["progress"]),
        "lap_times_s": lap_times, "time_off_road_share": round(info["off_road_share"], 3),
        "wall_contacts": int(info["wall_hits"]), "quit_early": held["quit"],
        "ended_stuck": bool(stuck and not info["finished"]), "turn_around_alerts": alerts,
        "rear_view_decisions": env.map_replaced,
        "final_position": final_position, "events_played": events_played,
        "cue_mode": cue_config.mode,
        "cues": sum(1 for _, text in cue_log if text != "straight"),
        "cues_per_minute": round(sum(1 for _, text in cue_log if text != "straight") / max(info["seconds"] / 60, 1e-9), 1),
        **reaction_times(cue_log, keys_log),
        "cue_log": cue_log, "key_changes": keys_log,
    }
    path = args.out / f"{args.player}_{condition}_{args.state}_{stamp}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    table = args.out / "attempts.csv"
    new = not table.exists()
    with table.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        if new:
            writer.writerow(["time", "player", "condition", "state", "finished", "race_time_s",
                             "progress", "wall_contacts", "off_road_share", "cues_per_minute", "file"])
        writer.writerow([stamp, args.player, condition, args.state, result["finished"], result["race_time_s"],
                         result["progress_checkpoints"], result["wall_contacts"],
                         result["time_off_road_share"], result["cues_per_minute"], path.name])
    print(json.dumps({k: v for k, v in result.items() if k not in ("cue_log", "key_changes")}, indent=1))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
