# Play blind with our audio guidance

We trained models that guide a player through Super Mario Kart by sound. This guide lets
you try them yourself: you play with a black screen while a cue model tells you when to
steer. The game runs in stable-retro, in a window drawn by `scripts/play_human.py`.
Accelerate is held for you, so you only steer, with the arrow keys. Every attempt is
measured from the game's memory (race time, lap times, wall hits, time off the road, cues
heard) and saved.

The steps below are written for macOS.

Tested setup: Apple Silicon Mac (M1 or later), Python 3.12. On an Intel Mac, stable-retro has
no ready-made package and must be compiled. On Ubuntu or Windows, install as in
[SETUP.md](SETUP.md) (sections 1 and 2) and use the same commands from step 3 on; on
Windows (WSL), also add `--windows-audio` and start `scripts\cue_speaker_windows.py` first.

## 1. Install (once)

You need [Homebrew](https://brew.sh). In Terminal:

```bash
brew install python@3.12 espeak-ng ffmpeg
git clone git@github.com:epfl-thl2/MLproject2026-Neji-Skhiri-Hafaidhia.git
cd MLproject2026-Neji-Skhiri-Hafaidhia
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[play,voices]"
```

`espeak-ng` is the simple robot voice used when no voice pack is given. `edge-tts` and `ffmpeg`
make the natural race-engineer voice (step 3).

## 2. Game files (once)

stable-retro needs the game integration (memory map and start positions) and the ROM.

**Integration.** The repository has ours in `integration/SuperMarioKart-Snes` (start states
for the Time Trial `MarioCircuit_M` and the 50cc Grand Prix `MarioCircuit_M_50cc`). Copy it
into stable-retro:

```bash
RETRO=$(python -c "import stable_retro, os; print(os.path.dirname(stable_retro.__file__))")
mkdir -p "$RETRO/data/stable/SuperMarioKart-Snes"
cp -R integration/SuperMarioKart-Snes/. "$RETRO/data/stable/SuperMarioKart-Snes/"
```

**ROM.** The ROM is not in the repository. Use your own copy of **Super Mario Kart (USA)**,
the same one you use in Mesen. Put it alone in a folder, then import it:

```bash
python -m stable_retro.import /path/to/folder/with/the/rom
```

It should print `Imported 1 games`. If it imports 0, it's a different version of the ROM
(it must be the USA one).

**Check.**

```bash
python scripts/retro_check.py
```

It drives for 10 seconds and prints lap, speed and position values. No error means the game
side is ready.

## 3. Voices (optional)

Without a voice pack, cues are spoken by espeak-ng ("left", "hard right"...). For the
F1 race-engineer voice (with "Lights out. Go!", lap and position updates, and the finish), the
repository includes a ready-made pack, `audio_cues/f1_basic` (a synthetic radio voice). For a
more natural voice, generate one with Microsoft's neural voices (installed in step 1; needs
internet, under a minute):

```bash
python scripts/make_cue_voices.py --engine edge --pack f1 --out audio_cues/f1_edge
```

Listen to `audio_cues/f1_edge/_demo_all.wav`, then use `--audio-dir audio_cues/f1_edge` instead of
`audio_cues/f1_basic` in the commands below.

Another option is Chatterbox, an open model with more expressive voices (about 2 GB to download,
10 to 20 minutes on a Mac):

Use a **separate** environment, because Chatterbox pins its own versions of torch and numpy:

```bash
python3.11 -m venv ~/venvs/voices     # brew install python@3.11 if missing
source ~/venvs/voices/bin/activate
pip install chatterbox-tts "setuptools<81"
python scripts/make_cue_voices.py --engine chatterbox --pack f1 --out audio_cues/f1_chatter
deactivate
```

`setuptools<81` is needed: with newer versions Chatterbox's watermark module fails to load
(`'NoneType' object is not callable`). Listen to `audio_cues/f1_chatter/_demo_all.wav` to hear
the whole pack. To change a line's words or emotion, see the top of `scripts/make_cue_voices.py`
(`--write-lines`, then `--lines`).

## 4. What the cues mean

Cue models in `models/`:

| Model | Kind | Trained for a player who reacts in | Use |
|---|---|---|---|
| `cues075_gp.pt` | word cues | 0.75 s (measured on a blind player) | **default**: finished 20/20 test races |
| `cues03_gap05.pt` | word cues | 0.3 s | mixes "slight" and normal cues; best with `--tones` (beeps) |
| `cues05_gap08_gp.pt` | word cues | 0.5 s | if you react fast |
| `tone04.pt`, `tone05.pt` | continuous tones | 0.4 s / 0.5 s | see "Continuous tones" below |

Each cue is a **short steer, not "keep turning"**:

- "slight left": tap left for about 0.2 s
- "left": steer left for about 0.4 s, then let go
- "hard left": steer left for about 0.8 s, then let go

Then go back to straight and wait for the next cue. In a long curve you hear "left" several
times in a row (about one per second). That's normal: each one asks for another short steer.
The model mostly says "left" and "right". Mario Circuit 1 is mostly left curves.

**Beeps instead of words** (`--tones`): the same word models, but each cue is one beep that
lasts as long as you should steer (slight 0.2 s, normal 0.4 s, hard 0.8 s). Low beep on the
left = steer left, high beep on the right = steer right. Steer while you hear it.

**Continuous tones** (`tone04.pt`, `tone05.pt`): no words at all. A low tone plays in the
left ear for as long as you should steer left, a high tone in the right ear for right, and
silence means straight. Press when a tone starts, let go when it stops.

With `--audio-dir audio_cues/f1_basic`, a race-engineer voice also gives your lap and position,
"Lights out. Go!" and the finish, also when the steering uses beeps or tones (messages wait
for a quiet moment). The pack is in the repository.

"Wrong way! Turn around." is not from the model. It comes from the game's wrong-way flag:
steer either way until it stops.

## 5. Play

Activate the environment (`source .venv/bin/activate`) and stay in the repository folder.

**Audio delay check** (once). Press a key and you hear a beep. If the beep comes clearly
late, the cues will come late too: try another audio output (wired headphones work best).

```bash
python scripts/play_human.py --checkpoint models/cues075_gp.pt --player NAME --latency-test
```

**The three conditions**, on the 50cc Grand Prix (5 laps, 7 CPU karts). Do them in this order.
Replace `NAME` with any name for your results files:

```bash
# 1. see the screen, hear the cues: learn what the cues mean
python scripts/play_human.py --checkpoint models/cues075_gp.pt --player NAME \
    --state MarioCircuit_M_50cc --screen show --audio-dir audio_cues/f1_basic

# 2. blind, with cues: the real test
python scripts/play_human.py --checkpoint models/cues075_gp.pt --player NAME \
    --state MarioCircuit_M_50cc --screen blind --audio-dir audio_cues/f1_basic

# 3. blind, no cues: the baseline
python scripts/play_human.py --checkpoint models/cues075_gp.pt --player NAME \
    --state MarioCircuit_M_50cc --screen blind --no-cues
```

- Click the game window once so it gets the keys. Then use **← / →** (or A / D) to steer and
  **Esc** to quit. An attempt you quit is still saved.
- A 3-second countdown runs before the start.
- An attempt ends at the finish, after 20 s without progress (`--stuck-seconds`), or after 300 s.
- Useful options: `--show-cue` puts a big arrow on screen with each cue (good in condition 1),
  `--state MarioCircuit_M` for the Time Trial (no opponents), `--tones` for beeps instead of words.
- To hear what a good run sounds like, `--autopilot` lets the simulated player follow the cues.
- Other variants to try (one blind Grand Prix each):
  ```bash
  # beeps, model with slight and normal cues
  python scripts/play_human.py --checkpoint models/cues03_gap05.pt --tones --audio-dir audio_cues/f1_basic \
      --player NAME --state MarioCircuit_M_50cc --screen blind
  # continuous tones
  python scripts/play_human.py --checkpoint models/tone05.pt --audio-dir audio_cues/f1_basic \
      --player NAME --state MarioCircuit_M_50cc --screen blind
  ```
  The results include your reaction times (`reaction_press_median_s`, and for tones
  `reaction_release_median_s`). On a Mac, sound plays directly (no `--windows-audio`).

Do condition 1 two or three times before the blind ones. Then do at least two attempts of each
blind condition.

## 6. Your results

Results go to `runs/human/` (not tracked by git): one `.json` file per attempt with the full
details (race and lap times, wall contacts, time off the road, every cue and key change, your
median reaction times), and `attempts.csv` with one line per attempt.

For reference, our simulated player finishes the Grand Prix in about 108 s with
`cues075_gp` (0.75 s reactions) and about 101 s with `tone05` (0.5 s reactions). Comparing
the blind attempts with and without cues shows how much the guidance helps you.

## Troubleshooting

| Problem | Fix |
|---|---|
| `GameNotFoundError` / `FileNotFoundError` for SuperMarioKart-Snes | The ROM import failed (step 2): check it's the USA version and run the import again |
| `state MarioCircuit_M_50cc not found` | The integration wasn't copied (step 2, `cp -R ...`) |
| `--speech needs --audio-dir or espeak-ng` | `brew install espeak-ng`, or pass `--audio-dir` |
| Keys do nothing | Click the game window so it has the keyboard focus |
| No sound | Check the Mac's output device and volume, then run `--latency-test` |
| `No module named stable_retro` | Activate the venv: `source .venv/bin/activate` |
