# Setup and usage

This guide installs our project on **Windows**, **Ubuntu** or **macOS** and walks through every step of the pipeline we used, so that you can reproduce the results or train your own models. Run all commands from the repository root with the project environment active.

| Part of the project | Windows | Ubuntu | macOS (Apple Silicon) |
|---|---|---|---|
| Recording races (Mesen + Lua) | yes | yes | yes |
| Data checks, imitation training, evaluation | yes (PowerShell) | yes | yes |
| stable-retro: RL, driving tests, cue models, human play | in **WSL 2** (Ubuntu) | yes | yes |
| Voice packs (`make_cue_voices.py`) | in WSL 2 | yes | yes |

stable-retro has no native Windows build, so on Windows the game environment runs in Ubuntu under WSL 2. On an Intel Mac stable-retro must be compiled from source ([instructions](https://github.com/Farama-Foundation/stable-retro#installation)).

## 1. Install

Supported Python versions: 3.11 or 3.12.

### Ubuntu (22.04 / 24.04), and Ubuntu under WSL 2

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git ffmpeg espeak-ng
git clone git@github.com:epfl-thl2/MLproject2026-Neji-Skhiri-Hafaidhia.git
cd MLproject2026-Neji-Skhiri-Hafaidhia
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[rl,play,voices]"
```

- `ffmpeg` writes the driving-test videos and decodes the natural voices; `espeak-ng` is the fallback voice.
- If your Ubuntu's Python is older than 3.11, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and create the environment with `uv venv .venv --python 3.12`, then `uv pip install -e ".[rl,play,voices]"`.
- PyTorch installs the CPU or CUDA build automatically on Linux. For a specific CUDA version see [pytorch.org](https://pytorch.org/get-started/locally/).

### Windows

1. **Python** for the recording helpers and imitation training: install Python 3.12 from [python.org](https://www.python.org/downloads/windows/) (tick "Add python.exe to PATH"). In PowerShell, from the repository folder:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -e .
   ```
2. **WSL 2 with Ubuntu** for everything that uses stable-retro. In an administrator PowerShell, run `wsl --install`, restart, and open "Ubuntu" from the Start menu ([Microsoft guide](https://learn.microsoft.com/windows/wsl/install)). Windows 11 (or Windows 10 21H2+) shows Linux windows directly (WSLg), which `play_human.py --screen show` and `drive_retro.py --live` need. Then follow the **Ubuntu** steps above inside WSL. The repository can stay on the Windows drive: in WSL it is under `/mnt/c/Users/<you>/...`.
3. **Sound from WSL arrives late** (hundreds of milliseconds). For human tests, play the sound from Windows instead: keep the Windows Python above and run `py scripts\cue_speaker_windows.py` in PowerShell (nothing to install), then add `--windows-audio` to `play_human.py` in WSL.

### macOS (Apple Silicon)

Install [Homebrew](https://brew.sh), then:

```bash
brew install python@3.12 git ffmpeg espeak-ng
git clone git@github.com:epfl-thl2/MLproject2026-Neji-Skhiri-Hafaidhia.git
cd MLproject2026-Neji-Skhiri-Hafaidhia
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[rl,play,voices]"
```

PyTorch uses the Apple GPU (MPS) when available; everything also runs on CPU.

### Exact tested versions

`requirements.txt` pins the versions we used (Python 3.12). To install exactly those instead of the latest compatible ones, replace the `pip install -e ...` line above with:

```bash
pip install -r requirements.txt
```

On Linux this installs the default PyTorch build; for a CPU-only or specific CUDA build, install PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/).

### Optional extras

| Extra | Installs | Needed for |
|---|---|---|
| (base) | torch, numpy, Pillow | data checks, imitation training, evaluation |
| `rl` | gymnasium, stable-retro | RL training, driving tests, cue models |
| `play` | `rl` + pygame | `play_human.py` |
| `voices` | edge-tts | natural voice packs (`--engine edge`, needs ffmpeg and internet) |

Check the installation:

```bash
python -m kart_assist --help
pip install pytest
python -m pytest            # tests needing the game are skipped until section 2 is done
```

## 2. Game files for stable-retro

stable-retro needs the game integration and the ROM. The ROM is not in this repository: use your own copy of **Super Mario Kart (USA)**.

```bash
# integration: memory map, rewards and start states (Time Trial MarioCircuit_M, Grand Prix MarioCircuit_M_50cc, ...)
RETRO=$(python -c "import stable_retro, os; print(os.path.dirname(stable_retro.__file__))")
mkdir -p "$RETRO/data/stable/SuperMarioKart-Snes"
cp -R integration/SuperMarioKart-Snes/. "$RETRO/data/stable/SuperMarioKart-Snes/"

# ROM: put the .sfc file alone in a folder, then
python -m stable_retro.import /path/to/folder/with/the/rom      # prints "Imported 1 games"

# check: drives 10 s and prints lap, speed and position read from memory
python scripts/retro_check.py
```

"Imported 0 games" means a different version of the ROM (it must be the USA one, see `integration/SuperMarioKart-Snes/rom.sha`). The integration is based on [gym-SuperMarioKart-Snes](https://github.com/esteveste/gym-SuperMarioKart-Snes), with the extra start states used in this project.

## 3. Recording races (Mesen)

Demonstrations are recorded in [Mesen 2](https://www.mesen.ca) (Windows, Linux, macOS) with these fixed settings: Super Mario Kart (USA), Time Trial, Mario Circuit 1, Mario, no video filter, overscan top 7 / bottom 8. Check that everyone uses the same ROM (`shasum -a 256 game.sfc` on macOS/Linux, `Get-FileHash game.sfc` in PowerShell).

1. **Smoke test.** Start a race, open *Debug > Script Window*, load `scripts/mesen/smoke_test.lua`, allow script I/O, run it (F5) and press left/right: the log shows the buttons and saves `smoke_test.png` (must be 256 × 224).
2. **Record.** Load `scripts/mesen/export_session.lua`, set `SESSION_ID` to a unique name such as `player1_mariocircuit1_001`, start it at the beginning of the race and stop it at the finish. It saves a screenshot every 6 frames (0.1 s) and a CSV with the buttons held.
3. **Bring the race into the project**, filter it and assign it to a split:
   ```bash
   python scripts/move_session.py player1_mariocircuit1_001  # from Mesen's export folder to data/raw/
   python scripts/filter_sessions.py                         # keeps only frames while the race timer runs -> data/processed/
   python scripts/update_splits.py                           # assigns new races to train / validation / test
   python scripts/update_splits.py --messy <session_id>      # for races with deliberate mistakes
   python -m kart_assist inspect --data data/processed --check-images
   ```
   Commit `data/splits.csv` so that every copy of the repository trains and evaluates on the same split. The format of a recording is described in [data/README.md](data/README.md).

The 48 races we recorded for the report (35 clean, 13 messy) are split 31 / 9 / 8 into train / validation / test.

## 4. Imitation learning

```bash
python -m kart_assist train --data data/processed --config configs/baseline.toml --output models/stack2_all.pt
python -m kart_assist evaluate --checkpoint models/stack2_all.pt --data data/processed --split test
python scripts/compare_runs.py                   # one table of every models/*.metrics.json
```

`configs/baseline.toml` holds the final settings: two stacked frames, square-root class weights, 10 epochs. `configs/experiments/` holds the variants compared in the report (class weighting, label shift to anticipate, 3 stacked frames, an extra hop output). Training selects the epoch with the best validation macro-F1 and saves a `.metrics.json` report next to the checkpoint. Evaluation refuses races the model was trained or selected on.

Other tools:

```bash
python -m kart_assist predict --checkpoint models/stack2_all.pt --image frame.png
python scripts/explain.py --checkpoint models/stack2_all.pt     # Grad-CAM: where the model looks
```

## 5. Driving tests and RL driving (stable-retro)

```bash
python scripts/drive_retro.py --checkpoint models/stack2_all.pt               # one 5-lap Time Trial, video + summary
python scripts/drive_retro.py --checkpoint models/stack2_all.pt --live        # also watch it
python scripts/drive_retro.py --checkpoint models/stack2_all.pt --state MarioCircuit_M_50cc   # Grand Prix
python scripts/drive_retro.py --checkpoint models/stack2_all.pt --delay 0.3   # decisions reach the kart 0.3 s late
python scripts/compare_drives.py                                              # table of all driving tests
```

Outputs go to `runs/drive/`. `--controller stable` adds a hysteresis filter on the steering probabilities (see `src/kart_assist/control.py`).

RL fine-tuning with PPO:

```bash
python scripts/train_rl.py --init models/stack2_all.pt --name driving_rl --minutes 60 --envs 8
python scripts/train_rl.py --init models/stack2_all.pt --name delay02 --delay 0.2 --minutes 45 --envs 16
python scripts/drive_retro.py --checkpoint runs/rl/driving_rl/best.pt
```

The policy starts as the imitation model; a critic is trained alone for the first updates and a KL penalty (`--bc-weight`) keeps early updates close to the imitation policy. Reward: +1 per track checkpoint (150 per race), -0.01 per decision, -0.05 per decision off the road, -0.5 per wall contact (`--turn-penalty` for facing the wrong way). Every `--eval-every` updates the policy drives a full race; the best one is saved as `runs/rl/<name>/best.pt` (`last.pt`, `log.csv` and `evaluations.csv` are saved too). Use about one `--envs` per CPU core.

## 6. Learning the cues

`train_rl.py --cues` trains a cue policy against a simulated player (`src/kart_assist/cues.py`):

| Option | Meaning |
|---|---|
| `--delay`, `--delay-jitter` | the player's reaction time and its variability per cue (seconds) |
| `--cue-cost`, `--cue-gap` | cost of each cue, minimum time between two cues the player hears |
| `--hold-slight/normal/hard`, `--hold-jitter` | word cues: how long the player steers for each level |
| `--hold` | held word cues ("left" until "straight") |
| `--tone`, `--release-delay` | continuous tones; reaction time to a tone stopping |
| `--state A,B,B` | tracks used in training, taken in turn (listing the Grand Prix twice gives it 2/3 of the games) |
| `--eval-states` | tracks of the test races |

Example: the command that produced `cues075_gp`, continuing the earlier run `cues075_long` with Grand Prix-weighted training:

```bash
python scripts/train_rl.py --init runs/rl/cues075_long/best.pt --name cues075_gp --cues --envs 16 --steps 256 \
  --critic-warmup 5 --eval-every 10 --entropy 0.01 --bc-weight 0.02 --lr 3e-5 \
  --state MarioCircuit_M,MarioCircuit_M_50cc,MarioCircuit_M_50cc --eval-states MarioCircuit_M,MarioCircuit_M_50cc \
  --turn-penalty 0.05 --delay 0.75 --cue-gap 1.0 --cue-cost 0.2 --delay-jitter 0.15 --hold-jitter 0.3 --minutes 600
```

Test a cue model with the simulated player, and get a video with the cues as sound:

```bash
python scripts/drive_cues.py --checkpoint models/cues075_gp.pt --speech
python scripts/drive_cues.py --checkpoint models/tone05.pt --state MarioCircuit_M_50cc --seed 2 --delay-jitter 0.1
```

### How the final models were trained

Each run continues the previous one (`runs/rl/<previous>/best.pt`). The scripts in `scripts/rl_chain*.sh` reproduce the multi-stage chains; a stage whose `last.pt` exists is skipped, so a chain can be restarted after an interruption (`DRY=1` prints the commands).

| Run | From | Key options |
|---|---|---|
| `cluster_v1`, `cluster_v2` (`cluster_v2_best.pt`) | `stack2_all.pt` | driving PPO, Time Trial (v2 continues v1) |
| `delay02_v1`, `delay02_v2` | `stack2_all.pt` | driving PPO, `--delay 0.2` |
| `cues03_v1` | `delay02_v1` | `--cues --delay 0.3`, no gap |
| `cues03_gap03` | `cues03_v1` | `--cue-gap 0.3` |
| `cues03_gap05` ... `cues05_gap08_gp` | | `scripts/rl_chain.sh`: gap 0.5 / 0.8 s, then 0.5 s delay, then Grand Prix |
| `cues05_var15` | `cues05_gap08_gp` | `scripts/rl_chain_variability.sh`: player variability |
| `cues075`, `cues075_gap10` | `cues05_var15` | `scripts/rl_chain_reaction.sh`: 0.75 s delay, gap 1.0 s |
| `cues075_long` | `cues075_gap10` | same options, longer run |
| `cues075_gp` | `cues075_long` | the command above |
| `hold03` ... `hold075` | `delay02_v2` | `scripts/rl_chain_hold.sh` (negative result) |
| `tone04`, `tone05` | `delay02_v2` | `scripts/rl_chain_tone.sh` |

## 7. Human tests

```bash
python scripts/play_human.py --checkpoint models/cues075_gp.pt --player NAME --screen show     # see the game
python scripts/play_human.py --checkpoint models/cues075_gp.pt --player NAME --screen blind    # black window
python scripts/play_human.py --checkpoint models/cues075_gp.pt --player NAME --screen blind --no-cues
```

- Arrow keys (or A / D) steer, accelerate is held for you, Esc quits.
- `--state MarioCircuit_M_50cc` for the Grand Prix, `--tones` for beeps instead of words (each beep lasts as long as you should steer), `models/tone05.pt` for continuous tones.
- `--audio-dir audio_cues/f1_basic` adds a race-engineer voice for the start, laps, position and finish, and uses it for the cues of word models.
- The game can switch the lower screen from the course map to a rear view (X or Select). The models only saw the map in training, so by default they keep seeing the last map while the rear view is shown (`--no-keep-map` turns this off; the results count these moments in `rear_view_decisions`).
- `--latency-test` checks your audio delay (press a key, hear a beep); add `--windows-audio` to test the Windows speaker path.
- Results go to `runs/human/`: one JSON per attempt (race and lap times, wall contacts, time off the road, every cue and key change, your median reaction times) and a summary line in `attempts.csv`.

On Windows (WSL), start `py scripts\cue_speaker_windows.py` in PowerShell first and add `--windows-audio`.

A step-by-step play-test protocol is in [PLAYTEST.md](PLAYTEST.md).

### Voice packs

```bash
python scripts/make_cue_voices.py --engine edge --pack f1 --out audio_cues/f1_edge       # Microsoft neural voice, needs internet
python scripts/make_cue_voices.py --engine espeak --pack f1 --out audio_cues/f1_espeak   # offline, robotic
```

`--pack f1` includes the race-engineer messages, with a radio effect (`--plain` to remove it). Chatterbox (`--engine chatterbox`, open model with an emotion level per line) needs its own environment: see the header of `scripts/make_cue_voices.py`.

## 8. Running on a GPU cluster

RL is the expensive part: most of the time is spent running emulators, one per CPU core, while the network updates run on the GPU. We used one V100 GPU with 16 CPU cores and 64 GB of RAM. On the cluster, install as for Ubuntu, copy the integration and ROM (section 2), then inside `tmux`:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one thread per emulator process
python -u scripts/train_rl.py --init models/stack2_all.pt --name driving_rl --envs 16 --steps 256 --minutes 600 2>&1 | tee runs/driving_rl.log
VENV=~/venvs/kart bash scripts/rl_chain_tone.sh                     # or a multi-stage chain
```

`--device auto` (the default) uses the GPU when one is visible. Copy `runs/rl/<name>/` back with `rsync` to test the models locally.
