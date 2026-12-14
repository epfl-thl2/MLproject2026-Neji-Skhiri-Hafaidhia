# Mario Kart Assist

EPFL Machine Learning project · Screen-based audio assistance for blind and low-vision players.

## Objective

Train a model to drive Super Mario Kart (SNES, 1992) from the game screen, then turn its driving decisions into short audio instructions for a blind or low-vision player who keeps full control of the game.

The model learns in two stages: **imitation learning** from recorded human play in Mesen, then **reinforcement learning** fine-tuning in stable-retro, starting from the imitation weights. The first baseline predicts three classes from a single screen image: **left**, **straight**, and **right**. Using iPhone footage of a TV as input is an optional final improvement.

```mermaid
flowchart TD
    A[Mesen recordings] --> B[Frame and input export]
    B --> C[Recording manifests]
    C --> D[Imitation CNN training]
    D --> E[RL fine-tuning in stable-retro]
    E --> F[Driving policy]
    F --> G[Cue policy]
    G --> H[Audio cues]
    H --> I[Player]
    J[Optional: iPhone video of TV] -.-> F
```

## Week 1 · Standardize the setup

Agree on the settings below before collecting the dataset. Every group member should use the same configuration.

| Setting | Initial choice |
| --- | --- |
| Game | Super Mario Kart (1992), SNES |
| Region | NTSC (USA ROM); Mesen SNES region setting left on Auto |
| Emulator | Mesen 2.2.0 for macOS and Windows |
| Game mode | Time Trial |
| First track | Mario Circuit 1 |
| Character | Mario |
| ROM identity | Matching SHA-256 hash on all three computers |
| DSP-1 firmware | Matching file hash if required by the emulator |
| Export frame stride | 6 emulated frames (approximately 10 Hz for NTSC) |
| Overscan (SNES) | Top 7, Bottom 8, Left 0, Right 0 |
| Screenshot size | 256 × 224, verified with `smoke_test.lua` |
| Video filter | None; do not change video settings once collection starts |
| Key mapping | Free choice per person: the scripts record SNES buttons, not keys |

On macOS:

```bash
shasum -a 256 /path/to/game.sfc
```

On Windows PowerShell:

```powershell
Get-FileHash "C:\path\to\game.sfc" -Algorithm SHA256
```

### Acceptance checklist

- [ ] All three computers can start the pinned version of Mesen.
- [ ] ROM hashes and firmware hashes (if applicable) match.
- [ ] Everyone can finish a Time Trial with the agreed track and character.
- [ ] A movie recording made on macOS replays correctly on Windows, or vice versa, with the same race outcome and finishing time.
- [ ] The Lua smoke test succeeds on each computer, including during movie playback.
- [ ] `smoke_test.png` is 256 × 224 on each computer.
- [ ] A Git repository and shared storage folder have been created for the group.

## Repository layout

```text
mario-kart-assist/
├── .gitignore
├── README.md
├── pyproject.toml
├── configs/
│   └── baseline.toml
├── data/
│   ├── README.md
│   ├── raw/                 # Screenshots and manifests (ignored)
│   └── processed/           # Optional derived datasets (ignored)
├── models/                  # Saved checkpoints and metrics (ignored)
├── scripts/mesen/
│   ├── smoke_test.lua
│   └── export_session.lua
├── src/kart_assist/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py
│   ├── labels.py
│   ├── manifest.py
│   ├── preprocessing.py
│   ├── dataset.py
│   ├── model.py
│   ├── evaluation.py
│   ├── telemetry.py
│   ├── training.py
│   ├── inference.py
│   ├── video.py
│   └── audio.py
└── tests/
    ├── test_manifest.py
    ├── test_audio.py
    ├── test_cli.py
    ├── test_evaluation.py
    ├── test_telemetry.py
    ├── test_video.py
    └── test_model.py
```

## Main classes

| Module | Class | Responsibility |
| --- | --- | --- |
| `config.py` | `TrainingConfig` | Training parameters from TOML |
| `labels.py` | `Steering`, `Prediction` | Shared action vocabulary and confidence |
| `manifest.py` | `FrameSample` | One screenshot, action and recording session |
| `preprocessing.py` | `FramePreprocessor` | Convert images to normalized RGB tensors |
| `dataset.py` | `SteeringDataset` | Load frame/action pairs for PyTorch |
| `model.py` | `SteeringCNN` | Predict three steering classes |
| `inference.py` | `SteeringPredictor` | Load a trained checkpoint and predict from an image |
| `video.py` | `VideoSource` | Read camera, stream or video-file frames |
| `video.py` | `ScreenRectifier` | Correct TV perspective using manually calibrated corners |
| `audio.py` | `CuePolicy` | Filter uncertain predictions and limit repeated cues |
| `audio.py` | `TonePlayer`, `WavCuePlayer` | Play brief tones or prerecorded spoken commands |

The training module handles training, class weights, validation metrics and checkpoint saving. The manifest module splits by recording session to prevent neighboring frames from the same race appearing in both training and validation.

## Python environment

Use Python 3.11, 3.12 or 3.13 across the group (tests verified on 3.13). From the repository root:

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[live]'
```

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[live]"
```

The `live` extra installs OpenCV and sounddevice. For training only, use `python -m pip install -e .`. The default device selection uses CUDA when available, Apple MPS when available, and otherwise CPU. Set `device = "cpu"` in `configs/baseline.toml` if hardware acceleration causes problems.

Check the installation:

```bash
python -m kart_assist --help
python -m unittest discover -s tests -v
```

The tests cover synthetic training and checkpoint reload, held-out evaluation and leakage rejection, metrics, image auditing, cue stability, calibration, camera disconnection, and silent inference on a generated video. Synthetic tests verify the pipeline; they do not establish gameplay accuracy.

## Mesen smoke test

1. Open the game in Mesen and enter a race.
2. Open the Lua scripting window, load `scripts/mesen/smoke_test.lua`, and enable script I/O for this script.
3. Start the script with F5 and press left, right and the accelerator.
4. Check that the script log reports the pressed buttons and the path to `smoke_test.png`.
5. Open the saved screenshot and confirm that it displays the expected game screen.

Run the same test during movie playback to verify that recorded controller inputs are visible to the Lua API. The script uses the [Mesen 2 Lua API](https://github.com/SourMesen/Mesen2/blob/master/UI/Debugger/Documentation/LuaDocumentation.json).

## Data collection pilot (after Week 1)

1. Record two or three complete Time Trial races with the agreed settings. Drive naturally: there is no need to hold the accelerator at all times. The export records every pressed button in `pressed_buttons`, so accelerate, brake and hop can become extra outputs later without re-recording.
2. Load `scripts/mesen/export_session.lua`. Set `SESSION_ID` to a unique name for the race, such as `amine_mariocircuit1_001`.
3. Start the script during race gameplay and stop it at the finish. Try exporting during replay once the smoke test confirms input playback support. The script writes PNG screenshots and a CSV of observed button states and steering labels to the folder printed in the log.
4. Move each session's files into `data/raw/<session_id>/` with `python scripts/move_session.py <session_id>`. It finds Mesen's export folder, moves the manifest and screenshots, and checks that they match.
5. Run `python scripts/filter_sessions.py`. It copies each new session to `data/processed/<session_id>/`, keeping only frames where the race timer is running (no countdown, no finish screen). `data/raw/` is never modified; use `--force` to rebuild everything after changing the filter.
6. Manually examine a series of frames and their labels. Confirm direction mapping, frame/input alignment and exclusion of menus before scaling up collection.

The export script is a starter implementation. Verify it in the chosen Mesen release on both operating systems before collecting the full dataset.

See [data/README.md](data/README.md) for the CSV format and naming convention.

```bash
python -m kart_assist inspect --data data/processed --check-images
```

This checks for missing screenshot files, invalid labels and duplicate session/frame pairs, and shows class counts. `--check-images` additionally decodes every screenshot, reports image dimensions and per-session counts, and flags byte-identical images across sessions. Review these flags before training: copied recordings can leak across splits, while identical static frames may be legitimate. Training requires at least two distinct sessions and all three action classes in the training split.

## Train, validation and test split

Every session belongs to exactly one split, recorded in `data/splits.csv` (kept in git so the whole team uses the same split):

```
session_id,split,driver,style
neji_mariocircuit1_001,train,neji,clean
neji_mariocircuit1_005,validation,neji,messy
```

- **train**: used to fit the model.
- **validation**: used to pick the best epoch and compare runs.
- **test**: never used during training. Scored only with `evaluate --split test`, a few times, for the final numbers.

Splits are assigned by a fixed rule, not by hand: within each driver and style, races take turns through *train, validation, train, test, train, train* (about 67 / 17 / 17%). A session never changes split once assigned, so runs stay comparable as data grows. `style` is `clean` or `messy` (deliberate off-track or wall hits), so results can be reported per style.

### Each time you add races

```bash
python scripts/move_session.py <session_id>          # once per new race
python scripts/filter_sessions.py                    # builds data/processed for new races
python scripts/update_splits.py                      # assigns new races (all clean)
python scripts/update_splits.py --messy <session_id> # instead, for races with deliberate mistakes
git add data/splits.csv && git commit -m "Add sessions to splits"
```

Teammates pull the updated `data/splits.csv` before training. Training refuses to run if a session in the data folder is missing from the file.

## Train the first model

```bash
python -m kart_assist train --data data/processed --config configs/baseline.toml --output models/baseline.pt
```

With `configs/baseline.toml`, training reads `data/splits.csv`: train sessions are fitted, validation sessions select the best epoch, and test sessions are left out. The report adds `validation_by_style` (scores of the best epoch on clean and messy races separately) and lists the excluded test sessions. Without `--config`, a random 20% session split is used instead.

To continue from an earlier model instead of a random one (a warm start), add `--init`:

```bash
python -m kart_assist train --data data/processed --config configs/baseline.toml --init models/baseline_v2.pt --output models/v3.pt
```

Training refuses a starting model that was trained on any current validation or test race (directly or through the model it started from), or that used a test race to pick its epoch. `--output` must be a new file. Use warm starts for quick updates after adding races; train from scratch when comparing settings, so differences come from the change being tested.

### Experiments: class weights and label shift

Two settings in the training configuration change what the model learns:

- `class_weighting`: `"inverse"` (default) weights each class by its inverse frequency; `"sqrt"` is gentler (fewer false turns); `"none"` uses equal weights.
- `label_shift`: pair each screenshot with the input made this many sampled frames later (1 = 0.1 s). The model then predicts the upcoming input, which is what timed audio advice needs. Evaluation applies the same shift automatically.

`configs/experiments/` holds one config per combination (`inverse` or `sqrt`, shift 0 to 3); `baseline_v2` is the `inverse`, shift 0 reference. Run them all from scratch and compare:

```powershell
Get-ChildItem configs\experiments\*.toml | ForEach-Object { python -m kart_assist train --data data\processed --config $_.FullName --output "models\$($_.BaseName).pt" }
python scripts/compare_runs.py
```

`compare_runs.py` prints one table of every `models/*.metrics.json`, sorted by validation macro-F1, with per-class F1, right-turn precision and clean/messy scores. Differences below about 0.02 are within run-to-run noise.

A third setting, `frame_stack` (1 to 4), gives the model the last screenshots, 0.1 s apart, stacked together, so it can see motion (speed, rotation, being stuck). The first frames of a race are padded by repeating the earliest one. Stacked models must receive one frame per 0.1 s at prediction time, which the driving test and the live assistant do. Training reads 2 to 3 times more images, so it takes longer. `configs/experiments/sqrt_shift0_stack2.toml` and `sqrt_shift0_stack3.toml` compare stacking against `sqrt_shift0`.

`frame_stack = 2` with `sqrt` weights is now the reference (`configs/baseline.toml`): offline it ties `sqrt_shift0`, but in the driving test it finished 5 laps in 1:34.9 instead of 2:37.1 (the single-frame model got stuck on a pipe).

`predict_hop = true` adds a second output: the probability that the player presses **R or L** (hop / power slide) in that frame. Steering stays a three-class output, so hop models load into all existing tools and warm-starting from a steering-only model works (only the hop layer starts fresh). `hop_loss_weight` (default 1.0) balances the two losses. Reports gain a `hop` block (precision, recall, F1 for "hop"). The driving test presses R when the hop probability is above 0.5.

```bash
python -m kart_assist train --data data/processed --config configs/experiments/stack2_hop.toml --output models/stack2_hop.pt --init models/sqrt_shift0_stack2.pt
python scripts/drive_retro.py --checkpoint models/stack2_hop.pt          # WSL
```

### Where the model looks

```bash
python scripts/explain.py --checkpoint models/sqrt_shift0.pt                 # 12 frames per validation race
python scripts/explain.py --checkpoint models/sqrt_shift0.pt --mistakes      # only frames it gets wrong
python scripts/explain.py --checkpoint models/sqrt_shift0.pt --split test --per-race 16
```

Grad-CAM heat maps colour in red the areas that pushed the model toward its answer. Results go to `runs/explain/<model>/`: image sheets, `attention.csv` per frame, and `summary.json` with the share of attention on the kart, the road view and the map, compared with each region's size on screen (`attention_vs_size`). A high value on the kart suggests the model copies the kart's lean rather than reading the road. Heat maps are approximate (a coarse grid): read them as "roughly where".

The model uses 128 × 112 RGB input images by default, three convolutional blocks, and a three-class output. Weighted cross-entropy addresses class imbalance. The best validation checkpoint is selected using macro-F1. A JSON report contains accuracy, macro-F1, per-class precision/recall/F1, confusion matrix, the training-set majority-class baseline evaluated on validation, and the train/validation session IDs. Checkpoints embed those session IDs, the training configuration and best epoch.

Compare performance against the majority-class baseline and evaluate on complete unseen race sessions. The pilot verifies the pipeline. Its accuracy will depend on the amount and quality of the recordings.

## Evaluate unseen sessions

Score the test races of the splits file (do not tune settings using these results):

```bash
python -m kart_assist evaluate --checkpoint models/baseline.pt --data data/processed --split test --output runs/test-evaluation.json
```

The report includes `per_style` scores. Races kept in separate directories can also be evaluated directly, for example to measure the camera domain gap:

```bash
python -m kart_assist evaluate --checkpoint models/baseline.pt --data data/test-emulator --output runs/emulator-evaluation.json
python -m kart_assist evaluate --checkpoint models/baseline.pt --data data/test-camera --output runs/camera-evaluation.json
```

Both commands require labeled manifests. Reports include aggregate and per-session metrics plus a baseline that always predicts the most common **training** class. Confusion-matrix rows are actual labels; columns are predictions, in `left, straight, right` order. Macro-F1 averages all three classes, assigning zero to undefined class scores.

Evaluation rejects session IDs used for training **or validation/model selection**. `--allow-overlap` permits diagnostic checks on these sessions or older checkpoints without provenance; such reports are marked `held_out: false`. New IDs alone cannot prove independence: do not rename or copy existing races into the test set. Older checkpoints still support prediction, but need retraining to record provenance and the majority baseline.

## Make a prediction

```bash
python -m kart_assist predict --checkpoint models/baseline.pt --image data/raw/example/frame.png
```

Example output format:

```json
{"steering": "left", "confidence": 0.83}
```

## Live camera and audio (optional, last improvement)

The initial inference pipeline runs on a computer and accepts a camera device index, video file, or OpenCV-compatible stream URL. The iPhone-to-computer transport method still needs to be selected and tested with the team's hardware.

For a webcam or connected camera:

```bash
python -m kart_assist live --checkpoint models/baseline.pt --source 0
```

To test using a recorded video:

```bash
python -m kart_assist live --checkpoint models/baseline.pt --source path/to/video.mp4 --silent
```

Pass the four TV corners in normalized image coordinates (top-left, top-right, bottom-right, bottom-left) to rectify the screen. Measure the corners in the actual camera frame. The numbers here are examples.

```bash
python -m kart_assist live --checkpoint models/baseline.pt --source 0 --corners 0.10 0.15 0.90 0.15 0.90 0.85 0.10 0.85
```

Save a reusable calibration and inspect a rectified preview before using the camera. Obtain `camera-frame.png` from the actual camera framing; the coordinates below remain examples:

```bash
python -m kart_assist calibrate --image camera-frame.png --corners 0.10 0.15 0.90 0.15 0.90 0.85 0.10 0.85 --output runs/screen.json --preview runs/screen-preview.png
python -m kart_assist live --checkpoint models/baseline.pt --source 0 --calibration runs/screen.json --stable-frames 2 --metrics runs/live-metrics.json
```

Recalibrate if the phone or television moves. `--calibration` and inline `--corners` are mutually exclusive. The preview should contain the full game screen in the correct orientation.

Live mode now requires two consecutive confident predictions for the same direction by default. `--stable-frames 1` restores immediate cues. This reduces flicker at the cost of roughly one prediction interval of delay; assess the tradeoff with players. `--min-interval` and `--repeat-interval` control changed and repeated cue spacing. Low-confidence predictions reset the stability counter without bypassing repeat cooldowns.

`--metrics` writes total prediction/cue counts and mean, median, p95 and maximum processing time when playback ends or you press Ctrl+C. Latency statistics cover the most recent 10,000 predictions, from rectification through cue dispatch. They **exclude camera exposure, stream buffering/transport, and physical audio playback delay**; measure camera-to-audio latency separately with the real setup. A disconnected live source reports an error; a video file ends normally at EOF.

By default, directions are communicated as short tones with different pitches. For spoken instructions, place short `left.wav`, `straight.wav` and `right.wav` files (16-bit PCM WAV) in a local `audio_cues/` folder and add `--audio-dir audio_cues`. Use `--silent` to check cue timing with console output. Adjust the confidence threshold and prediction rate with `--confidence` and `--hz`.

## Evaluation and research priorities

- Measure accuracy, macro-F1, and per-class precision or recall as the baseline evolves.
- Compare performance on unseen emulator sessions and physical iPhone camera recordings. Perspective, glare, lighting, blur and latency can change the input distribution.
- Investigate whether predicting an upcoming steering action improves instruction timing compared with predicting the current action.
- Measure camera-to-audio latency.
- With player feedback, evaluate lap completion, time, off-track events, recovery and instruction comprehension.

## Reinforcement learning stage

Mesen is used to record demonstrations; RL runs in [stable-retro](https://github.com/Farama-Foundation/stable-retro) (Linux or WSL2) with the [gym-SuperMarioKart-Snes](https://github.com/esteveste/gym-SuperMarioKart-Snes) integration, state `MarioCircuit_M` (Time Trial). Its frames match Mesen pixel for pixel after a colour correction that `kart_assist.rl` applies, so imitation weights transfer.

- **Environment** (`src/kart_assist/rl.py`, `KartEnv`): one decision every 6 frames (0.1 s, as in training), accelerator always held, actions = left / straight / right (× hop for hop models). The observation is the same preprocessed, stacked image the imitation model sees.
- **Reward**: +1 per track checkpoint passed (30 per lap, 150 per race), −0.01 per decision (finish sooner), −0.05 per decision off the road, −0.5 per wall hit. An episode ends after 5 laps, 5 s without progress, or 150 s.
- **Training** (`scripts/train_rl.py`): PPO with parallel games. The policy starts from the imitation checkpoint, the value estimate is trained alone for the first updates (`--critic-warmup`), and a penalty (`--bc-weight`) keeps the policy close to the imitation model so it improves instead of forgetting. Every few updates the policy drives one full race greedily; the best race (finished, then fastest) is saved.

```bash
# in WSL, project venv active
uv pip install gymnasium   # once, if missing
python scripts/train_rl.py --init models/sqrt_shift0_stack2.pt --name stack2_rl --minutes 120 --envs 8
python scripts/drive_retro.py --checkpoint runs/rl/stack2_rl/best.pt
```

Outputs go to `runs/rl/<name>/`: `best.pt` and `last.pt` (normal checkpoints, usable by every other tool), `log.csv` (losses per update) and `evaluations.csv` (greedy race progress, time, off-road share, wall hits). Use as many `--envs` as CPU cores; on a cluster node, 16 to 20.

## Compute resources

The imitation baseline (about 155k parameters, 128 × 112 inputs, under 100k frames) trains on a laptop CPU. GPU access is needed for the RL stage, where most of the cost is running emulator instances in parallel.

Request through the course TAs (Izar, SCITAS's GPU cluster for courses):

| Resource | Per job | Why |
| --- | --- | --- |
| GPU | 1 × V100 (32 GB) | PPO updates and imitation experiments; the model is small, so one GPU is enough |
| CPU cores | 16–20 | One emulator instance per core for parallel environments |
| RAM | 32–64 GB | Parallel environments and rollout buffers |
| Storage | about 50 GB | Demonstrations, checkpoints and logs |
| Total budget | about 150–200 GPU-hours until the deadline | Roughly 20–30 RL runs of 10–20 M frames each, plus imitation experiments |

These are estimates. Measure the environment's frames per second during the environment check and update this table.

## Team workflow

| Workstream | Initial responsibility |
| --- | --- |
| Emulator and training data | Recording reproducibility, export and label quality |
| ML model and evaluation | Dataset, baseline, validation and experiments |
| RL and advice | stable-retro environment, reward, RL training, audio cues and player testing |

Assign one workstream to each teammate. Everyone contributes recordings once the pilot passes.

Keep code in GitHub or EPFL GitLab, and keep recordings in a shared folder. Initialize Git from the project root with `git init`, then add the remote once the group creates it. Use feature branches, run the tests and review changes before merging. Keep session IDs unique and document important configuration changes.

## Current delivery status

Implemented and covered by automated tests: manifest loading and image auditing, session-based splitting, CNN training, checkpoint prediction, held-out evaluation, majority baseline, saved perspective calibration, cue filtering and local latency reporting.

Also implemented: label shift, frame stacking, hop output, Grad-CAM explanations, the stable-retro driving test and PPO fine-tuning (`scripts/train_rl.py`). Still requires team data or hardware: frame/input alignment verification, real race collection and model training, accessibility testing with players and, optionally, iPhone transport selection and camera-domain evaluation. No real-race accuracy or successful player lap completion has been established by the synthetic tests.

## Driving with a reaction delay

Advice only helps if it still works when the player reacts late. `--delay D` makes each decision reach the kart D seconds after it is made (the kart keeps doing the previous action meanwhile):

```bash
for d in 0.2 0.3 0.5 1.0; do python scripts/drive_retro.py --checkpoint models/stack2_all.pt --delay $d --no-video; done
python scripts/compare_drives.py
```

Results go to `runs/drive/raw_delay<D>s/`, and the summary records `delay_seconds`. In the video, the bottom line shows the decision made now and, after `applied:`, the one acting on the kart. Compare models trained with `label_shift` 0 to 3 at the same delays to see which training anticipates best.

## Learning the cues (RL with a simulated player)

`train_rl.py --cues` trains the advice itself. Every 0.1 s the model chooses a cue: nothing, slight / normal / hard left or right. A simulated player hears it, reacts after `--delay` seconds, holds the direction (`--hold-slight` 0.2 s, `--hold-normal` 0.4 s, `--hold-hard` 0.8 s) and goes back to straight; accelerate is always held. The reward is the usual progress reward minus `--cue-cost` per cue, so the model learns few cues, given early enough for the player's reaction time (code: `src/kart_assist/cues.py`).

The model reuses the driving model's image network, plus a small input saying what was already said and what the player is doing. It starts by cueing what that driving model would do ("slight left" when it would steer left), then RL changes the cues. Train in steps of delay, each continuing the previous cue model:

```bash
python scripts/train_rl.py --init runs/rl/delay02_v1/best.pt --cues --delay 0.3 --name cues03_v1   --minutes 45 --envs 16 --steps 256 --critic-warmup 5 --eval-every 10 --bc-weight 0.1 --lr 3e-5
python scripts/train_rl.py --init runs/rl/cues03_v1/best.pt --cues --delay 0.5 --name cues05_v1 ...
```

Test races print the number of cues per minute next to the race time. To watch and hear a cue model (video with the model's own cues as speech or tones; the simulated player drives):

```bash
python scripts/drive_cues.py --checkpoint runs/rl/cues05_v1/best.pt --speech
```

## Playing with the cues (human tests)

`scripts/play_human.py` lets a person play while a cue model talks: the screen shown, blind with cues, or blind without cues. Every attempt is measured and saved in `runs/human/`. The full instructions for teammates on macOS (install, game files, voices, the three conditions, sending results) are in [PLAYTEST.md](PLAYTEST.md). The cue models to test are in `models/`: `cues075_long.pt` (player reacting in about 0.75 s) and `cues05_gap08_gp.pt` (0.5 s).

On Windows with WSL, sound from WSL arrives late. Play it from Windows instead: run `py -3.13 scripts\cue_speaker_windows.py` in PowerShell and add `--windows-audio` to `play_human.py`.

Voices: `scripts/make_cue_voices.py` builds a voice pack (`--engine chatterbox --pack f1` for the race-engineer voice, with a separate emotion level per line), used with `--audio-dir`. Without a pack, cues use espeak-ng.

## Compare raw and stabilized steering

The optional `SteeringController` filters the model's three steering probabilities
before sending buttons to stable-retro. It does not detect obstacles, check whether
straight is safe, or change the trained weights. The original argmax controller
remains the default (`--controller raw`). Hop and accelerator behavior are unchanged.

Run the same checkpoint and start state with both modes in the team's working
stable-retro environment:

```bash
python scripts/drive_retro.py --checkpoint models/sqrt_shift0_stack2.pt --state MarioCircuit_M --controller raw
python scripts/drive_retro.py --checkpoint models/sqrt_shift0_stack2.pt --state MarioCircuit_M --controller stable
```

Outputs are separated into `runs/drive/raw/` and `runs/drive/stable/`. Each contains
`<model>.summary.json`, `<model>.decisions.csv`, and (unless `--no-video`) a video.
Repeated runs in the same directory overwrite that model's outputs: use a distinct
`--out` directory for each parameter setting or starting condition.

The initial, untuned controller settings are:

| Option | Default | Meaning |
| --- | --- | --- |
| `--enter-margin` | 0.12 | Start a turn only when its probability exceeds straight by this amount |
| `--exit-margin` | 0.03 | Release a turn when its advantage over straight falls to this amount or below |
| `--reversal-margin` | 0.15 | Require the opposite turn to exceed the current turn by this amount before directly reversing; it must also pass the entry rule |
| `--smoothing-seconds` | 0 | Optional probability EMA time constant; zero disables smoothing |
| `--reset-gap-seconds` | 0.5 | Clear controller history after a longer gap between decisions |

Hysteresis means a turn needs stronger evidence to begin than to continue.
Smoothing adds delay, so it is off by default. For an explicit experiment:

```bash
python scripts/drive_retro.py --checkpoint models/sqrt_shift0_stack2.pt --controller stable --smoothing-seconds 0.1 --out runs/drive/stable_smooth_01
```

Decision CSVs include raw `p_left`, `p_straight`, `p_right`, filtered probabilities,
`raw_action`, `executed_action`, simulated `time_s`, hop, surface and progress.
The legacy `action` column means executed action. `confidence` is the model's
original probability for the executed action, which can differ from the raw
winner's `raw_confidence`; it is not a probability that the action is safe. Video
labels display the executed action, `p(exec)`, and raw action.

Summaries record the controller settings, intervention count, raw/executed action
changes and direct left-to-right or right-to-left reversals. Reversals separated
by straight are not counted as direct reversals. Raw predictions logged during a
stable run are predictions on that run's visited states, not a reconstruction of
what a separate raw-controller race would have done.

Compare completion, progress, race time, off-road/wall time, wall contacts and
reversals together. Fewer reversals do not establish better driving. Wall contacts
are not a validated pipe-collision counter. Evaluate several starting situations
and tune on development runs, not the held-out final test. No gameplay improvement
is claimed by the synthetic controller tests.
