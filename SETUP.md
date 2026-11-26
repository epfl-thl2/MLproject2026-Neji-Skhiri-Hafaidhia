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

## Train the first model

```bash
python -m kart_assist train --data data/processed --config configs/baseline.toml --output models/baseline.pt
```

The model uses 128 × 112 RGB input images by default, three convolutional blocks, and a three-class output. Weighted cross-entropy addresses class imbalance. The best validation checkpoint is selected using macro-F1. A JSON report contains accuracy, macro-F1, per-class precision/recall/F1, confusion matrix, the training-set majority-class baseline evaluated on validation, and the train/validation session IDs. Checkpoints embed those session IDs, the training configuration and best epoch.

Compare performance against the majority-class baseline and evaluate on complete unseen race sessions. The pilot verifies the pipeline. Its accuracy will depend on the amount and quality of the recordings.

## Evaluate unseen sessions

Keep final test races in a separate directory, outside the directory passed to `train`. Do not tune settings using final test results. Evaluate emulator and camera sessions separately to measure the camera domain gap:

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

## Reinforcement learning stage (after the imitation baseline)

Mesen is used to record demonstrations. RL needs an environment that Python can step through faster than real time, without a window and with many copies in parallel, so the RL stage uses [stable-retro](https://github.com/Farama-Foundation/stable-retro) with a Super Mario Kart integration (a community integration exists: [gym-SuperMarioKart-Snes](https://github.com/esteveste/gym-SuperMarioKart-Snes); it targets an older gym-retro version and will need adapting).

1. **Environment check (do early).** Install stable-retro (Linux or WSL2 on Windows), add the integration and confirm it loads your ROM, returns frames and produces a reward. Integrations usually expect an exact ROM version.
2. **Frame match.** Compare a stable-retro frame with a Mesen screenshot of the same scene. Both must be 256 × 224 and look the same, otherwise imitation weights will not transfer. If they differ, record demonstrations directly in stable-retro instead.
3. **Reward.** Use progress along the track (checkpoint or lap counters in game memory), with a penalty for going backwards or off track.
4. **Action space.** Use the same discrete actions as the imitation model's output, so its weights initialise the RL policy.
5. **Training.** PPO with parallel environments and frame skipping, initialised from the imitation checkpoint. A penalty for diverging from the imitation policy can stabilise early training.
6. **Comparison.** Report lap times and off-track events for the imitation policy and the RL policy driving on their own.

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

Not implemented yet: the stable-retro environment, reward and RL training. Still requires team data or hardware: frame/input alignment verification, real race collection and model training, accessibility testing with players and, optionally, iPhone transport selection and camera-domain evaluation. No real-race accuracy or successful player lap completion has been established by the synthetic tests.
