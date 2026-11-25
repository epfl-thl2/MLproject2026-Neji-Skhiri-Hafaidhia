# Mario Kart Assist

EPFL Machine Learning project · Screen-based audio assistance for blind and low-vision players.

## Objective

Build an ML system that observes Super Mario Kart (SNES, 1992) and provides short audio steering instructions while the player controls the game. An iPhone mounted in front of the television will supply the live video for the final prototype. Training data will initially come from the Mesen emulator.

The first baseline predicts three classes from a single screen image: **left**, **straight**, and **right**. Its training targets are observed human controller inputs.

```mermaid
flowchart TD
    A[Emulator recordings] --> B[Frame and input export]
    B --> C[Recording manifests]
    C --> D[Baseline CNN training]
    D --> E[Saved model]
    F[iPhone video of TV] --> G[Screen rectification]
    G --> H[Frame preprocessing]
    E --> I[Steering predictor]
    H --> I
    I --> J[Audio cues]
    J --> K[Player]
```

## Week 1 · Standardize the setup

Agree on the settings below before collecting the dataset. Every group member should use the same configuration.

| Setting | Initial choice |
| --- | --- |
| Game | Super Mario Kart (1992), SNES |
| Region | NTSC-US proposed; confirm together |
| Emulator | Mesen 2.1.1 for macOS and Windows |
| Game mode | Time Trial |
| First track | Mario Circuit 1 |
| Character | Mario proposed; confirm together |
| ROM identity | Matching SHA-256 hash on all three computers |
| DSP-1 firmware | Matching file hash if required by the emulator |
| Export frame stride | 6 emulated frames (approximately 10 Hz for NTSC) |

Download the pinned emulator release from [Mesen 2.1.1](https://github.com/SourMesen/Mesen2/releases/tag/2.1.1). Choose the correct OS and CPU architecture. On macOS, install SDL2 with `brew install sdl2`. Keep your game and firmware files outside this Git repository. Compare file hashes across the group.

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

Use Python 3.11 or 3.12 across the group. From the repository root:

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[live]'
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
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

1. Record two or three complete Time Trial races with the agreed settings.
2. Load `scripts/mesen/export_session.lua`. Set `SESSION_ID` to a unique name for the race, such as `amine_mariocircuit1_001`.
3. Start the script during race gameplay and stop it at the finish. Try exporting during replay once the smoke test confirms input playback support. The script writes PNG screenshots and a CSV of observed button states and steering labels to the folder printed in the log.
4. Copy each session's files into a separate folder in `data/raw/`. Keep frames and their manifest together.
5. Manually examine a series of frames and their labels. Confirm direction mapping, frame/input alignment and exclusion of menus before scaling up collection.

The export script is a starter implementation. Verify it in the chosen Mesen release on both operating systems before collecting the full dataset.

See [data/README.md](data/README.md) for the CSV format and naming convention.

```bash
python -m kart_assist inspect --data data/raw --check-images
```

This checks for missing screenshot files, invalid labels and duplicate session/frame pairs, and shows class counts. `--check-images` additionally decodes every screenshot, reports image dimensions and per-session counts, and flags byte-identical images across sessions. Review these flags before training: copied recordings can leak across splits, while identical static frames may be legitimate. Training requires at least two distinct sessions and all three action classes in the training split.

## Train the first model

```bash
python -m kart_assist train --data data/raw --config configs/baseline.toml --output models/baseline.pt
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

## Live camera and audio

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

## Team workflow

| Workstream | Initial responsibility |
| --- | --- |
| Emulator and training data | Recording reproducibility, export and label quality |
| ML model and evaluation | Dataset, baseline, validation and experiments |
| Camera and accessibility | iPhone capture, screen rectification, audio and testing |

Assign one workstream to each teammate. Everyone contributes recordings once the pilot passes.

Keep code in GitHub or EPFL GitLab, and keep recordings in a shared folder. Initialize Git from the project root with `git init`, then add the remote once the group creates it. Use feature branches, run the tests and review changes before merging. Keep session IDs unique and document important configuration changes.

## Current delivery status

Implemented and covered by automated tests: manifest loading and image auditing, session-based splitting, CNN training, checkpoint prediction, held-out evaluation, majority baseline, saved perspective calibration, cue filtering and local latency reporting.

Still requires team data or hardware: the Week 1 cross-platform Mesen/replay checks, frame/input alignment verification, real race collection and model training, iPhone transport selection, camera-domain evaluation, end-to-end latency measurement, and accessibility testing with players. No real-race accuracy or successful player lap completion has been established by the synthetic tests.
