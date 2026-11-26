# Mario Kart Assist

**Learning to drive Super Mario Kart, then coaching blind and low-vision players**  
EPFL Machine Learning Project (2026)

## Overview

Video games often rely on visual information that blind and low-vision players cannot access. This project trains a model to drive **Super Mario Kart (SNES, 1992)** from the game screen, and then turns the model's driving decisions into short audio instructions such as **"left"**, **"right"** and **"straight"** for a human player who keeps full control of the game.

The model learns in two stages:

1. **Imitation learning.** A convolutional network learns to copy human driving from recorded (frame, controller input) pairs.
2. **Reinforcement learning.** The imitation policy is used as the starting point for an agent that keeps improving by playing the game itself, rewarded for progress along the track.

The resulting policy does not play the game for the user. Its predicted actions are converted into timed audio cues.

## System architecture

```mermaid
flowchart TD
    A[Human gameplay in Mesen] --> B[Frames and controller inputs]
    B --> C[Imitation learning: CNN policy]
    C --> D[RL fine-tuning in stable-retro]
    D --> E[Trained driving policy]
    E --> F[Action probabilities]
    F --> G[Cue policy: confidence and timing]
    G --> H[Audio guidance]
    H --> I[Player]
    J[Optional: iPhone camera of TV] -.-> F
```

The system has three main components:

- **Driving policy:** a CNN that maps a game frame to a driving action, trained first by imitation and then improved with reinforcement learning.
- **Advice layer:** converts the policy's action probabilities into spoken commands or distinct tones, with confidence filtering and controlled repetition so the player is not overwhelmed.
- **Optional camera input:** if time allows, the same policy is fed with iPhone footage of a TV instead of emulator frames.

## Data collection

Demonstrations are recorded in the Mesen 2.2.0 emulator. Each race is recorded as a movie and replayed with a Lua export script that saves screenshots and the controller state for every sampled frame. Initial collection uses Time Trial mode on Mario Circuit 1 with fixed game and emulator settings, so that steering depends only on the track and not on opponents or items.

Players drive naturally, including braking, hopping and releasing the accelerator. The export script records every pressed button, so the action space can be extended beyond steering without re-recording.

Every recording has a unique session identifier. Complete sessions are assigned to training or validation splits to avoid leakage between near-identical consecutive frames. The dataset includes normal driving, steering corrections and recoveries.

## Machine learning approach

### Stage 1: imitation learning (behavioural cloning)

The baseline is a supervised CNN that classifies the steering action (left, straight, right) from a single frame, trained with class-weighted cross-entropy. Additional heads for accelerate and hop can be added from the recorded button data. It is compared against a majority-class baseline on unseen sessions.

This stage is a complete result on its own: its predictions can already drive the advice layer.

### Stage 2: reinforcement learning fine-tuning

The imitation policy initialises an agent trained with PPO in [stable-retro](https://github.com/Farama-Foundation/stable-retro), a Gymnasium interface to retro emulators, using a Super Mario Kart integration. The reward is based on progress along the track, read from game memory. The RL action space matches the imitation model's output so that its weights can be reused. A penalty for diverging too far from the imitation policy can keep early training stable.

Mesen is used for recording demonstrations; stable-retro is used for RL because it can run many game instances in parallel, faster than real time and without a window. Frames from both emulators must match (256 × 224 SNES output) before the imitation weights are reused.

### Stage 3: from policy to advice

The policy's action probabilities are converted into audio cues. An important research question is how far in advance an instruction must be given to account for inference time, audio playback and the player's reaction time.

## Evaluation

| Aspect | Evaluation criteria |
| --- | --- |
| Imitation policy | Accuracy, macro-F1, per-class metrics and confusion matrix on unseen sessions |
| Driving performance | Lap time, lap completion and off-track events when the policy drives (imitation vs. RL) |
| Advice quality | Agreement between cues and good driving; cue timing and frequency |
| Accessibility | Clarity and usefulness of the instructions for players |
| Optional camera | Performance drop on iPhone footage of the TV |

## Technology stack

- Super Mario Kart (SNES, 1992), Mesen 2.2.0 for demonstrations
- stable-retro and a PPO implementation for reinforcement learning
- Python, PyTorch, NumPy and Pillow
- OpenCV for the optional camera pipeline
- Short spoken instructions and audio tones for player feedback

## Project status

The project is in its initial development phase. Milestones, in order:

1. Reproducible demonstration collection and a working imitation baseline.
2. Advice layer driven by the imitation policy.
3. stable-retro environment with a track-progress reward.
4. RL fine-tuning from the imitation policy.
5. Optional: camera-based inference.

## Prototype implementation

The Python prototype lives at the repository root. See the [setup and usage guide](SETUP.md) for installation, Mesen export, training, evaluation and audio assistance. Run the documented commands from the repository root.

The current code implements Stage 1 and the advice layer, with 18 automated tests on synthetic data. The RL stage is not implemented yet. Recordings, ROMs, firmware and trained checkpoints are not included.
