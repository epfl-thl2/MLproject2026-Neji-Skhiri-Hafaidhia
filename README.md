# Mario Kart Assist

**Real-time audio guidance for blind and low-vision players**  
EPFL Machine Learning Project (2026)

## Overview

Video games often rely on visual information that can be difficult or impossible for blind and low-vision players to access. This project explores how machine learning can transform the visual information of **Super Mario Kart (SNES, 1992)** into short, actionable audio instructions.

The proposed system uses an iPhone mounted in front of a television to observe gameplay in real time. By analyzing the captured images, it aims to guide the player through the track with instructions such as **“left”, “right” and “straight”**. The player retains full control of the game using the controller.

## System architecture

```mermaid
flowchart TD
    A[Emulator gameplay] --> B[Frames and controller inputs]
    B --> C[Model training]
    C --> D[Trained steering model]
    E[iPhone camera] --> F[Screen rectification and preprocessing]
    F --> G[Real-time inference]
    D --> G
    G --> H[Audio guidance]
    H --> I[Player]
```

The system has three main components:

- **Visual perception:** capture the game screen, correct perspective distortion and preprocess images into a consistent representation.
- **Steering prediction:** use a trained machine learning model to estimate the appropriate steering direction from the observed gameplay.
- **Audio guidance:** translate predictions into short spoken commands or distinct tones, with confidence filtering and controlled repetition to avoid overwhelming the player.

## Data collection

Training data will be generated from recorded gameplay in the Mesen 2 emulator. Each recording will associate game frames with synchronized controller inputs. Initial experiments will focus on Time Trial mode on Mario Circuit 1, using consistent game and emulator configurations.

Every recording will have a unique session identifier. Complete recording sessions will be assigned to independent training and validation splits to reduce information leakage between visually similar consecutive frames. The dataset will include normal driving, steering corrections and recovery situations.

A separate evaluation dataset captured with the iPhone will be used to investigate how well models trained on emulator images generalize to real television footage.

## Machine learning approach

The initial baseline is a supervised convolutional neural network (CNN) trained to classify steering actions into three categories: left, straight and right.

The baseline will use normalized RGB images and class-weighted cross-entropy to address the imbalance between steering actions. Predictions will be evaluated against simple reference methods before investigating more advanced approaches.

Further experiments will explore temporal information across consecutive frames and anticipation of upcoming turns. An important research question is how far in advance an instruction should be delivered to account for camera processing, model inference, audio playback and the player's reaction time.

## Real-world deployment

The final prototype will process video from a fixed iPhone camera viewing the television. Screen rectification will compensate for the camera angle before frames are passed to the model. The live system is designed to rely on visible gameplay information.

The difference between clean emulator images and physical camera recordings is a central challenge. Reflections, lighting, motion blur, display artifacts and camera latency may affect prediction accuracy. We will investigate preprocessing and data augmentation techniques to improve robustness across these conditions.

## Evaluation

The project will be evaluated at both the model and system levels.

| Aspect | Evaluation criteria |
| --- | --- |
| Steering classification | Accuracy, macro-F1, per-class metrics and confusion matrix |
| Generalization | Performance on unseen recording sessions and iPhone-captured gameplay |
| Real-time performance | End-to-end latency and prediction frequency |
| Accessibility | Clarity, timing and frequency of audio instructions |
| Gameplay assistance | Lap completion, off-track incidents and recovery from steering errors |

## Technology stack

- Super Mario Kart (SNES, 1992) and Mesen 2
- Python, PyTorch and NumPy
- OpenCV and Pillow for image and video processing
- Short spoken instructions and audio tones for player feedback

## Project status

The project is in its initial development phase. The first milestone is a reproducible data collection pipeline and a working supervised baseline, followed by camera-based inference and audio guidance. Experimental results and comparisons will be added as the system is evaluated.

## Prototype implementation

The Python prototype is in [`mario-kart-assist/`](mario-kart-assist/). See its [setup and usage guide](mario-kart-assist/README.md) for installation, Mesen export, training, held-out evaluation, camera calibration and audio assistance. Run the documented commands from that folder.

The implementation includes 18 automated tests using synthetic images and video. Real-race model performance, cross-platform Mesen export and iPhone/player testing remain to be validated. Recordings, ROMs, firmware and trained checkpoints are not included.
