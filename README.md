# Mario Kart Assist

**Learning audio guidance for blind Super Mario Kart players**
EPFL Machine Learning project (2026) · Youssef Neji, Ghaith Skhiri, Amine Hafaidhia

Racing games are almost entirely visual. We train a model to drive **Super Mario Kart (SNES, 1992)** from the screen, then use reinforcement learning a second time to learn **what to tell a human player, and when**, so that the player can steer without seeing the screen. The player keeps full control: the model only gives audio cues.

```mermaid
flowchart LR
    A[Human races<br/>recorded in Mesen] --> B[Imitation CNN]
    B --> C[RL driving<br/>PPO in stable-retro]
    C --> D[Cue policy<br/>PPO with a simulated,<br/>delayed player]
    D --> E[Audio cues:<br/>words, beeps or tones]
    E --> F[Human player]
```

## How it works

1. **Imitation learning.** A small CNN (155k parameters, two stacked frames) learns left / straight / right from 48 races we recorded on Mario Circuit 1.
2. **RL driving.** PPO fine-tunes it in [stable-retro](https://github.com/Farama-Foundation/stable-retro), rewarded for track progress and penalised for walls and leaving the road. It is also trained with a reaction delay, so it learns to steer early.
3. **Learning the cues.** The cue policy does not steer: it speaks to a **simulated player** who reacts after a delay (with human-like variability). RL learns how often and how early to speak. We compared three designs:
   - **word cues** ("left", "hard right"), each a short steer;
   - **held word cues** ("left" until "straight"), a negative result;
   - **continuous tones**: a low tone in the left ear while you should steer left, a high tone in the right ear for right, silence for straight.
4. **Human tests.** `scripts/play_human.py` runs the game in a window with the screen shown or black, plays the cues, and measures race time, wall contacts and the player's reaction times.

## Main results

Twenty test races per model (10 Time Trial, 10 Grand Prix with 7 opponents), with a simulated player whose reaction time varies:

| Model | Player reacts in | Finished | Median time (TT / GP) | Off-road | Wall hits |
|---|---|---|---|---|---|
| Word cues `cues075_gp` | 0.75 s | **20/20** | 104 / 108 s | 0.60 | 30 |
| Word cues | 0.5 s | 19/20 | 100 / 106 s | 0.56 | 17 |
| Tones `tone05` | 0.5 s | 18/20 | 96 / 101 s | 0.43 | 8 |
| Tones `tone04` | 0.4 s | 19/20 | **95 / 100 s** | **0.38** | **5** |

- Word cues stay reliable at the 0.75 s reaction time measured on a blindfolded sighted player, but need about 30 cues per minute.
- At an equal 0.5 s reaction time, tones roughly halve wall contacts (17 to 8) and cut time off the road from 56% to 43%.
- Driving on its own, the RL model finishes a Time Trial in 77.2 s (our best human race: 74.1 s).

The full method and results are in the project report.

## Repository map

```text
src/kart_assist/      library: data, CNN, training, evaluation, RL environment (rl.py), cue learning (cues.py)
scripts/              command-line tools: recording helpers, RL training, driving tests, human play, voices
scripts/mesen/        Lua scripts to export screenshots and button presses from Mesen
configs/              training configurations (baseline.toml = final imitation settings)
data/splits.csv       fixed train / validation / test assignment of every recorded race
models/               final checkpoints (imitation, RL driving and cue models)
integration/          Super Mario Kart integration for stable-retro (start states, memory map; no ROM)
audio_cues/f1_basic/  ready-made race-engineer voice pack
tests/                unit tests (python -m pytest)
```

| Model in `models/` | What it is |
|---|---|
| `stack2_all.pt` | imitation CNN, the starting point of all RL runs |
| `cluster_v2_best.pt` | RL driving model (77.2 s Time Trial) |
| `cues075_gp.pt` | word-cue model for a player reacting in 0.75 s (default for play tests) |
| `cues03_gap05.pt` | word-cue model (0.3 s) that still uses "slight" cues; good with beeps |
| `cues05_gap08_gp.pt` | word-cue model for 0.5 s |
| `tone04.pt`, `tone05.pt` | continuous-tone models for 0.4 s and 0.5 s |

## Getting started

- **[SETUP.md](SETUP.md)**: installation on Windows, Ubuntu and macOS, and every step of the pipeline (recording, training, RL, cue models, human tests, cluster runs).
- **[PLAYTEST.md](PLAYTEST.md)**: short guide to play blind with our cues and read your results.
- **[data/README.md](data/README.md)**: recording format and naming.

Not included: the game ROM (use your own copy of Super Mario Kart, USA), our raw recordings and the intermediate training runs.
