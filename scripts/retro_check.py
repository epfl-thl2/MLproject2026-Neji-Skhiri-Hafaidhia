"""Quick check of the Super Mario Kart integration in stable-retro.

Run in the project environment (Linux, WSL or macOS), from the repository root:
    python scripts/retro_check.py

Holds accelerate for about 10 seconds from the default start state, prints the
game values read from memory, and saves a few frames to runs/retro_check/ so
they can be compared with Mesen screenshots.
"""

from pathlib import Path

import numpy as np
from PIL import Image
import stable_retro

OUT = Path(__file__).resolve().parent.parent / "runs" / "retro_check"
SAVE_AT = (0, 60, 240, 480, 600)   # emulated frames (60 per second)
KEYS = ("lap", "current_checkpoint", "lapsize", "kart1_speed", "surface", "currSec", "getGameMode", "rank")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    env = stable_retro.make("SuperMarioKart-Snes", render_mode=None)
    print("Buttons:", env.buttons)
    action = np.zeros(len(env.buttons), dtype=np.int8)
    action[env.buttons.index("B")] = 1   # accelerate only

    obs, info = env.reset()
    print("Frame shape:", obs.shape, "dtype:", obs.dtype)
    total = 0.0
    for frame in range(max(SAVE_AT) + 1):
        if frame in SAVE_AT:
            Image.fromarray(obs).save(OUT / f"frame_{frame:04d}.png")
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if frame % 60 == 0:
            print(f"t={frame / 60:4.1f}s reward_so_far={total:7.2f}  "
                  + "  ".join(f"{k}={info.get(k)}" for k in KEYS))
        if terminated or truncated:
            print("Episode ended at frame", frame)
            break
    env.close()
    print("All game values available:", sorted(info))
    print("Frames saved in", OUT)


if __name__ == "__main__":
    main()
