"""Reinforcement learning environment and policy for Super Mario Kart in stable-retro.

The environment gives the model exactly what it saw during imitation training:
screenshots converted to Mesen's colours, resized the same way, stacked like
the checkpoint expects, one decision every 6 emulated frames (0.1 s).

Requires stable-retro with the SuperMarioKart-Snes integration (Linux / WSL).
"""

from collections import deque
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from PIL import Image
import torch
from torch import nn

from kart_assist.model import SteeringCNN
from kart_assist.preprocessing import FramePreprocessor

GAME = "SuperMarioKart-Snes"
FRAMES_PER_DECISION = 6
FPS_EMULATOR = 60.0988    # SNES NTSC frames per second
LAPS = 5
ROAD = {0x40, 0x1E, 0x46, 0x16, 0x10, 0x14, 0x1A}   # road, start line, dirt road, boost, jump, ? box, coin
WALL = {0x80, 0x82, 0x84}
STEERING = ("left", "straight", "right")
LOWER_SCREEN = 115   # first row of the lower screen (course map, or the rear view after X / Select)
VIEW_CHANGE = 30     # mean pixel change of the lower screen that means it switched view


def mesen_colours(frame: np.ndarray) -> np.ndarray:
    """Expand SNES colours like Mesen does ((c << 3) | (c >> 2)); stable-retro uses c << 3."""
    return frame + (frame >> 5)


def progress(info: dict) -> int:
    """Checkpoints passed since the start line (lapsize per lap)."""
    return info["current_checkpoint"] + (info["lap"] - 128) * info["lapsize"]


@dataclass
class RewardConfig:
    """Reward terms per decision (0.1 s) and episode limits of KartEnv."""
    checkpoint: float = 1.0        # per checkpoint passed (150 for a full race)
    time: float = -0.01            # per decision, so finishing sooner pays
    off_road: float = -0.05        # per decision spent off the road
    wall_hit: float = -0.5         # per new wall contact
    turned_around: float = 0.0     # per decision spent facing the wrong way (e.g. -0.05)
    stuck_seconds: float = 5.0     # end the episode after this long without progress
    max_seconds: float = 150.0     # time limit for one episode


class KartEnv(gym.Env):
    """One Super Mario Kart race as a Gymnasium environment.

    Actions: steering index (0 left, 1 straight, 2 right), or with hop=True,
    steering * 2 + hop (hop = hold R). Accelerate is always held.
    Observations: float32 array (3 * frames, height, width), values 0..1.

    delay (seconds): each action reaches the kart that long after it is chosen,
    like a player reacting to advice. Until then the previous action continues
    (at the start: accelerate straight). 0 = no delay, the original behaviour.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, state: str = "MarioCircuit_M", frames: int = 2, hop: bool = False,
                 width: int = 128, height: int = 112, reward: RewardConfig | None = None,
                 render_mode: str | None = None, delay: float = 0.0, keep_map: bool = False) -> None:
        import stable_retro

        if not 0 <= delay <= 5:
            raise ValueError("delay must be between 0 and 5 seconds")
        self.delay_frames = round(delay * FPS_EMULATOR)
        torch.set_num_threads(1)   # one game per process: avoid oversubscribing CPU cores
        self.retro = stable_retro.make(GAME, state=state, render_mode=render_mode)
        self.buttons = self.retro.buttons
        self.frames, self.hop = frames, hop
        self.preprocess = FramePreprocessor(width, height)
        self.reward_config = reward or RewardConfig()
        self.action_space = gym.spaces.Discrete(6 if hop else 3)
        self.observation_space = gym.spaces.Box(0.0, 1.0, (3 * frames, height, width), np.float32)
        self.history = deque(maxlen=frames)
        self.on_frame = None   # optional callback(frame, frame_count) for every emulated frame
        # The models were trained with the course map in the lower screen. If the game shows
        # the rear view instead, keep_map gives the model the last map it saw.
        self.keep_map = keep_map
        self.map_view = None
        self.map_replaced = 0

    def _with_map(self, frame: np.ndarray) -> np.ndarray:
        lower = frame[LOWER_SCREEN:].astype(np.int16)
        if self.map_view is None or np.abs(lower - self.map_view).mean() < VIEW_CHANGE:
            self.map_view = lower
            return frame
        self.map_replaced += 1
        frame = frame.copy()
        frame[LOWER_SCREEN:] = self.map_view.astype(frame.dtype)
        return frame

    def _observe(self, frame: np.ndarray) -> np.ndarray:
        if self.keep_map:
            frame = self._with_map(frame)
        self.history.append(self.preprocess(Image.fromarray(mesen_colours(frame))))
        stack = list(self.history)
        stack = [stack[0]] * (self.frames - len(stack)) + stack
        return torch.cat(stack).numpy()

    def _buttons(self, action: int) -> np.ndarray:
        steer, hop = (action // 2, action % 2) if self.hop else (action, 0)
        pressed = np.zeros(len(self.buttons), dtype=np.int8)
        pressed[self.buttons.index("B")] = 1
        if STEERING[steer] != "straight":
            pressed[self.buttons.index(STEERING[steer].upper())] = 1
        if hop:
            pressed[self.buttons.index("R")] = 1
        return pressed

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        frame, _ = self.retro.reset()
        frame, _, _, _, info = self.retro.step(np.zeros(len(self.buttons), dtype=np.int8))
        self.history.clear()
        self.map_view, self.map_replaced = None, 0
        self.frame_count = 0
        self.pending = deque()                 # (frame when it takes effect, buttons)
        self.applied = self._buttons(2 if self.hop else 1)   # accelerate straight, no hop
        self.progress = self.best_progress = progress(info)
        self.decisions = self.since_progress = 0
        self.on_wall = False
        self.off_road_decisions = self.wall_hits = self.turned_decisions = 0
        return self._observe(frame), {"progress": self.progress}

    def step(self, action):
        self.pending.append((self.frame_count + self.delay_frames, self._buttons(int(action))))
        return self._advance(self._delayed_buttons)

    def _delayed_buttons(self) -> np.ndarray:
        """Buttons for the current frame: the latest action whose delay has passed."""
        while self.pending and self.pending[0][0] <= self.frame_count:
            self.applied = self.pending.popleft()[1]
        return self.applied

    def _advance(self, buttons_now):
        """Play one decision (6 frames) with buttons_now() per frame; return the step result."""
        cfg = self.reward_config
        off_road = False
        wall_hit = False
        turned = False
        for _ in range(FRAMES_PER_DECISION):
            frame, _, _, _, info = self.retro.step(buttons_now())
            self.frame_count += 1
            if self.on_frame is not None:   # e.g. a video writer
                self.on_frame(frame, self.frame_count)
            surface = info["surface"]
            on_wall = surface in WALL
            wall_hit |= on_wall and not self.on_wall
            self.on_wall = on_wall
            off_road |= surface not in ROAD
            turned |= bool(info.get("isTurnedAround", 0))
        self.decisions += 1
        now = progress(info)
        reward = cfg.checkpoint * (now - self.progress) + cfg.time
        reward += cfg.off_road * off_road + cfg.wall_hit * wall_hit + cfg.turned_around * turned
        self.turned_decisions += turned
        self.off_road_decisions += off_road
        self.wall_hits += wall_hit
        self.progress = now
        if now > self.best_progress:
            self.best_progress, self.since_progress = now, 0
        else:
            self.since_progress += 1

        finished = info["lap"] - 128 >= LAPS
        seconds = self.decisions * FRAMES_PER_DECISION / FPS_EMULATOR
        truncated = not finished and (seconds >= cfg.max_seconds
                                      or self.since_progress * 0.1 >= cfg.stuck_seconds)
        episode = {"progress": self.best_progress, "finished": finished, "seconds": seconds,
                   "off_road_share": self.off_road_decisions / self.decisions, "wall_hits": self.wall_hits,
                   "turned_share": self.turned_decisions / self.decisions}
        return self._observe(frame), float(reward), finished, truncated, episode

    def close(self):
        self.retro.close()


class ActorCritic(nn.Module):
    """The imitation CNN as the actor, plus a value head on its last hidden layer."""

    def __init__(self, frames: int, hop: bool) -> None:
        super().__init__()
        self.actor = SteeringCNN(frames, hop=hop)
        self.value_head = nn.Linear(128, 1)

    def forward(self, images: torch.Tensor):
        hidden = self.actor.classifier[:-1](self.actor.features(images))
        steering = self.actor.classifier[-1](hidden)
        hop = self.actor.hop_head(hidden).squeeze(1) if self.actor.hop_head is not None else None
        return steering, hop, self.value_head(hidden).squeeze(1)

    def distribution(self, steering: torch.Tensor, hop: torch.Tensor | None):
        steer = torch.distributions.Categorical(logits=steering)
        jump = torch.distributions.Bernoulli(logits=hop) if hop is not None else None
        return steer, jump

    @staticmethod
    def split(actions: torch.Tensor, hop: bool):
        return (actions // 2, (actions % 2).float()) if hop else (actions, None)

    @staticmethod
    def join(steer: torch.Tensor, jump: torch.Tensor | None):
        return steer * 2 + jump.long() if jump is not None else steer

    def act(self, images: torch.Tensor, greedy: bool = False):
        steering, hop, value = self(images)
        steer_dist, jump_dist = self.distribution(steering, hop)
        steer = steering.argmax(dim=1) if greedy else steer_dist.sample()
        jump = None
        log_prob = steer_dist.log_prob(steer)
        if jump_dist is not None:
            jump = (hop > 0).float() if greedy else jump_dist.sample()
            log_prob = log_prob + jump_dist.log_prob(jump)
        return self.join(steer, jump), log_prob, value

    def evaluate_actions(self, images: torch.Tensor, actions: torch.Tensor):
        steering, hop, value = self(images)
        steer_dist, jump_dist = self.distribution(steering, hop)
        steer, jump = self.split(actions, hop is not None)
        log_prob, entropy = steer_dist.log_prob(steer), steer_dist.entropy()
        if jump_dist is not None:
            log_prob = log_prob + jump_dist.log_prob(jump)
            entropy = entropy + jump_dist.entropy()
        return log_prob, entropy, value, steering, hop
