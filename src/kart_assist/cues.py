"""Learn the advice itself: RL where the actions are audio cues and a simulated player drives.

Each 0.1 s the policy chooses one of CUES ("none" = say nothing). A simulated blind
player hears the cue, reacts after `delay` seconds, then holds that direction for
a time that depends on the cue (slight / normal / hard) and goes back to straight.
Accelerate is always held. The reward is the driving reward of KartEnv minus
`cost` per cue, so the policy learns to give few, early, well-timed cues: with a
0.5 s delay, the only way to make the kart turn in time is to announce the turn
before it comes.

The observation is one flat float32 vector: the stacked frames (as for KartEnv),
followed by STATE_SIZE numbers describing what has been said and what the player
is doing (the image alone cannot show that). CueActorCritic splits it again.

Requires stable-retro with the SuperMarioKart-Snes integration (Linux / WSL).
"""

import bisect
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from kart_assist.model import SteeringCNN
from kart_assist.rl import FPS_EMULATOR, KartEnv, RewardConfig

CUES = ("none", "slight left", "left", "hard left", "slight right", "right", "hard right")
DIRECTIONS = ("left", "straight", "right")
STATE_SIZE = 7 + 1 + 3 + 1 + 1 + 1   # last cue, time since it, player action, hold left, pending cues, next reaction


def cue_parts(cue: int) -> tuple[str, str]:
    """(direction, level) of a cue index; level is slight / normal / hard."""
    words = CUES[cue].split()
    return words[-1], (words[0] if len(words) == 2 else "normal")


@dataclass
class CueConfig:
    delay: float = 0.5          # player's reaction time (s): cue heard -> button pressed
    hold_slight: float = 0.2    # how long the player holds the direction (s)
    hold_normal: float = 0.4
    hold_hard: float = 0.8
    cost: float = 0.02          # reward cost per cue (a race is worth about 150)
    gap: float = 0.0            # minimum time between cues the player hears (s); a cue sent
                                # sooner is not heard but still costs (at most 60 / gap per minute)
    delay_jitter: float = 0.0   # human variability: each reaction takes delay +- up to this (s)
    hold_jitter: float = 0.0    # each hold lasts its time x (1 +- up to this), e.g. 0.3 = +-30%


class CueEnv(KartEnv):
    """KartEnv where the agent speaks cues and a simulated player presses the buttons."""

    def __init__(self, state: str = "MarioCircuit_M", frames: int = 2, width: int = 128,
                 height: int = 112, reward: RewardConfig | None = None,
                 cue: CueConfig | None = None, render_mode: str | None = None) -> None:
        super().__init__(state=state, frames=frames, hop=False, width=width, height=height,
                         reward=reward, render_mode=render_mode, delay=0.0)
        self.cue = cue or CueConfig()
        if not 0 <= self.cue.delay <= 5 or self.cue.cost < 0 or self.cue.gap < 0:
            raise ValueError("cue delay must be in [0, 5] s, cost >= 0 and gap >= 0")
        if not 0 <= self.cue.delay_jitter <= self.cue.delay or not 0 <= self.cue.hold_jitter < 1:
            raise ValueError("delay_jitter must be in [0, delay] and hold_jitter in [0, 1)")
        self.rng = np.random.default_rng()
        # A real player (scripts/play_human.py): a callable returning the buttons pressed now.
        # The simulated player still runs, so the model's picture of "what the player is
        # doing" is kept exactly as in training.
        self.human_buttons = None
        to_frames = lambda seconds: max(1, round(seconds * FPS_EMULATOR))
        self.react_frames = round(self.cue.delay * FPS_EMULATOR)
        self.hold_frames = {"slight": to_frames(self.cue.hold_slight),
                            "normal": to_frames(self.cue.hold_normal),
                            "hard": to_frames(self.cue.hold_hard)}
        self.gap_frames = round(self.cue.gap * FPS_EMULATOR)
        self.image_size = 3 * frames * height * width
        self.action_space = gym.spaces.Discrete(len(CUES))
        self.observation_space = gym.spaces.Box(0.0, 1.0, (self.image_size + STATE_SIZE,), np.float32)

    # --- simulated player -------------------------------------------------------------
    def _player_buttons(self) -> np.ndarray:
        while self.heard and self.heard[0][0] <= self.frame_count:   # react to a cue
            _, cue = self.heard.pop(0)
            direction, level = cue_parts(cue)
            self.press = DIRECTIONS.index(direction)
            hold = self.hold_frames[level]
            if self.cue.hold_jitter:
                hold = max(1, round(hold * (1 + self.rng.uniform(-self.cue.hold_jitter, self.cue.hold_jitter))))
            self.press_until = self.frame_count + hold
        if self.frame_count >= self.press_until:
            self.press = 1   # back to straight
        return self._buttons(self.press)

    def _buttons_now(self) -> np.ndarray:
        simulated = self._player_buttons()   # always advance the simulated player
        return simulated if self.human_buttons is None else self.human_buttons()

    def _state(self) -> np.ndarray:
        state = np.zeros(STATE_SIZE, dtype=np.float32)
        state[self.last_cue] = 1.0
        state[7] = min((self.frame_count - self.last_cue_frame) / (2 * FPS_EMULATOR), 1.0)
        state[8 + self.press] = 1.0
        state[11] = min(max(self.press_until - self.frame_count, 0) / self.hold_frames["hard"], 1.0)
        state[12] = min(len(self.heard) / 5, 1.0)
        if self.heard:
            state[13] = min(max(self.heard[0][0] - self.frame_count, 0) / max(self.react_frames, 1), 1.0)
        return state

    def _full(self, image: np.ndarray) -> np.ndarray:
        return np.concatenate([image.reshape(-1), self._state()]).astype(np.float32)

    # --- gym API ------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        image, info = super().reset(seed=seed, options=options)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.heard = []               # (frame when the player reacts, cue), sorted by frame
        self.press, self.press_until = 1, 0
        self.last_cue, self.last_cue_frame = 0, -10**6
        self.cues = self.ignored = 0
        return self._full(image), info

    def step(self, action):
        cue = int(action)
        if cue and self.frame_count - self.last_cue_frame < self.gap_frames:
            self.ignored += 1   # too soon after the previous cue: not heard, still costs
        elif cue:
            react = self.react_frames
            if self.cue.delay_jitter:
                react += round(self.rng.uniform(-self.cue.delay_jitter, self.cue.delay_jitter) * FPS_EMULATOR)
            bisect.insort(self.heard, (self.frame_count + react, cue))
            self.last_cue, self.last_cue_frame = cue, self.frame_count
            self.cues += 1
        image, reward, finished, truncated, episode = self._advance(self._buttons_now)
        reward -= self.cue.cost * (cue != 0)
        episode["cues"] = self.cues
        episode["ignored_cues"] = self.ignored
        episode["cues_per_minute"] = self.cues / max(episode["seconds"] / 60, 1e-9)
        return self._full(image), float(reward), finished, truncated, episode


class CueActorCritic(nn.Module):
    """The imitation CNN sees the road; a small layer adds what has been said; heads pick a cue.

    Same interface as rl.ActorCritic (forward, act, evaluate_actions), so train_rl.py
    uses it unchanged. `actor` is the image network (a normal SteeringCNN).
    """

    def __init__(self, frames: int, width: int, height: int) -> None:
        super().__init__()
        self.frames, self.width, self.height = frames, width, height
        self.image_size = 3 * frames * height * width
        self.actor = SteeringCNN(frames)
        self.state_net = nn.Sequential(nn.Linear(STATE_SIZE, 32), nn.ReLU())
        self.policy_head = nn.Linear(128 + 32, len(CUES))
        self.value_head = nn.Linear(128 + 32, 1)

    @torch.no_grad()
    def init_from_steering(self, start_level: str = "slight", other_level_bias: float = -1.5) -> None:
        """Start as "cue what the driving model would do": none<-straight, turns<-left/right.

        The driving model decides every 0.1 s, so its turns map best to short holds:
        `start_level` cues ("slight left") get the direction's logit, the other levels
        start less likely. The state part starts at zero, so at first cues ignore what
        was already said; RL then learns fewer, longer, earlier cues.
        """
        weight, bias = self.actor.classifier[-1].weight, self.actor.classifier[-1].bias
        self.policy_head.weight.zero_()
        for index, name in enumerate(CUES):
            direction = "straight" if name == "none" else cue_parts(index)[0]
            source = DIRECTIONS.index(direction)
            self.policy_head.weight[index, :128] = weight[source]
            level_bias = 0.0 if name == "none" or cue_parts(index)[1] == start_level else other_level_bias
            self.policy_head.bias[index] = bias[source] + level_bias

    def _split(self, obs: torch.Tensor):
        images = obs[:, : self.image_size].reshape(-1, 3 * self.frames, self.height, self.width)
        return images, obs[:, self.image_size:]

    def forward(self, obs: torch.Tensor):
        images, state = self._split(obs)
        hidden = self.actor.classifier[:-1](self.actor.features(images))
        joint = torch.cat([hidden, self.state_net(state)], dim=1)
        return self.policy_head(joint), None, self.value_head(joint).squeeze(1)

    def act(self, obs: torch.Tensor, greedy: bool = False):
        logits, _, value = self(obs)
        dist = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(dim=1) if greedy else dist.sample()
        return action, dist.log_prob(action), value

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        logits, _, value = self(obs)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value, logits, None

    def checkpoint_entries(self, config: CueConfig) -> dict:
        return {"cue_policy": {k: v.cpu() for k, v in self.state_dict().items()},
                "cue_config": asdict(config), "cues": list(CUES)}
