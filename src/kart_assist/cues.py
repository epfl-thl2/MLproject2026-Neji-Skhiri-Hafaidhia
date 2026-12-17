"""Learn the advice itself: RL where the actions are audio cues and a simulated player drives.

Each 0.1 s the policy chooses one of CUES ("none" = say nothing). A simulated blind
player hears the cue, reacts after `delay` seconds, then holds that direction for
a time that depends on the cue (slight / normal / hard) and goes back to straight.
Accelerate is always held. The reward is the driving reward of KartEnv minus
`cost` per cue, so the policy learns to give few, early, well-timed cues: with a
0.5 s delay, the only way to make the kart turn in time is to announce the turn
before it comes.

Two kinds of cues (CueConfig.mode):
  "tap"  : each cue is one short steer (slight 0.2 s, normal 0.4 s, hard 0.8 s), then straight.
           A long curve needs the same cue again and again.
  "hold" : a cue sets the steering until the next cue: "left" = keep turning left, "straight"
           = stop turning. The level sets how hard: hard = steer all the time, normal = 2/3 of
           the time, slight = 1/3 (pulsed within each 0.1 s), so gentle curves need no
           extra cues. A curve is two cues: "left" at the entry, "straight" at the exit.
  "tone" : no words. The model chooses left / straight / right every 0.1 s; while it says
           left, a low tone plays in the left ear (right: a high tone in the right ear), and
           silence means straight. The player presses when a tone starts and lets go when it
           stops, each after a reaction delay (a tone is quicker to react to than a word).
           Changes cost `cost` each, so the tone does not flicker.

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
HOLD_CUES = CUES + ("straight",)
DIRECTIONS = ("left", "straight", "right")
PULSE = 6   # frames (0.1 s): in hold mode, slight / normal steer for part of each pulse


def cue_names(mode: str = "tap") -> tuple[str, ...]:
    """The cues a model of this mode can give (tap, hold or tone)."""
    return {"hold": HOLD_CUES, "tone": DIRECTIONS}.get(mode, CUES)


def state_size(cue_count: int = len(CUES)) -> int:
    """last cue (one-hot), time since it, player action (3), hold / strength, pending cues, next reaction"""
    return cue_count + 1 + 3 + 1 + 1 + 1


STATE_SIZE = state_size()


def cue_parts(cue: int, names: tuple[str, ...] = HOLD_CUES) -> tuple[str, str]:
    """(direction, level) of a cue index; level is slight / normal / hard."""
    words = names[cue].split()
    return words[-1], (words[0] if len(words) == 2 else "normal")


@dataclass
class CueConfig:
    """How the simulated player reacts to cues, and what each cue costs."""
    delay: float = 0.5          # player's reaction time (s): cue heard -> button pressed
    hold_slight: float = 0.2    # how long the player holds the direction (s)
    hold_normal: float = 0.4
    hold_hard: float = 0.8
    cost: float = 0.02          # reward cost per cue (a race is worth about 150)
    gap: float = 0.0            # minimum time between cues the player hears (s); a cue sent
                                # sooner is not heard but still costs (at most 60 / gap per minute)
    delay_jitter: float = 0.0   # human variability: each reaction takes delay +- up to this (s)
    hold_jitter: float = 0.0    # each hold lasts its time x (1 +- up to this), e.g. 0.3 = +-30%
                                # (hold mode: the steering share of slight / normal cues varies)
    mode: str = "tap"           # "tap": short steer per cue; "hold": steer until the next cue;
                                # "tone": a tone in one ear while the player should steer
    release_delay: float = -1.0 # tone mode: reaction time to a tone stopping (< 0: same as delay)
    duty_slight: float = 1 / 3  # hold mode: share of the time spent steering
    duty_normal: float = 2 / 3


class CueEnv(KartEnv):
    """KartEnv where the agent speaks cues and a simulated player presses the buttons."""

    def __init__(self, state: str = "MarioCircuit_M", frames: int = 2, width: int = 128,
                 height: int = 112, reward: RewardConfig | None = None,
                 cue: CueConfig | None = None, render_mode: str | None = None,
                 keep_map: bool = False) -> None:
        super().__init__(state=state, frames=frames, hop=False, width=width, height=height,
                         reward=reward, render_mode=render_mode, delay=0.0, keep_map=keep_map)
        self.cue = cue or CueConfig()
        if not 0 <= self.cue.delay <= 5 or self.cue.cost < 0 or self.cue.gap < 0:
            raise ValueError("cue delay must be in [0, 5] s, cost >= 0 and gap >= 0")
        if not 0 <= self.cue.delay_jitter <= self.cue.delay or not 0 <= self.cue.hold_jitter < 1:
            raise ValueError("delay_jitter must be in [0, delay] and hold_jitter in [0, 1)")
        if self.cue.mode not in ("tap", "hold", "tone"):
            raise ValueError("cue mode must be 'tap', 'hold' or 'tone'")
        self.names = cue_names(self.cue.mode)
        self.rng = np.random.default_rng()
        # A real player (scripts/play_human.py): a callable returning the buttons pressed now.
        # The simulated player still runs, so the model's picture of "what the player is
        # doing" is kept exactly as in training.
        self.human_buttons = None
        to_frames = lambda seconds: max(1, round(seconds * FPS_EMULATOR))
        self.react_frames = round(self.cue.delay * FPS_EMULATOR)
        release = self.cue.release_delay if self.cue.release_delay >= 0 else self.cue.delay
        self.release_frames = round(release * FPS_EMULATOR)
        self.hold_frames = {"slight": to_frames(self.cue.hold_slight),
                            "normal": to_frames(self.cue.hold_normal),
                            "hard": to_frames(self.cue.hold_hard)}
        self.gap_frames = round(self.cue.gap * FPS_EMULATOR)
        self.image_size = 3 * frames * height * width
        self.action_space = gym.spaces.Discrete(len(self.names))
        self.state_size = state_size(len(self.names))
        self.observation_space = gym.spaces.Box(0.0, 1.0, (self.image_size + self.state_size,), np.float32)

    # --- simulated player -------------------------------------------------------------
    def _player_buttons(self) -> np.ndarray:
        while self.heard and self.heard[0][0] <= self.frame_count:   # react to a cue
            _, cue = self.heard.pop(0)
            direction, level = cue_parts(cue, self.names)
            self.press = DIRECTIONS.index(direction)
            if self.cue.mode in ("hold", "tone"):
                self.press_until = 10**9 if direction != "straight" else 0
                duty = 1.0 if self.cue.mode == "tone" else \
                    {"slight": self.cue.duty_slight, "normal": self.cue.duty_normal, "hard": 1.0}[level]
                if self.cue.hold_jitter and duty < 1:
                    duty *= 1 + self.rng.uniform(-self.cue.hold_jitter, self.cue.hold_jitter)
                self.on_frames = min(max(round(duty * PULSE), 1), PULSE)
                continue
            hold = self.hold_frames[level]
            if self.cue.hold_jitter:
                hold = max(1, round(hold * (1 + self.rng.uniform(-self.cue.hold_jitter, self.cue.hold_jitter))))
            self.press_until = self.frame_count + hold
        if self.frame_count >= self.press_until:
            self.press = 1   # back to straight
        press = self.press
        if press != 1 and self.frame_count % PULSE >= self.on_frames:
            press = 1        # hold mode, slight / normal: steer only part of each pulse
        return self._buttons(press)

    def _buttons_now(self) -> np.ndarray:
        self.simulated = self._player_buttons()   # always advance the simulated player
        return self.simulated if self.human_buttons is None else self.human_buttons()

    def _state(self) -> np.ndarray:
        n = len(self.names)
        state = np.zeros(self.state_size, dtype=np.float32)
        state[self.last_cue] = 1.0
        state[n] = min((self.frame_count - self.last_cue_frame) / (2 * FPS_EMULATOR), 1.0)
        state[n + 1 + self.press] = 1.0
        if self.cue.mode in ("hold", "tone"):   # how hard the player is turning
            state[n + 4] = self.on_frames / PULSE if self.press != 1 else 0.0
        else:                         # how long the current steer still lasts
            state[n + 4] = min(max(self.press_until - self.frame_count, 0) / self.hold_frames["hard"], 1.0)
        state[n + 5] = min(len(self.heard) / 5, 1.0)
        if self.heard:
            state[n + 6] = min(max(self.heard[0][0] - self.frame_count, 0) / max(self.react_frames, 1), 1.0)
        return state

    def _full(self, image: np.ndarray) -> np.ndarray:
        return np.concatenate([image.reshape(-1), self._state()]).astype(np.float32)

    # --- gym API ------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        image, info = super().reset(seed=seed, options=options)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.heard = []               # (frame when the player reacts, cue), sorted by frame
        self.press, self.press_until, self.on_frames = 1, 0, PULSE
        self.last_cue, self.last_cue_frame = 0, -10**6
        self.cues = self.ignored = 0
        self.signal = 1 if self.cue.mode == "tone" else 0   # tone mode: silence
        if self.cue.mode == "tone":
            self.last_cue = 1
        return self._full(image), info

    def _tone_step(self, action):
        """Tone mode: action = left / straight / right, the sound playing during the next 0.1 s."""
        signal = int(action)
        changed = signal != self.signal
        if changed:
            starts = signal != 1
            react = self.react_frames if starts else self.release_frames
            if self.cue.delay_jitter:
                react += round(self.rng.uniform(-self.cue.delay_jitter, self.cue.delay_jitter) * FPS_EMULATOR)
            when = max(self.frame_count + react, self.heard[-1][0] if self.heard else 0)   # in order
            self.heard.append((when, signal))
            self.signal = signal
            self.last_cue, self.last_cue_frame = signal, self.frame_count
            self.cues += starts      # counted: tones started
        image, reward, finished, truncated, episode = self._advance(self._buttons_now)
        reward -= self.cue.cost * changed
        episode["cues"] = self.cues
        episode["ignored_cues"] = 0
        episode["cues_per_minute"] = self.cues / max(episode["seconds"] / 60, 1e-9)
        return self._full(image), float(reward), finished, truncated, episode

    def step(self, action):
        if self.cue.mode == "tone":
            return self._tone_step(action)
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

    def __init__(self, frames: int, width: int, height: int, cues: tuple[str, ...] = CUES,
                 mode: str | None = None) -> None:
        super().__init__()
        self.frames, self.width, self.height = frames, width, height
        self.cues = tuple(cues)
        self.mode = mode or {HOLD_CUES: "hold", DIRECTIONS: "tone"}.get(self.cues, "tap")
        self.image_size = 3 * frames * height * width
        self.actor = SteeringCNN(frames)
        self.state_net = nn.Sequential(nn.Linear(state_size(len(self.cues)), 32), nn.ReLU())
        self.policy_head = nn.Linear(128 + 32, len(self.cues))
        self.value_head = nn.Linear(128 + 32, 1)

    @torch.no_grad()
    def init_from_steering(self, start_level: str | None = None, other_level_bias: float = -1.5) -> None:
        """Start as "cue what the driving model would do": none<-straight, turns<-left/right.

        The driving model decides every 0.1 s, so its turns map best to short holds:
        `start_level` cues ("slight left") get the direction's logit, the other levels
        start less likely. The state part starts at zero, so at first cues ignore what
        was already said; RL then learns fewer, longer, earlier cues.
        """
        if start_level is None:   # a hold cue is steering for a whole curve: start at full strength
            start_level = "hard" if self.mode == "hold" else "slight"
        weight, bias = self.actor.classifier[-1].weight, self.actor.classifier[-1].bias
        if self.mode == "tone":   # the tone is the steering itself: start as the driving model
            self.policy_head.weight.zero_()
            self.policy_head.weight[:, :128] = weight
            self.policy_head.bias.copy_(bias)
            return
        self.policy_head.weight.zero_()
        for index, name in enumerate(self.cues):
            direction = "straight" if name == "none" else cue_parts(index, self.cues)[0]
            source = DIRECTIONS.index(direction)
            self.policy_head.weight[index, :128] = weight[source]
            if name == "none":
                level_bias = 0.0
            elif name == "straight":      # hold mode: close to "none", so a turn gets ended
                level_bias = -0.5
            else:
                level_bias = 0.0 if cue_parts(index, self.cues)[1] == start_level else other_level_bias
            self.policy_head.bias[index] = bias[source] + level_bias
        if self.mode == "hold":
            self._init_hold_memory()

    @torch.no_grad()
    def _init_hold_memory(self, repeat: float = -3.0, end_turn: float = 1.0) -> None:
        """Hold cues stay in effect, so start by speaking only when the steering changes.

        The state layer first passes the last cue through (one-hot); then a cue in the same
        direction as the last one is unlikely (it is still in effect), and after a turn cue
        "straight" beats "none" whenever the driving model goes straight.
        """
        n = len(self.cues)
        layer = self.state_net[0]
        layer.weight.zero_()
        layer.bias.zero_()
        for i in range(n):
            layer.weight[i, i] = 1.0
        direction = ["none" if name == "none" else cue_parts(i, self.cues)[0] for i, name in enumerate(self.cues)]
        for said in range(1, n):
            for cue in range(1, n):
                if direction[cue] == direction[said]:
                    self.policy_head.weight[cue, 128 + said] = repeat
            if direction[said] != "straight":
                self.policy_head.weight[self.cues.index("straight"), 128 + said] = end_turn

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
                "cue_config": asdict(config), "cues": list(self.cues)}


def load_cue_policy(source: dict, frames: int, width: int, height: int, mode: str | None = None):
    """CueActorCritic from a checkpoint: a cue model, or a driving model (cueing what it would do).

    `mode` forces tap / hold cues; a cue model trained with the other kind keeps only its image
    network, and its cue heads start again from its driving output.
    """
    trained = source.get("cue_config") or {}
    mode = mode or trained.get("mode", "tap")
    names = cue_names(mode)
    policy = CueActorCritic(frames, width, height, names, mode)
    policy.actor.load_state_dict(source["model_state_dict"])
    if "cue_policy" in source and tuple(source.get("cues", CUES)) == names:
        policy.load_state_dict(source["cue_policy"])
        return policy, True
    policy.init_from_steering()
    return policy, False
