"""Tests for cue learning: cue lists, the simulated player and cue models."""

import importlib.util
import unittest

import torch

HAS_GYM = importlib.util.find_spec("gymnasium") is not None


def game_available() -> bool:
    if importlib.util.find_spec("stable_retro") is None:
        return False
    import stable_retro
    try:
        stable_retro.data.get_romfile_path("SuperMarioKart-Snes")
        return True
    except Exception:
        return False


@unittest.skipUnless(HAS_GYM, "gymnasium not installed (RL runs in WSL / Linux)")
class CueModelTests(unittest.TestCase):
    def test_cue_parts(self):
        from kart_assist.cues import CUES, cue_parts
        self.assertEqual(CUES[0], "none")
        self.assertEqual(cue_parts(CUES.index("hard left")), ("left", "hard"))
        self.assertEqual(cue_parts(CUES.index("right")), ("right", "normal"))

    def test_starts_as_the_driving_model(self):
        from kart_assist.cues import CUES, STATE_SIZE, CueActorCritic, cue_parts
        torch.manual_seed(0)
        policy = CueActorCritic(2, 32, 28).eval()
        policy.init_from_steering()
        images = torch.rand(6, 6, 28, 32)
        obs = torch.cat([images.reshape(6, -1), torch.zeros(6, STATE_SIZE)], dim=1)
        cue, _, _ = policy.act(obs, greedy=True)
        steering = policy.actor(images).argmax(dim=1)
        for c, s in zip(cue.tolist(), steering.tolist()):
            direction = "straight" if c == 0 else cue_parts(c)[0]
            self.assertEqual(direction, ("left", "straight", "right")[s])
            self.assertIn(CUES[c], ("none", "slight left", "slight right"))

    def test_log_probs_agree(self):
        from kart_assist.cues import STATE_SIZE, CueActorCritic
        policy = CueActorCritic(2, 32, 28).eval()
        obs = torch.rand(5, 6 * 28 * 32 + STATE_SIZE)
        actions, log_prob, value = policy.act(obs)
        again, _, value2, logits, hop = policy.evaluate_actions(obs, actions)
        self.assertTrue(torch.allclose(log_prob, again, atol=1e-5))
        self.assertTrue(torch.allclose(value, value2))
        self.assertIsNone(hop)
        self.assertEqual(logits.shape, (5, 7))


@unittest.skipUnless(HAS_GYM and game_available(), "stable-retro with Super Mario Kart not installed")
class CueEnvTests(unittest.TestCase):
    def test_player_reacts_after_delay_and_holds(self):
        from kart_assist.cues import CUES, STATE_SIZE, CueConfig, CueEnv
        env = CueEnv(frames=2, cue=CueConfig(delay=0.3, hold_slight=0.2, cost=0.5))
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (6 * 112 * 128 + STATE_SIZE,))
        left = env.buttons.index("LEFT")
        _, reward_cue, _, _, info = env.step(CUES.index("slight left"))
        self.assertEqual(info["cues"], 1)
        pressed = []
        for _ in range(8):   # 0.8 s of silence
            env.step(0)
            pressed.append(env.press)
        # heard at 0.3 s, held 0.2 s: left (0) during decisions 3-4, straight (1) otherwise
        self.assertEqual(pressed[0], 1)
        self.assertIn(0, pressed[1:5])
        self.assertEqual(pressed[-1], 1)
        self.assertEqual(env._buttons(env.press)[left], 0)
        self.assertEqual(env._buttons(1)[env.buttons.index("B")], 1)   # accelerate held
        env.close()

    def test_cue_cost_is_charged(self):
        from kart_assist.cues import CUES, CueConfig, CueEnv
        rewards = []
        for cue in (0, CUES.index("slight right")):
            env = CueEnv(frames=2, cue=CueConfig(delay=0.5, cost=1.0))
            env.reset()
            rewards.append(env.step(cue)[1])
            env.close()
        self.assertAlmostEqual(rewards[0] - rewards[1], 1.0, places=5)   # same frames, cue cost only


    def test_gap_drops_cues_sent_too_soon_but_charges_them(self):
        from kart_assist.cues import CUES, CueConfig, CueEnv
        env = CueEnv(frames=2, cue=CueConfig(delay=0.5, cost=1.0, gap=0.5))
        env.reset()
        left = CUES.index("left")
        rewards = [env.step(left)[1] for _ in range(6)]   # one cue per 0.1 s for 0.6 s
        info = env.step(0)[4]
        self.assertEqual(info["cues"], 2)                 # at 0.0 s and 0.5 s
        self.assertEqual(info["ignored_cues"], 4)
        self.assertEqual(len([r for r in rewards if r < -0.5]), 6)   # every cue sent costs
        env.close()

    def test_player_variability_stays_in_range_and_in_order(self):
        from kart_assist.cues import CUES, CueConfig, CueEnv
        env = CueEnv(frames=2, cue=CueConfig(delay=0.5, delay_jitter=0.2, hold_jitter=0.3))
        env.reset(seed=1)
        reacts = []
        for _ in range(4):
            sent = env.frame_count
            env.step(CUES.index("left"))
            reacts.append(env.heard[-1][0] - sent if env.heard else None)
        frames = [r for r in reacts if r is not None]
        self.assertTrue(all(0.3 * 60 <= r <= 0.7 * 61 for r in frames))
        self.assertEqual(env.heard, sorted(env.heard))
        env.close()

if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAS_GYM, "gymnasium not installed (RL runs in WSL / Linux)")
class HoldCueModelTests(unittest.TestCase):
    def test_hold_cue_list(self):
        from kart_assist.cues import CUES, HOLD_CUES, cue_names, cue_parts, state_size
        self.assertEqual(cue_names("tap"), CUES)
        self.assertEqual(cue_names("hold"), CUES + ("straight",))
        self.assertEqual(cue_parts(HOLD_CUES.index("straight"), HOLD_CUES), ("straight", "normal"))
        self.assertEqual(state_size(7), 14)   # tap models keep their input size

    def test_hold_model_from_a_tap_model(self):
        from kart_assist.cues import CueActorCritic, CueConfig, HOLD_CUES, load_cue_policy
        tap = CueActorCritic(2, 32, 28)
        tap.init_from_steering()
        source = {"model_state_dict": tap.actor.state_dict(), **tap.checkpoint_entries(CueConfig())}
        same, continued = load_cue_policy(source, 2, 32, 28)
        self.assertTrue(continued)
        self.assertEqual(len(same.cues), 7)
        hold, continued = load_cue_policy(source, 2, 32, 28, "hold")
        self.assertFalse(continued)            # new cue heads, same image network
        self.assertEqual(hold.cues, HOLD_CUES)
        self.assertEqual(hold.policy_head.out_features, 8)
        for a, b in zip(hold.actor.parameters(), tap.actor.parameters()):
            self.assertTrue(torch.equal(a, b))


@unittest.skipUnless(HAS_GYM and game_available(), "stable-retro with the Super Mario Kart ROM needed")
class HoldCueEnvTests(unittest.TestCase):
    def test_player_keeps_turning_until_straight(self):
        from kart_assist.cues import HOLD_CUES, PULSE, CueConfig, CueEnv
        env = CueEnv(cue=CueConfig(mode="hold", delay=0.3), width=32, height=28)
        try:
            obs, _ = env.reset(seed=0)
            self.assertEqual(obs.shape, env.observation_space.shape)
            left = env.buttons.index("LEFT")
            env.step(HOLD_CUES.index("left"))          # normal: steer 2/3 of each pulse
            pressed = []
            for _ in range(30):                         # 3 s without any new cue
                env.step(0)
                pressed.append(int(env.simulated[left]))
            self.assertEqual(env.press, 0)              # still turning left after 3 s
            self.assertEqual(env.on_frames, round(2 / 3 * PULSE))
            env.step(HOLD_CUES.index("straight"))
            for _ in range(5):
                env.step(0)
            self.assertEqual(env.press, 1)              # stopped after "straight" + reaction
        finally:
            env.close()
