"""Tests for the stable-retro environment and the actor-critic (skipped without stable-retro)."""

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
    except (FileNotFoundError, Exception):
        return False


@unittest.skipUnless(HAS_GYM, "gymnasium not installed (RL runs in WSL / Linux)")
class PolicyTests(unittest.TestCase):
    def test_actions_and_log_probs_agree(self):
        from kart_assist.rl import ActorCritic
        for hop in (False, True):
            torch.manual_seed(0)
            policy = ActorCritic(frames=2, hop=hop).eval()
            images = torch.rand(5, 6, 112, 128)
            actions, log_prob, value = policy.act(images)
            self.assertTrue(((0 <= actions) & (actions < (6 if hop else 3))).all())
            again, _, value2, _, _ = policy.evaluate_actions(images, actions)
            self.assertTrue(torch.allclose(log_prob, again, atol=1e-5))
            self.assertTrue(torch.allclose(value, value2))
            greedy, _, _ = policy.act(images, greedy=True)
            steering = policy.actor(images).argmax(dim=1)
            self.assertTrue(torch.equal(ActorCritic.split(greedy, hop)[0], steering))

    def test_actor_is_a_normal_steering_model(self):
        from kart_assist.model import SteeringCNN
        from kart_assist.rl import ActorCritic
        policy = ActorCritic(frames=2, hop=True)
        model = SteeringCNN(2, hop=True)
        model.load_state_dict(policy.actor.state_dict())   # RL checkpoints load as usual


@unittest.skipUnless(HAS_GYM and game_available(), "stable-retro with Super Mario Kart not installed")
class EnvironmentTests(unittest.TestCase):
    def test_reset_step_and_reward(self):
        from kart_assist.rl import KartEnv
        env = KartEnv(frames=2, hop=True)
        obs, info = env.reset()
        self.assertEqual(obs.shape, (6, 112, 128))
        self.assertTrue(0.0 <= obs.min() and obs.max() <= 1.0)
        total = 0.0
        for _ in range(40):   # straight ahead from the start: progress, then the first turn
            obs, reward, terminated, truncated, info = env.step(2)   # straight, no hop
            total += reward
        env.close()
        self.assertGreater(info["progress"], 0)
        self.assertFalse(terminated)

    def test_delay_postpones_actions(self):
        from kart_assist.rl import KartEnv
        for delay, left_pressed_now in ((0.0, 1), (0.3, 0)):
            env = KartEnv(frames=2, delay=delay)
            env.reset()
            env.step(0)   # left
            left = env.buttons.index("LEFT")
            self.assertEqual(env.applied[left], left_pressed_now)   # with delay: still straight
            self.assertEqual(env.applied[env.buttons.index("B")], 1)   # accelerate held throughout
            env.close()


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(importlib.util.find_spec("stable_retro") is not None and HAS_GYM,
                     "stable-retro not installed")
class KeepMapTests(unittest.TestCase):
    def test_rear_view_is_replaced_by_the_last_map(self):
        import numpy as np
        from kart_assist.rl import LOWER_SCREEN, KartEnv
        try:
            env = KartEnv(state="MarioCircuit_M", keep_map=True)
        except Exception as exc:   # ROM not imported
            self.skipTest(str(exc))
        try:
            env.reset(seed=0)
            env.map_view, env.map_replaced = None, 0
            frame = np.full((224, 256, 3), 100, dtype=np.uint8)
            self.assertIs(env._with_map(frame), frame)            # first lower screen: kept
            other = frame.copy()
            other[LOWER_SCREEN:] = 220                            # a different view
            fixed = env._with_map(other)
            self.assertTrue((fixed[LOWER_SCREEN:] == 100).all())  # the model still sees the map
            self.assertTrue((fixed[:LOWER_SCREEN] == other[:LOWER_SCREEN]).all())
            self.assertEqual(env.map_replaced, 1)
        finally:
            env.close()
