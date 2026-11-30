"""Fine-tune an imitation model with reinforcement learning (PPO) in stable-retro.

Run from Ubuntu (WSL), Linux or Izar, in the project environment, from the repo root:
    python scripts/train_rl.py --init models/sqrt_shift0_stack2.pt --minutes 60
    python scripts/train_rl.py --init models/sqrt_shift0_stack2.pt --minutes 600 --envs 16

The policy starts as the imitation model and keeps its inputs and outputs, so
the result is a normal checkpoint: drive_retro.py, explain.py and evaluate work
on it unchanged. Every --eval-every updates, the current policy drives a full
race greedily; the best race so far is saved.

Outputs, in runs/rl/<name>/:
    best.pt / last.pt      checkpoints (best = most progress, then fastest race)
    log.csv                one line per update: rewards, progress, losses
    evaluations.csv        one line per greedy test race
"""

import argparse
import copy
import csv
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from kart_assist.rl import ActorCritic, KartEnv, RewardConfig  # noqa: E402


def make_env(state, frames, hop, width, height):
    return lambda: KartEnv(state=state, frames=frames, hop=hop, width=width, height=height)


def greedy_race(policy, state, frames, hop, width, height) -> dict:
    """Drive one full race with the most likely action (no exploration)."""
    env = KartEnv(state=state, frames=frames, hop=hop, width=width, height=height,
                  reward=RewardConfig(stuck_seconds=10.0, max_seconds=240.0))
    obs, _ = env.reset()
    total = 0.0
    while True:
        with torch.no_grad():
            action, _, _ = policy.act(torch.as_tensor(obs).unsqueeze(0), greedy=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        total += reward
        if terminated or truncated:
            env.close()
            return {**info, "return": total}


def save(policy, source: dict, path: Path, stats: dict) -> None:
    checkpoint = copy.copy(source)
    checkpoint["model_state_dict"] = policy.actor.state_dict()
    checkpoint["rl"] = stats
    torch.save(checkpoint, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO fine-tuning from an imitation model")
    parser.add_argument("--init", type=Path, required=True, help="Imitation checkpoint to start from")
    parser.add_argument("--state", default="MarioCircuit_M")
    parser.add_argument("--name", help="Run name (default: rl_<init name>)")
    parser.add_argument("--minutes", type=float, default=60.0, help="Training time budget")
    parser.add_argument("--envs", type=int, default=2, help="Parallel games (about one per CPU core)")
    parser.add_argument("--steps", type=int, default=512, help="Decisions per game between updates")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5, help="Small: fine-tuning, not learning from scratch")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.1)
    parser.add_argument("--entropy", type=float, default=0.001)
    parser.add_argument("--bc-weight", type=float, default=1.0,
                        help="Pull toward the imitation policy (KL); 0 to disable")
    parser.add_argument("--critic-warmup", type=int, default=10,
                        help="Updates that train only the value head at the start")
    parser.add_argument("--eval-every", type=int, default=10)
    args = parser.parse_args()

    source = torch.load(args.init, map_location="cpu", weights_only=True)
    config = source.get("config", {})
    frames, hop = config.get("frame_stack", 1), bool(config.get("predict_hop", False))
    width, height = source["image_width"], source["image_height"]
    torch.manual_seed(config.get("seed", 42))

    policy = ActorCritic(frames, hop)
    policy.actor.load_state_dict(source["model_state_dict"])
    reference = copy.deepcopy(policy).eval()
    policy.eval()   # dropout off for the whole RL run          # frozen imitation policy for the KL pull
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    critic_optimizer = torch.optim.Adam(policy.value_head.parameters(), lr=1e-3)

    name = args.name or f"rl_{args.init.stem}"
    out = REPO_ROOT / "runs" / "rl" / name
    out.mkdir(parents=True, exist_ok=True)
    source = {**source, "initialized_from": str(args.init),
              "rl_state": args.state, "rl_reward": vars(RewardConfig())}

    envs = gym.vector.AsyncVectorEnv([make_env(args.state, frames, hop, width, height)
                                      for _ in range(args.envs)],
                                     autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
                                     context="spawn")   # fresh workers: forking after PyTorch started can hang
    obs, _ = envs.reset(seed=0)
    obs = torch.as_tensor(obs)
    shape = (args.steps, args.envs)
    buffers = {key: torch.zeros(shape) for key in ("rewards", "dones", "values", "log_probs")}
    buffers["actions"] = torch.zeros(shape, dtype=torch.long)
    buffers["obs"] = torch.zeros(shape + obs.shape[1:])

    log = (out / "log.csv").open("w", newline="")
    log_writer = csv.writer(log)
    log_writer.writerow(["update", "minutes", "decisions", "episodes", "mean_progress", "finished",
                         "mean_return", "policy_loss", "value_loss", "kl_to_imitation", "entropy"])
    evals = (out / "evaluations.csv").open("w", newline="")
    eval_writer = csv.writer(evals)
    eval_writer.writerow(["update", "minutes", "progress", "finished", "race_seconds",
                          "off_road_share", "wall_hits", "return"])

    def evaluate_and_save(update, minutes, best):
        result = greedy_race(policy, args.state, frames, hop, width, height)
        eval_writer.writerow([update, f"{minutes:.1f}", result["progress"], result["finished"],
                              f"{result['seconds']:.1f}", f"{result['off_road_share']:.3f}",
                              result["wall_hits"], f"{result['return']:.1f}"])
        evals.flush()
        score = (result["progress"], result["finished"], -result["seconds"])
        print(f"  greedy race: progress {result['progress']}/150, finished={result['finished']}, "
              f"{result['seconds']:.1f} s, off road {result['off_road_share']:.0%}, "
              f"wall hits {result['wall_hits']}")
        if best is None or score > best:
            save(policy, source, out / "best.pt", {"update": update, **result})
            return score
        return best

    started = time.time()
    best = evaluate_and_save(0, 0.0, None)   # the imitation model as the starting point
    update = 0
    finished_episodes = []
    while time.time() - started < args.minutes * 60:
        update += 1
        for step in range(args.steps):
            with torch.no_grad():
                action, log_prob, value = policy.act(obs)
            next_obs, reward, terminated, truncated, info = envs.step(action.numpy())
            buffers["obs"][step], buffers["actions"][step] = obs, action
            buffers["log_probs"][step], buffers["values"][step] = log_prob, value
            buffers["rewards"][step] = torch.as_tensor(reward, dtype=torch.float32)
            buffers["dones"][step] = torch.as_tensor(terminated | truncated, dtype=torch.float32)
            # Truncated episodes (time limit, stuck) still had a future: bootstrap their value.
            if truncated.any():
                final = info.get("final_obs", info.get("final_observation"))
                if final is not None:
                    for i in np.flatnonzero(truncated):
                        with torch.no_grad():
                            _, _, tail = policy(torch.as_tensor(final[i]).unsqueeze(0))
                        buffers["rewards"][step, i] += args.gamma * tail.item()
            for i in np.flatnonzero(terminated | truncated):
                done_info = info.get("final_info", info)
                progress = done_info["progress"][i] if "progress" in done_info else None
                if progress is not None:
                    finished_episodes.append((float(progress), bool(done_info["finished"][i])))
            obs = torch.as_tensor(next_obs)

        with torch.no_grad():
            _, _, next_value = policy(obs)
        advantages = torch.zeros(shape)
        last = torch.zeros(args.envs)
        for step in reversed(range(args.steps)):
            not_done = 1.0 - buffers["dones"][step]
            following = next_value if step == args.steps - 1 else buffers["values"][step + 1]
            delta = buffers["rewards"][step] + args.gamma * following * not_done - buffers["values"][step]
            last = delta + args.gamma * args.lam * not_done * last
            advantages[step] = last
        returns = advantages + buffers["values"]

        flat = {key: value.reshape(-1, *value.shape[2:]) for key, value in buffers.items()}
        flat_adv, flat_ret = advantages.reshape(-1), returns.reshape(-1)
        warmup = update <= args.critic_warmup
        # Stay in eval mode: dropout during updates would make PPO's probability ratios noisy
        # (actions were sampled without dropout).
        stats = []
        for _ in range(args.epochs):
            for batch in torch.randperm(len(flat_adv)).split(args.minibatch):
                log_prob, entropy, value, steering, hop_logit = policy.evaluate_actions(
                    flat["obs"][batch], flat["actions"][batch])
                value_loss = 0.5 * (flat_ret[batch] - value).pow(2).mean()
                if warmup:   # value head only: protects the imitation policy from a random critic
                    critic_optimizer.zero_grad()
                    value_loss.backward()
                    critic_optimizer.step()
                    stats.append((0.0, value_loss.item(), 0.0, entropy.mean().item()))
                    continue
                adv = flat_adv[batch]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                ratio = (log_prob - flat["log_probs"][batch]).exp()
                policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
                with torch.no_grad():
                    ref_steering, ref_hop, _ = reference(flat["obs"][batch])
                kl = torch.distributions.kl_divergence(
                    torch.distributions.Categorical(logits=ref_steering),
                    torch.distributions.Categorical(logits=steering)).mean()
                if hop_logit is not None:
                    kl = kl + torch.distributions.kl_divergence(
                        torch.distributions.Bernoulli(logits=ref_hop),
                        torch.distributions.Bernoulli(logits=hop_logit)).mean()
                loss = policy_loss + 0.5 * value_loss - args.entropy * entropy.mean() + args.bc_weight * kl
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()
                stats.append((policy_loss.item(), value_loss.item(), kl.item(), entropy.mean().item()))

        minutes = (time.time() - started) / 60
        recent = finished_episodes[-20:]
        mean = np.mean(stats, axis=0)
        log_writer.writerow([update, f"{minutes:.1f}", update * args.steps * args.envs, len(finished_episodes),
                             f"{np.mean([p for p, _ in recent]):.1f}" if recent else "",
                             sum(f for _, f in recent), f"{buffers['rewards'].sum(0).mean():.2f}",
                             *(f"{v:.4f}" for v in mean)])
        log.flush()
        print(f"update {update} ({minutes:.1f} min{', critic warm-up' if warmup else ''}): "
              f"episodes {len(finished_episodes)}, recent progress "
              f"{np.mean([p for p, _ in recent]):.1f}" if recent else
              f"update {update} ({minutes:.1f} min{', critic warm-up' if warmup else ''})")
        if update % args.eval_every == 0:
            best = evaluate_and_save(update, minutes, best)

    best = evaluate_and_save(update, (time.time() - started) / 60, best)
    save(policy, source, out / "last.pt", {"update": update})
    envs.close()
    log.close()
    evals.close()
    print(f"Done after {update} updates. Best greedy race saved to {out / 'best.pt'}")


if __name__ == "__main__":
    main()
