"""Fine-tune an imitation model with reinforcement learning (PPO) in stable-retro.

Run in the project environment (Linux, WSL or a GPU cluster), from the repository root:
    python scripts/train_rl.py --init models/sqrt_shift0_stack2.pt --minutes 60
    python scripts/train_rl.py --init models/sqrt_shift0_stack2.pt --minutes 600 --envs 16

The policy starts as the imitation model and keeps its inputs and outputs, so
the result is a normal checkpoint: drive_retro.py, explain.py and evaluate work
on it unchanged. Every --eval-every updates, the current policy drives a full
race greedily; the best race so far is saved.

With --cues, the policy does not steer: it gives audio cues to a simulated player who
reacts after --delay seconds (see src/kart_assist/cues.py). Default: word cues (none,
slight / normal / hard left or right), each one a short steer of --hold-slight /
--hold-normal / --hold-hard seconds. --hold: a cue holds until the next one ("straight"
ends a turn). --tone: a tone in the left or right ear while the player should steer.
Each cue costs --cue-cost, so the policy learns few, early cues. It starts from a
driving checkpoint (cueing what that model would do) or continues a cue checkpoint of
the same kind. Use scripts/drive_cues.py to test and hear the result.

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

from kart_assist.cues import CueConfig, CueEnv, load_cue_policy  # noqa: E402
from kart_assist.rl import ActorCritic, KartEnv, RewardConfig  # noqa: E402


def make_env(state, frames, hop, width, height, delay=0.0, cue=None, reward=None):
    if cue is not None:
        return lambda: CueEnv(state=state, frames=frames, width=width, height=height, cue=cue,
                              reward=reward)
    return lambda: KartEnv(state=state, frames=frames, hop=hop, width=width, height=height,
                           delay=delay, reward=reward)


def greedy_race(policy, state, frames, hop, width, height, device="cpu", delay=0.0, cue=None,
                reward=None) -> dict:
    """Drive one full race with the most likely action (no exploration)."""
    test = copy.copy(reward or RewardConfig())
    test.stuck_seconds, test.max_seconds = 10.0, 240.0
    if cue is not None:   # test races use the average player (no variability), so they compare
        steady = CueConfig(**{**vars(cue), "delay_jitter": 0.0, "hold_jitter": 0.0})
        env = CueEnv(state=state, frames=frames, width=width, height=height, reward=test, cue=steady)
    else:
        env = KartEnv(state=state, frames=frames, hop=hop, width=width, height=height,
                      reward=test, delay=delay)
    obs, _ = env.reset()
    total = 0.0
    while True:
        with torch.no_grad():
            action, _, _ = policy.act(torch.as_tensor(obs).unsqueeze(0).to(device), greedy=True)
        obs, reward, terminated, truncated, info = env.step(int(action.item()))
        total += reward
        if terminated or truncated:
            env.close()
            return {**info, "return": total}


def save(policy, source: dict, path: Path, stats: dict, cue=None) -> None:
    checkpoint = copy.copy(source)
    checkpoint["model_state_dict"] = {k: v.cpu() for k, v in policy.actor.state_dict().items()}
    if cue is not None:
        checkpoint.update(policy.checkpoint_entries(cue))
    checkpoint["rl"] = stats
    torch.save(checkpoint, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO fine-tuning from an imitation model")
    parser.add_argument("--init", type=Path, required=True, help="Imitation checkpoint to start from")
    parser.add_argument("--state", default="MarioCircuit_M",
                        help="Start state, or several separated by commas: the games are shared "
                             "between them (e.g. MarioCircuit_M,MarioCircuit_M_50cc = Time Trial + Grand Prix)")
    parser.add_argument("--eval-states", help="States for the test races (default: the --state list); "
                        "best.pt is chosen on all of them together")
    parser.add_argument("--turn-penalty", type=float, default=0.0,
                        help="Reward cost per 0.1 s spent facing the wrong way (e.g. 0.05)")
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
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Seconds between choosing an action and its effect on the kart "
                             "(train for a player's reaction time). Test races use the same delay.")
    parser.add_argument("--cues", action="store_true",
                        help="Learn audio cues for a simulated player instead of steering")
    parser.add_argument("--cue-cost", type=float, default=0.02, help="--cues: reward cost per cue")
    parser.add_argument("--cue-gap", type=float, default=0.0,
                        help="--cues: minimum seconds between heard cues (0.5 -> at most 120 per minute)")
    parser.add_argument("--delay-jitter", type=float, default=0.0,
                        help="--cues: human variability, each reaction is --delay +- up to this (s)")
    parser.add_argument("--hold-jitter", type=float, default=0.0,
                        help="--cues: each hold lasts its time x (1 +- up to this), e.g. 0.3")
    parser.add_argument("--hold", action="store_true",
                        help="--cues: each cue holds until the next one ('left' ... 'straight') "
                             "instead of one short steer; a tap-cue --init keeps only its image network")
    parser.add_argument("--tone", action="store_true",
                        help="--cues: no words, a tone in the left / right ear while the player should "
                             "steer (silence = straight); starts as the --init driving model")
    parser.add_argument("--release-delay", type=float, default=-1.0,
                        help="--tone: reaction time to a tone stopping (default: same as --delay)")
    parser.add_argument("--hold-slight", type=float, default=0.2, help="--cues: seconds held per cue")
    parser.add_argument("--hold-normal", type=float, default=0.4)
    parser.add_argument("--hold-hard", type=float, default=0.8)
    parser.add_argument("--device", default="auto",
                        help="Where the network runs: auto (GPU if available), cuda or cpu. "
                             "The games always run on CPU cores.")
    args = parser.parse_args()
    states = [s.strip() for s in args.state.split(",") if s.strip()]
    eval_states = [s.strip() for s in (args.eval_states or args.state).split(",") if s.strip()]
    reward_config = RewardConfig(turned_around=-abs(args.turn_penalty))

    source = torch.load(args.init, map_location="cpu", weights_only=True)
    config = source.get("config", {})
    frames, hop = config.get("frame_stack", 1), bool(config.get("predict_hop", False))
    width, height = source["image_width"], source["image_height"]
    torch.manual_seed(config.get("seed", 42))

    device = torch.device(args.device if args.device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"network on {device}, {args.envs} games on CPU, reaction delay {args.delay:g} s"
          + (f", cues (cost {args.cue_cost:g}, gap {args.cue_gap:g} s"
             + (f", player variability +-{args.delay_jitter:g} s / +-{args.hold_jitter:.0%}"
                if args.delay_jitter or args.hold_jitter else "") + ")" if args.cues else ""))
    cue = None
    if args.cues:
        if hop:
            raise SystemExit("--cues needs a steering-only checkpoint (no hop output)")
        cue = CueConfig(delay=args.delay, hold_slight=args.hold_slight, hold_normal=args.hold_normal,
                        hold_hard=args.hold_hard, cost=args.cue_cost, gap=args.cue_gap,
                        delay_jitter=args.delay_jitter, hold_jitter=args.hold_jitter,
                        mode="tone" if args.tone else "hold" if args.hold else "tap",
                        release_delay=args.release_delay)
        # continue a cue model of the same kind, or start as "cue what this driving model would do"
        policy, continued = load_cue_policy(source, frames, width, height, cue.mode)
        print(f"{cue.mode} cues: " + ("continuing the cue model" if continued else
                                       "cue heads start from the driving output"))
    else:
        if "cue_policy" in source:
            raise SystemExit("This is a --cues checkpoint: add --cues to continue it")
        policy = ActorCritic(frames, hop)
        policy.actor.load_state_dict(source["model_state_dict"])
    policy.to(device)
    reference = copy.deepcopy(policy).eval()   # frozen starting policy for the KL penalty
    policy.eval()   # dropout off for the whole RL run
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    critic_optimizer = torch.optim.Adam(policy.value_head.parameters(), lr=1e-3)

    name = args.name or f"rl_{args.init.stem}"
    out = REPO_ROOT / "runs" / "rl" / name
    out.mkdir(parents=True, exist_ok=True)
    source = {**source, "initialized_from": str(args.init),
              "rl_state": args.state, "rl_reward": vars(reward_config), "rl_delay": args.delay}
    if not args.cues:   # a steering run from a cue checkpoint would otherwise keep stale cue weights
        for key in ("cue_policy", "cue_config", "cues"):
            source.pop(key, None)

    print("games per state: " + ", ".join(f"{s} {sum(1 for i in range(args.envs) if states[i % len(states)] == s)}"
                                          for s in states))
    envs = gym.vector.AsyncVectorEnv([make_env(states[i % len(states)], frames, hop, width, height,
                                               args.delay, cue, reward_config)
                                      for i in range(args.envs)],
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
                          "off_road_share", "wall_hits", "return", "cues", "state"])

    def evaluate_and_save(update, minutes, best):
        results = []
        for state in eval_states:
            result = greedy_race(policy, state, frames, hop, width, height, device, args.delay, cue,
                                 reward_config)
            results.append(result)
            eval_writer.writerow([update, f"{minutes:.1f}", result["progress"], result["finished"],
                                  f"{result['seconds']:.1f}", f"{result['off_road_share']:.3f}",
                                  result["wall_hits"], f"{result['return']:.1f}", result.get("cues", ""), state])
            print(f"  greedy race{' (' + state + ')' if len(eval_states) > 1 else ''}: "
                  f"progress {result['progress']}/150, finished={result['finished']}, "
                  f"{result['seconds']:.1f} s, off road {result['off_road_share']:.0%}, "
                  f"wall hits {result['wall_hits']}"
                  + (f", {result['cues']} cues ({result['cues_per_minute']:.0f}/min)" if "cues" in result else ""))
        evals.flush()
        # Over all test states: most races finished, then most progress, then least total time.
        score = (sum(r["finished"] for r in results), sum(r["progress"] for r in results),
                 -sum(r["seconds"] for r in results))
        if best is None or score > best:
            summary = {"update": update, "states": eval_states, "results": results}
            save(policy, source, out / "best.pt", summary, cue)
            return score
        return best

    started = time.time()
    best = evaluate_and_save(0, 0.0, None)   # the imitation model as the starting point
    update = 0
    finished_episodes = []
    while time.time() - started < args.minutes * 60:
        update += 1
        play_started = time.time()
        for step in range(args.steps):
            with torch.no_grad():
                action, log_prob, value = (t.cpu() for t in policy.act(obs.to(device)))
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
                            _, _, tail = policy(torch.as_tensor(final[i]).unsqueeze(0).to(device))
                        buffers["rewards"][step, i] += args.gamma * tail.item()
            for i in np.flatnonzero(terminated | truncated):
                done_info = info.get("final_info", info)
                progress = done_info["progress"][i] if "progress" in done_info else None
                if progress is not None:
                    finished_episodes.append((float(progress), bool(done_info["finished"][i])))
            obs = torch.as_tensor(next_obs)

        play_seconds = time.time() - play_started
        learn_started = time.time()
        with torch.no_grad():
            _, _, next_value = policy(obs.to(device))
        next_value = next_value.cpu()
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
                batch_obs = flat["obs"][batch].to(device, non_blocking=True)
                log_prob, entropy, value, steering, hop_logit = policy.evaluate_actions(
                    batch_obs, flat["actions"][batch].to(device))
                value_loss = 0.5 * (flat_ret[batch].to(device) - value).pow(2).mean()
                if warmup:   # value head only: protects the imitation policy from a random critic
                    critic_optimizer.zero_grad()
                    value_loss.backward()
                    critic_optimizer.step()
                    stats.append((0.0, value_loss.item(), 0.0, entropy.mean().item()))
                    continue
                adv = flat_adv[batch].to(device)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                ratio = (log_prob - flat["log_probs"][batch].to(device)).exp()
                policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
                with torch.no_grad():
                    ref_steering, ref_hop, _ = reference(batch_obs)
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

        learn_seconds = time.time() - learn_started
        minutes = (time.time() - started) / 60
        recent = finished_episodes[-20:]
        mean = np.mean(stats, axis=0)
        log_writer.writerow([update, f"{minutes:.1f}", update * args.steps * args.envs, len(finished_episodes),
                             f"{np.mean([p for p, _ in recent]):.1f}" if recent else "",
                             sum(f for _, f in recent), f"{buffers['rewards'].sum(0).mean():.2f}",
                             *(f"{v:.4f}" for v in mean)])
        log.flush()
        timing = f"play {play_seconds:.0f} s, learn {learn_seconds:.0f} s"
        print(f"update {update} ({minutes:.1f} min, {timing}{', critic warm-up' if warmup else ''}): "
              f"episodes {len(finished_episodes)}, recent progress "
              f"{np.mean([p for p, _ in recent]):.1f}" if recent else
              f"update {update} ({minutes:.1f} min, {timing}{', critic warm-up' if warmup else ''})")
        if update % args.eval_every == 0:
            best = evaluate_and_save(update, minutes, best)

    best = evaluate_and_save(update, (time.time() - started) / 60, best)
    save(policy, source, out / "last.pt", {"update": update}, cue)
    envs.close()
    log.close()
    evals.close()
    print(f"Done after {update} updates. Best greedy race saved to {out / 'best.pt'}")


if __name__ == "__main__":
    main()
