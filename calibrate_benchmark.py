"""Calibrate gridworld difficulty. Does not sample or evaluate the TEST split."""
import argparse
import json
import time

import numpy as np
import torch

from agent import Agent, Config
from env import (
    DEFAULT_MAX_STEPS,
    DEFAULT_MIN_PATH_LEN,
    DEFAULT_N_OBSTACLES,
    DEFAULT_SIZE,
    GridWorld,
    TRAIN_SEEDS,
    VALIDATION_SEEDS,
    make_layout,
    shortest_path_len,
)
from train import run_episode


def _environment(seed, split, args):
    return GridWorld(
        size=args.size,
        n_obstacles=args.n_obstacles,
        min_path_len=args.min_path_len,
        max_steps=args.max_steps,
        seed=seed,
        split=split,
    )


def shortest_path_stats(seeds, args):
    distances = []
    for seed in seeds:
        grid, goal = make_layout(seed, args.size, args.n_obstacles, args.min_path_len)
        distance = shortest_path_len(grid, (1, (args.size - 1) // 2), goal)
        if distance is None:
            raise RuntimeError(f"Generated unreachable layout for seed {seed}")
        distances.append(distance)
    return np.asarray(distances, dtype=np.float64)


def random_policy_success(seeds, episodes, args, rng_seed):
    rng = np.random.RandomState(rng_seed)
    successes = []
    for seed in seeds:
        env = _environment(seed, "train", args)
        for _ in range(episodes):
            obs = env.reset()
            for _ in range(env.max_steps):
                obs, _, done, info = env.step(int(rng.randint(env.N_ACTIONS)))
                if done:
                    successes.append(float(info["success"]))
                    break
    return float(np.mean(successes))


def train_ppo(seed, train_seeds, steps, args):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    layout_rng = np.random.RandomState(seed + 7919)
    layout_seed = int(layout_rng.choice(train_seeds))
    env = _environment(layout_seed, "train", args)
    cfg = Config.from_preset("ppo")
    agent = Agent(cfg, env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=seed)
    started = time.perf_counter()

    while agent.total_steps < steps:
        agent.cfg.n_steps = min(512, steps - agent.total_steps)
        batch, rollout, stats = agent.collect(env)
        stats = agent.update(batch, rollout, stats)
        if agent.total_steps % 50000 < len(batch["obs"]):
            print(
                f"[ppo seed={seed}] steps={agent.total_steps} "
                f"train_success={stats['succ']:.3f} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
        layout_seed = int(layout_rng.choice(train_seeds))
        env.set_layout(layout_seed)
        agent.obs = None
        agent.need_skill = True
    return agent


def validation_success(agent, seeds, episodes, args):
    agent_rng_state = agent.rng.get_state()
    torch_rng_state = torch.get_rng_state()
    results = []
    try:
        for seed in seeds:
            env = _environment(seed, "validation", args)
            successes = [run_episode(agent, env)[0] for _ in range(episodes)]
            results.append(float(np.mean(successes)))
    finally:
        agent.rng.set_state(agent_rng_state)
        torch.set_rng_state(torch_rng_state)
    return np.asarray(results, dtype=np.float64)


def calibrate(args):
    train_seeds = TRAIN_SEEDS[:args.layouts]
    validation_seeds = VALIDATION_SEEDS[:args.layouts]
    if len(train_seeds) != args.layouts or len(validation_seeds) != args.layouts:
        raise ValueError("Requested layout count exceeds a declared seed pool")

    distances = shortest_path_stats(train_seeds, args)
    random_success = random_policy_success(
        train_seeds, args.episodes, args, args.random_seed
    )
    seed_results = []
    for seed in range(args.seeds):
        agent = train_ppo(seed, train_seeds, args.steps, args)
        success = validation_success(agent, validation_seeds, args.episodes, args)
        seed_results.append(float(success.mean()))
        print(
            f"[ppo seed={seed}] validation_success={success.mean():.3f} "
            f"per_layout={np.array2string(success, precision=2, separator=',')}",
            flush=True,
        )

    ppo_mean = float(np.mean(seed_results))
    ppo_std = float(np.std(seed_results, ddof=1)) if len(seed_results) > 1 else 0.0
    target_met = random_success < 0.01 and 0.30 <= ppo_mean <= 0.60
    print("CALIBRATION CONFIG:", json.dumps({
        "size": args.size,
        "n_obstacles": args.n_obstacles,
        "min_path_len": args.min_path_len,
        "max_steps": args.max_steps,
        "train_steps_per_seed": args.steps,
        "ppo_seeds": args.seeds,
        "episodes_per_layout": args.episodes,
        "layouts_per_split": args.layouts,
    }, sort_keys=True))
    print(
        "TRAIN shortest path (moves): "
        f"n={len(distances)} mean={distances.mean():.2f} "
        f"std={distances.std(ddof=1):.2f} min={distances.min():.0f} "
        f"median={np.median(distances):.0f} max={distances.max():.0f}"
    )
    print(f"TRAIN random-policy success: {random_success:.4f}")
    print(
        "VALIDATION PPO success across seeds: "
        f"mean={ppo_mean:.4f} std={ppo_std:.4f} "
        f"per_seed={np.array2string(np.asarray(seed_results), precision=4, separator=',')}"
    )
    print(f"CALIBRATION TARGET MET: {target_met}")
    return target_met


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--n-obstacles", type=int, default=DEFAULT_N_OBSTACLES)
    parser.add_argument("--min-path-len", type=int, default=DEFAULT_MIN_PATH_LEN)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--layouts", type=int, default=50)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=2026)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(0 if calibrate(parse_args()) else 2)
