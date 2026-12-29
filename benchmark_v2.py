"""V2 benchmark distribution report and plain/recurrent PPO calibration."""
import argparse
import csv
import json
import os
import statistics
import time
from collections import Counter, deque

import numpy as np
import torch
from torch.distributions import Categorical

from agent import Agent, Config
from diagnostic_stage35 import RecurrentPPO, _set_seed
from env import (
    DEFAULT_MAX_STEPS,
    DEFAULT_N_OBSTACLES,
    DEFAULT_SIZE,
    TRAIN_SEEDS,
    VALIDATION_SEEDS,
    V2_DIRECTIONS,
    V2_MIN_PATH_LEN,
    GridWorld,
    GridWorldV2,
    make_layout,
    make_layout_v2,
)


BUDGET = 200_000
ROLLOUT_STEPS = 500
SEEDS = (0, 1, 2)
COMMON_GOAL_COUNT = 8
VALIDATION_EPISODES_PER_LAYOUT = 2


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _append_csv(path, row):
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def _v1_distribution(out_dir):
    rows, counts_by_split = [], {}
    for split, seeds in (("train", TRAIN_SEEDS), ("validation", VALIDATION_SEEDS)):
        goals = Counter(make_layout(seed)[1] for seed in seeds)
        counts_by_split[split] = goals
        total = len(seeds)
        for y in range(DEFAULT_SIZE):
            for x in range(DEFAULT_SIZE):
                position = (x, y)
                rows.append({
                    "split": split,
                    "x": x,
                    "y": y,
                    "count": goals.get(position, 0),
                    "share": goals.get(position, 0) / total,
                })
    _write_csv(os.path.join(out_dir, "v1_goal_distribution.csv"), rows)
    common = counts_by_split["train"].most_common(COMMON_GOAL_COUNT)
    common_rows = []
    for rank, (position, count) in enumerate(common, start=1):
        common_rows.append({
            "rank": rank,
            "x": position[0],
            "y": position[1],
            "train_count": count,
            "train_share": count / len(TRAIN_SEEDS),
            "validation_count": counts_by_split["validation"].get(position, 0),
            "validation_share": (
                counts_by_split["validation"].get(position, 0)
                / len(VALIDATION_SEEDS)
            ),
        })
    _write_csv(
        os.path.join(out_dir, "v1_common_goal_cells.csv"), common_rows
    )
    return counts_by_split, [position for position, _ in common]


def _shortest_path_actions(grid, start, target):
    moves = GridWorld.MOVES
    queue = deque([start])
    previous = {start: None}
    action_from = {}
    while queue:
        x, y = queue.popleft()
        if (x, y) == target:
            break
        for action, (dx, dy) in enumerate(moves):
            next_position = (x + int(dx), y + int(dy))
            nx, ny = next_position
            if (
                0 <= nx < grid.shape[1]
                and 0 <= ny < grid.shape[0]
                and grid[ny, nx] == 0
                and next_position not in previous
            ):
                previous[next_position] = (x, y)
                action_from[next_position] = action
                queue.append(next_position)
    if target not in previous:
        return None
    actions = []
    current = target
    while current != start:
        actions.append(action_from[current])
        current = previous[current]
    return list(reversed(actions))


def _scripted_v1_sweep(common_goals, out_dir):
    rows = []
    for seed in VALIDATION_SEEDS:
        env = GridWorld(seed=seed, split="validation")
        obs = env.reset()
        steps = 0
        success = False
        done = False
        for waypoint in common_goals:
            route = _shortest_path_actions(
                env.grid, tuple(env.pos), waypoint
            )
            if route is None:
                continue
            for action in route:
                obs, _, done, info = env.step(action)
                steps += 1
                if done:
                    success = bool(info["success"])
                    break
            if done:
                break
        rows.append({
            "layout_seed": seed,
            "goal_x": env.goal[0],
            "goal_y": env.goal[1],
            "goal_in_sweep": int(tuple(env.goal) in common_goals),
            "success": int(success),
            "steps": steps,
            "max_steps": env.max_steps,
        })
    _write_csv(os.path.join(out_dir, "v1_scripted_sweep_validation.csv"), rows)
    return rows


class _V2EpisodeStream:
    def __init__(self, base_env, seeds):
        self._base_env = base_env
        self._seeds = tuple(int(seed) for seed in seeds)
        self._index = 0
        self._has_reset = False
        self.used_this_rollout = []
        stream = self

        class PolicyEnvironment:
            def reset(self):
                return stream._reset()

            def step(self, action):
                return stream._step(action)

        self.policy_env = PolicyEnvironment()

    def _reset(self):
        if self._has_reset:
            self._index = (self._index + 1) % len(self._seeds)
            self._base_env.set_layout(self._seeds[self._index])
        self._has_reset = True
        return self._base_env.reset()

    def _step(self, action):
        seed = self._seeds[self._index]
        if not self.used_this_rollout or self.used_this_rollout[-1] != seed:
            self.used_this_rollout.append(seed)
        return self._base_env.step(action)


def _make_ppo(seed, env):
    cfg = Config.from_preset(
        "ppo",
        context_dim=0,
        h_dim=64,
        n_steps=ROLLOUT_STEPS,
        epochs=4,
        minibatch=128,
    )
    return Agent(cfg, env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=seed)


@torch.no_grad()
def _evaluate_v2(agent, method, episodes_per_layout=VALIDATION_EPISODES_PER_LAYOUT):
    torch_state = torch.get_rng_state().clone()
    numpy_state = np.random.get_state()
    agent_rng_state = agent.rng.get_state() if method == "ppo" else None
    successes, returns, entropies = [], [], []
    try:
        for seed in VALIDATION_SEEDS:
            env = GridWorldV2(seed=seed, split="validation")
            for _ in range(episodes_per_layout):
                obs = env.reset()
                history = deque(maxlen=16)
                episode_return = 0.0
                for _ in range(env.max_steps):
                    if method == "recurrent_ppo":
                        sequence = agent._window(history, obs)
                        logits, _ = agent.model(torch.as_tensor(sequence).unsqueeze(0))
                    else:
                        state = torch.cat([
                            agent.enc(agent.T(obs)), agent.current_context()
                        ])
                        logits, _ = agent.ac(state, agent.zoh(0))
                    distribution = Categorical(logits=logits)
                    action = distribution.sample()
                    entropies.append(float(distribution.entropy().item()))
                    next_obs, reward, done, info = env.step(int(action.item()))
                    episode_return += reward
                    if method == "recurrent_ppo":
                        history.append(np.asarray(obs, dtype=np.float32).copy())
                    obs = next_obs
                    if done:
                        successes.append(float(info["success"]))
                        returns.append(float(episode_return))
                        break
        expected = len(VALIDATION_SEEDS) * episodes_per_layout
        if len(successes) != expected:
            raise RuntimeError(
                f"Expected {expected} v2 validation episodes, got {len(successes)}"
            )
    finally:
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
        if method == "ppo":
            agent.rng.set_state(agent_rng_state)
    return {
        "validation_success": float(np.mean(successes)),
        "validation_return": float(np.mean(returns)),
        "validation_entropy": float(np.mean(entropies)),
        "validation_episodes": len(successes),
    }


def _run_calibration(method, seed, budget, out_dir, rollout_rows):
    _set_seed(seed)
    order = np.random.RandomState(seed + 9157).permutation(TRAIN_SEEDS)
    train_seeds = [int(value) for value in order]
    base_env = GridWorldV2(seed=train_seeds[0], split="train")
    stream = _V2EpisodeStream(base_env, train_seeds)
    env = stream.policy_env
    agent = (
        _make_ppo(seed, base_env)
        if method == "ppo"
        else RecurrentPPO(base_env.obs_dim, base_env.N_ACTIONS, seed)
    )
    total_successes = total_episodes = 0
    started = time.perf_counter()
    rollout = 0
    while agent.total_steps < budget:
        remaining = budget - agent.total_steps
        target = min(ROLLOUT_STEPS, remaining)
        stream.used_this_rollout = []
        if method == "ppo":
            agent.cfg.n_steps = target
            batch, high_rollout, stats = agent.collect(env)
            stats = agent.update(batch, high_rollout, stats)
            success_count = stats["successes"]
            episode_count = stats["completed_episodes"]
            entropy = stats["action_entropy"]
            advantage_std = stats["advantage_std_pre_norm"]
        else:
            batch = agent.collect(env, target)
            entropy = agent.update(batch)
            success_count = batch["successes"]
            episode_count = batch["completed_episodes"]
            advantage_std = batch["advantage_std_pre_norm"]
        total_successes += success_count
        total_episodes += episode_count
        row = {
            "method": method,
            "seed": seed,
            "rollout": rollout,
            "steps": len(batch["obs"]) if method == "ppo" else len(batch["actions"]),
            "total_steps": agent.total_steps,
            "layout_count": len(set(stream.used_this_rollout)),
            "layouts_used": json.dumps(sorted(set(stream.used_this_rollout))),
            "successes": success_count,
            "episodes_completed": episode_count,
            "success_rate": (
                success_count / episode_count if episode_count else ""
            ),
            "advantage_std_pre_norm": advantage_std,
            "entropy": entropy,
        }
        rollout_rows.append(row)
        _append_csv(os.path.join(out_dir, "rollouts.csv"), row)
        rollout += 1

    recent = list(agent.episode_history)
    validation = _evaluate_v2(agent, method)
    row = {
        "method": method,
        "seed": seed,
        "steps": agent.total_steps,
        "training_episodes": total_episodes,
        "training_successes": total_successes,
        "training_success_rate": (
            total_successes / total_episodes if total_episodes else float("nan")
        ),
        "final_100_train_success": float(np.mean([
            episode[0] for episode in recent[-100:]
        ])) if recent else float("nan"),
        "mean_advantage_std_pre_norm": float(np.mean([
            item["advantage_std_pre_norm"] for item in rollout_rows
            if item["method"] == method and item["seed"] == seed
        ])),
        "mean_rollout_entropy": float(np.mean([
            item["entropy"] for item in rollout_rows
            if item["method"] == method and item["seed"] == seed
        ])),
        **validation,
        "wall_seconds": time.perf_counter() - started,
    }
    return row


def _v2_distributions(out_dir):
    start_rows, goal_rows, direction_rows = [], [], []
    for split, seeds in (("train", TRAIN_SEEDS), ("validation", VALIDATION_SEEDS)):
        starts, goals, directions = Counter(), Counter(), Counter()
        for seed in seeds:
            _, start, goal, direction = make_layout_v2(seed)
            starts[start] += 1
            goals[goal] += 1
            directions[direction] += 1
        for y in range(DEFAULT_SIZE):
            for x in range(DEFAULT_SIZE):
                start_rows.append({
                    "split": split, "x": x, "y": y,
                    "count": starts.get((x, y), 0),
                    "share": starts.get((x, y), 0) / len(seeds),
                })
                goal_rows.append({
                    "split": split, "x": x, "y": y,
                    "count": goals.get((x, y), 0),
                    "share": goals.get((x, y), 0) / len(seeds),
                })
        for direction in V2_DIRECTIONS:
            direction_rows.append({
                "split": split,
                "direction": direction,
                "count": directions[direction],
                "share": directions[direction] / len(seeds),
            })
    _write_csv(
        os.path.join(out_dir, "v2_start_position_distribution.csv"), start_rows
    )
    _write_csv(
        os.path.join(out_dir, "v2_goal_position_distribution.csv"), goal_rows
    )
    _write_csv(
        os.path.join(out_dir, "v2_goal_direction_distribution.csv"),
        direction_rows,
    )
    return start_rows, goal_rows, direction_rows


def _write_summary(rows, out_dir):
    summary = []
    for method in ("ppo", "recurrent_ppo"):
        for metric in (
            "training_success_rate", "final_100_train_success",
            "mean_advantage_std_pre_norm", "mean_rollout_entropy",
            "validation_success", "validation_return", "validation_entropy",
            "wall_seconds",
        ):
            values = [float(row[metric]) for row in rows
                      if row["method"] == method]
            summary.append({
                "method": method,
                "metric": metric,
                "n": len(values),
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "sample_std": (
                    statistics.stdev(values) if len(values) > 1 else 0.0
                ),
            })
    _write_csv(os.path.join(out_dir, "summary.csv"), summary)
    return summary


def _write_report(path, v1_counts, common, sweep_rows, start_rows, goal_rows,
                  direction_rows, run_rows, summary):
    v1_train = v1_counts["train"]
    v1_validation = v1_counts["validation"]
    v1_top_mass = sum(v1_train[position] for position in common)
    sweep_success = np.mean([row["success"] for row in sweep_rows])
    start_count = Counter()
    direction_count = Counter()
    for row in start_rows:
        if row["split"] == "train":
            start_count[(row["x"], row["y"])] = int(row["count"])
    for row in direction_rows:
        if row["split"] == "train":
            direction_count[row["direction"]] = int(row["count"])
    active_starts = [count for count in start_count.values() if count > 0]
    quadrants = {}
    for split in ("train", "validation"):
        quadrants[split] = {"start": Counter(), "goal": Counter()}
        for rows, key in ((start_rows, "start"), (goal_rows, "goal")):
            for row in rows:
                if row["split"] != split:
                    continue
                quadrant = (
                    ("N" if row["y"] < DEFAULT_SIZE // 2 else "S")
                    + ("W" if row["x"] < DEFAULT_SIZE // 2 else "E")
                )
                quadrants[split][key][quadrant] += int(row["count"])
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("# Benchmark v2 diagnostic and calibration\n\n")
        stream.write(
            "All layout-distribution analyses and calibrations use TRAIN seeds "
            "0–199 and VALIDATION seeds 1000–1049 only. TEST seeds are neither "
            "generated nor read. Benchmark v1's implementation and frozen "
            "parameters remain unchanged.\n\n"
        )
        stream.write("## V1 goal distribution and scripted sweep\n\n")
        stream.write(
            f"V1's {len(TRAIN_SEEDS)} TRAIN layouts used "
            f"{len(v1_train)} distinct goal cells; its {len(VALIDATION_SEEDS)} "
            f"VALIDATION layouts used {len(v1_validation)} distinct goal cells. "
            "The complete grid-cell counts are in `v1_goal_distribution.csv`. "
            "The most frequent TRAIN goal cells "
            f"(top {len(common)}) account for {v1_top_mass}/{len(TRAIN_SEEDS)} "
            f"layouts ({v1_top_mass / len(TRAIN_SEEDS):.1%}). They are listed "
            "in `v1_common_goal_cells.csv`.\n\n"
        )
        stream.write(
            f"A scripted obstacle-aware sweep that visits those common cells in "
            f"TRAIN frequency order, without reading the goal, succeeded on "
            f"{int(sum(row['success'] for row in sweep_rows))}/"
            f"{len(sweep_rows)} VALIDATION layouts ({sweep_success:.1%}). "
            "This baseline uses the full obstacle map for navigation and is "
            "reported as a scripted reference, not a policy-fair comparison. "
            "Per-layout outcomes are in `v1_scripted_sweep_validation.csv`.\n\n"
        )
        stream.write("## V2 design\n\n")
        stream.write(
            f"V2 uses a {DEFAULT_SIZE}x{DEFAULT_SIZE} grid, {DEFAULT_N_OBSTACLES} "
            f"obstacles, minimum Manhattan/path length {V2_MIN_PATH_LEN}, and "
            f"{DEFAULT_MAX_STEPS} steps. Starts are sampled from feasible free "
            "cells for the selected direction. Goal directions are the eight "
            "45-degree compass sectors (E, NE, N, NW, W, SW, S, SE); a seeded "
            "random permutation gives one of each direction per block of eight "
            "layout seeds. Training draws a new TRAIN seed after every episode "
            "reset. The 52-D observation contains no goal or direction label, "
            "and the learner's environment view exposes only reset and step.\n\n"
        )
        stream.write(
            f"V2 TRAIN starts occupy {len(active_starts)} distinct cells; among "
            f"occupied cells, per-cell counts range from {min(active_starts)} "
            f"to {max(active_starts)}. TRAIN direction counts: "
            f"{', '.join(f'{name}={direction_count[name]}' for name in V2_DIRECTIONS)}. "
            f"Start quadrant counts (NW, NE, SW, SE) are "
            f"{tuple(quadrants['train']['start'][q] for q in ('NW','NE','SW','SE'))} "
            f"for TRAIN and "
            f"{tuple(quadrants['validation']['start'][q] for q in ('NW','NE','SW','SE'))} "
            "for VALIDATION; goal quadrant counts are "
            f"{tuple(quadrants['train']['goal'][q] for q in ('NW','NE','SW','SE'))} "
            f"and {tuple(quadrants['validation']['goal'][q] for q in ('NW','NE','SW','SE'))}. "
            "Full start, goal, and direction distributions for TRAIN and "
            "VALIDATION are in the corresponding `v2_*_distribution.csv` files.\n\n"
        )
        stream.write(
            f"Calibration budget: {BUDGET:,} training steps per seed, 3 matched "
            "seeds per method, new TRAIN layout every episode, and 100 sampled-action "
            "VALIDATION episodes per seed (two per each of 50 layouts). Results "
            "are descriptive, not a significance test.\n\n"
        )
        stream.write("## Per-seed calibration results\n\n")
        stream.write(
            "| Method | Seed | Train success | Last-100 train success | "
            "Validation success | Mean pre-norm advantage SD | Mean entropy |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n"
        )
        for row in run_rows:
            stream.write(
                f"| {row['method']} | {row['seed']} | "
                f"{row['training_success_rate']:.3f} | "
                f"{row['final_100_train_success']:.3f} | "
                f"{row['validation_success']:.3f} | "
                f"{row['mean_advantage_std_pre_norm']:.4f} | "
                f"{row['mean_rollout_entropy']:.4f} |\n"
            )
        stream.write("\n## Across-seed summary\n\n")
        stream.write(
            "| Method | Metric | n | Mean | Median | Sample SD |\n"
            "|---|---|---:|---:|---:|---:|\n"
        )
        for row in summary:
            stream.write(
                f"| {row['method']} | {row['metric']} | {row['n']} | "
                f"{row['mean']:.4f} | {row['median']:.4f} | "
                f"{row['sample_std']:.4f} |\n"
            )
        stream.write(
            "\nPer-rollout results, including the layouts actually used, successes, "
            "pre-normalization advantage standard deviation, and entropy, are in "
            "`rollouts.csv`.\n"
        )


def run(out_dir, budget=BUDGET):
    if budget <= 0:
        raise ValueError("budget must be positive")
    os.makedirs(out_dir, exist_ok=True)
    expected_outputs = (
        "REPORT.md", "per_seed.csv", "rollouts.csv", "summary.csv",
        "v1_goal_distribution.csv", "v1_common_goal_cells.csv",
        "v1_scripted_sweep_validation.csv", "v2_start_position_distribution.csv",
        "v2_goal_position_distribution.csv", "v2_goal_direction_distribution.csv",
    )
    existing = [name for name in expected_outputs
                if os.path.exists(os.path.join(out_dir, name))]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")
    v1_counts, common = _v1_distribution(out_dir)
    sweep_rows = _scripted_v1_sweep(common, out_dir)
    start_rows, goal_rows, direction_rows = _v2_distributions(out_dir)

    run_rows, rollout_rows = [], []
    for method in ("ppo", "recurrent_ppo"):
        for seed in SEEDS:
            row = _run_calibration(method, seed, budget, out_dir, rollout_rows)
            run_rows.append(row)
            _append_csv(os.path.join(out_dir, "per_seed.csv"), row)
            print(
                f"[v2 {method} seed={seed}] train="
                f"{row['training_success_rate']:.3f} validation="
                f"{row['validation_success']:.3f} steps={row['steps']}",
                flush=True,
            )
    summary = _write_summary(run_rows, out_dir)
    _write_report(
        os.path.join(out_dir, "REPORT.md"), v1_counts, common, sweep_rows,
        start_rows, goal_rows, direction_rows, run_rows, summary,
    )
    print(
        f"benchmark_v2_results={os.path.abspath(out_dir)} "
        f"runs={len(run_rows)} rollouts={len(rollout_rows)} "
        f"scripted_v1_validation_success={sweep_success_text(sweep_rows)}",
        flush=True,
    )


def sweep_success_text(rows):
    return f"{np.mean([row['success'] for row in rows]):.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="diagnostics/benchmark_v2")
    parser.add_argument("--budget", type=int, default=BUDGET)
    args = parser.parse_args()
    run(args.out, args.budget)


if __name__ == "__main__":
    main()
