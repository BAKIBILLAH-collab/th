"""V2 blind baselines, learning curves, and extended PPO training."""
import argparse
import csv
import os
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark_v2 import (
    BUDGET,
    ROLLOUT_STEPS,
    SEEDS,
    VALIDATION_EPISODES_PER_LAYOUT,
    _V2EpisodeStream,
    _evaluate_v2,
    _make_ppo,
    _set_seed,
)
from diagnostic_stage35 import RecurrentPPO
from env import DEFAULT_SIZE, TRAIN_SEEDS, VALIDATION_SEEDS, GridWorldV2


EXTENDED_BUDGET = 1_000_000
CHECKPOINT_EVERY = 100_000
BASELINE_SEEDS = (0, 1, 2)
BASELINE_EPISODES_PER_LAYOUT = 2


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _position(obs):
    return (
        int(round(float(obs[0]) * (DEFAULT_SIZE - 1))),
        int(round(float(obs[1]) * (DEFAULT_SIZE - 1))),
    )


class ScriptedExplorer:
    """Frontier explorer using only 52-D observations and episode-local memory."""

    MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0))

    def __init__(self, seed=0):
        self.rng = np.random.RandomState(seed)
        self.reset()

    def reset(self):
        self.known = np.full((DEFAULT_SIZE, DEFAULT_SIZE), -1, dtype=np.int8)
        self.visits = np.zeros((DEFAULT_SIZE, DEFAULT_SIZE), dtype=np.int16)

    def _update_map(self, obs):
        x, y = _position(obs)
        obstacles = np.asarray(obs[2:27]).reshape(5, 5)
        local_visits = np.asarray(obs[27:52]).reshape(5, 5)
        for patch_y in range(5):
            for patch_x in range(5):
                gx, gy = x + patch_x - 2, y + patch_y - 2
                if 0 <= gx < DEFAULT_SIZE and 0 <= gy < DEFAULT_SIZE:
                    self.known[gy, gx] = int(obstacles[patch_y, patch_x] > 0.5)
                    self.visits[gy, gx] = max(
                        self.visits[gy, gx],
                        int(round(float(local_visits[patch_y, patch_x]) * 5)),
                    )
        self.known[y, x] = 0
        self.visits[y, x] += 1
        return x, y

    def _reachable(self, start):
        queue = deque([start])
        parent = {start: None}
        action_from = {}
        while queue:
            x, y = queue.popleft()
            for action, (dx, dy) in enumerate(self.MOVES):
                nxt = (x + dx, y + dy)
                nx, ny = nxt
                if (
                    0 <= nx < DEFAULT_SIZE
                    and 0 <= ny < DEFAULT_SIZE
                    and self.known[ny, nx] == 0
                    and nxt not in parent
                ):
                    parent[nxt] = (x, y)
                    action_from[nxt] = action
                    queue.append(nxt)
        return parent, action_from

    def _first_action(self, start, target, parent, action_from):
        if target == start:
            return None
        current = target
        while parent[current] != start:
            current = parent[current]
        return action_from[current]

    def act(self, obs):
        position = self._update_map(np.asarray(obs, dtype=np.float32))
        parent, action_from = self._reachable(position)
        candidates = []
        for cell in parent:
            x, y = cell
            frontier = any(
                0 <= x + dx < DEFAULT_SIZE
                and 0 <= y + dy < DEFAULT_SIZE
                and self.known[y + dy, x + dx] == -1
                for dx, dy in self.MOVES
            )
            if frontier:
                candidates.append(cell)
        candidates.sort(
            key=lambda cell: (
                self.visits[cell[1], cell[0]],
                abs(cell[0] - position[0]) + abs(cell[1] - position[1]),
                cell[1],
                cell[0],
            )
        )
        for target in candidates:
            action = self._first_action(position, target, parent, action_from)
            if action is not None:
                return action

        least_visited = [
            cell for cell in parent
            if cell != position
        ]
        least_visited.sort(
            key=lambda cell: (
                self.visits[cell[1], cell[0]],
                cell[1],
                cell[0],
            )
        )
        for target in least_visited:
            action = self._first_action(position, target, parent, action_from)
            if action is not None:
                return action
        return int(self.rng.randint(len(self.MOVES)))


def evaluate_blind_baselines(out_dir):
    rows = []
    for method in ("random", "scripted_explorer"):
        for seed in BASELINE_SEEDS:
            rng = np.random.RandomState(seed + 4201)
            successes, returns = [], []
            for layout_seed in VALIDATION_SEEDS:
                env = GridWorldV2(seed=layout_seed, split="validation")
                for episode in range(BASELINE_EPISODES_PER_LAYOUT):
                    obs = env.reset()
                    explorer = ScriptedExplorer(seed + episode) if method == "scripted_explorer" else None
                    episode_return = 0.0
                    for _ in range(env.max_steps):
                        if method == "random":
                            action = int(rng.randint(env.N_ACTIONS))
                        else:
                            action = explorer.act(obs)
                        obs, reward, done, info = env.step(action)
                        episode_return += reward
                        if done:
                            successes.append(int(info["success"]))
                            returns.append(episode_return)
                            break
            rows.append({
                "method": method,
                "seed": seed,
                "validation_episodes": len(successes),
                "successes": sum(successes),
                "validation_success": float(np.mean(successes)),
                "validation_return": float(np.mean(returns)),
            })
    _write_csv(os.path.join(out_dir, "blind_baselines_per_seed.csv"), rows)
    summary = []
    for method in ("random", "scripted_explorer"):
        values = [row["validation_success"] for row in rows if row["method"] == method]
        summary.append({
            "method": method,
            "episodes_per_seed": len(VALIDATION_SEEDS) * BASELINE_EPISODES_PER_LAYOUT,
            "mean_success": float(np.mean(values)),
            "median_success": float(np.median(values)),
            "sample_sd": float(np.std(values, ddof=1)),
        })
    _write_csv(os.path.join(out_dir, "blind_baselines_summary.csv"), summary)
    return rows, summary


def plot_existing_learning_curves(source_dir, out_dir):
    with open(os.path.join(source_dir, "rollouts.csv"), newline="", encoding="utf-8") as stream:
        rollout_rows = list(csv.DictReader(stream))
    with open(os.path.join(source_dir, "per_seed.csv"), newline="", encoding="utf-8") as stream:
        seed_rows = list(csv.DictReader(stream))

    curves = []
    for method in ("ppo", "recurrent_ppo"):
        for seed in SEEDS:
            selected = [
                row for row in rollout_rows
                if row["method"] == method and int(row["seed"]) == seed
            ]
            buckets = {}
            for row in selected:
                step = int(row["total_steps"])
                end = min(((step - 1) // 10_000 + 1) * 10_000, BUDGET)
                bucket = buckets.setdefault(end, [0, 0])
                bucket[0] += int(row["successes"])
                bucket[1] += int(row["episodes_completed"])
            for end, (successes, episodes) in sorted(buckets.items()):
                curves.append({
                    "method": method,
                    "seed": seed,
                    "steps": end,
                    "successes": successes,
                    "episodes": episodes,
                    "success_rate": successes / episodes if episodes else "",
                })
    _write_csv(os.path.join(out_dir, "learning_curve_10k.csv"), curves)
    _write_csv(
        os.path.join(out_dir, "learning_curve_final100.csv"),
        [{
            "method": row["method"],
            "seed": int(row["seed"]),
            "steps": int(row["steps"]),
            "final_100_train_success": float(row["final_100_train_success"]),
        } for row in seed_rows],
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = {"ppo": "#1f77b4", "recurrent_ppo": "#d62728"}
    labels = {"ppo": "Plain PPO", "recurrent_ppo": "Recurrent PPO (GRU)"}
    for method in colors:
        method_rows = [row for row in curves if row["method"] == method]
        per_seed = {}
        for row in method_rows:
            per_seed.setdefault(row["seed"], {})[row["steps"]] = row["success_rate"]
            ax.plot(
                row["steps"] / 1000,
                float(row["success_rate"]),
                color=colors[method],
                alpha=0.18,
                linewidth=0.8,
            )
        x = sorted(set(step for values in per_seed.values() for step in values))
        means, stds = [], []
        for step in x:
            values = [values[step] for values in per_seed.values() if step in values]
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
        ax.plot(np.asarray(x) / 1000, means, color=colors[method], linewidth=2.2,
                label=labels[method])
        ax.fill_between(
            np.asarray(x) / 1000,
            np.maximum(0, np.asarray(means) - np.asarray(stds)),
            np.minimum(1, np.asarray(means) + np.asarray(stds)),
            color=colors[method], alpha=0.12,
        )
        finals = [
            float(row["final_100_train_success"])
            for row in seed_rows if row["method"] == method
        ]
        ax.scatter(
            [BUDGET / 1000] * len(finals), finals,
            marker="D", s=38, edgecolors="black", linewidths=0.5,
            color=colors[method], zorder=5,
        )
        ax.scatter(
            [BUDGET / 1000], [float(np.mean(finals))],
            marker="*", s=150, edgecolors="black", linewidths=0.7,
            color=colors[method], zorder=6,
        )
    ax.set(xlabel="Training environment steps (thousands)",
           ylabel="Episode success rate",
           title="V2 learning curves (10k-step success bins; diamonds = final 100 episodes)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "learning_curves_200k.png"), dpi=160)
    plt.close(fig)
    return curves


def _run_extended(method, seed, out_dir):
    _set_seed(seed)
    order = np.random.RandomState(seed + 9157).permutation(TRAIN_SEEDS)
    train_seeds = [int(value) for value in order]
    base_env = GridWorldV2(seed=train_seeds[0], split="train")
    stream = _V2EpisodeStream(base_env, train_seeds)
    agent = (
        _make_ppo(seed, base_env)
        if method == "ppo"
        else RecurrentPPO(base_env.obs_dim, base_env.N_ACTIONS, seed)
    )
    checkpoints = []
    while agent.total_steps < EXTENDED_BUDGET:
        next_checkpoint = min(
            ((agent.total_steps // CHECKPOINT_EVERY) + 1) * CHECKPOINT_EVERY,
            EXTENDED_BUDGET,
        )
        while agent.total_steps < next_checkpoint:
            target = min(ROLLOUT_STEPS, next_checkpoint - agent.total_steps)
            if method == "ppo":
                agent.cfg.n_steps = target
                batch, high_rollout, stats = agent.collect(stream.policy_env)
                agent.update(batch, high_rollout, stats)
                successes = stats["successes"]
                episodes = stats["completed_episodes"]
                entropy = stats["action_entropy"]
                advantage_std = stats["advantage_std_pre_norm"]
            else:
                batch = agent.collect(stream.policy_env, target)
                entropy = agent.update(batch)
                successes = batch["successes"]
                episodes = batch["completed_episodes"]
                advantage_std = batch["advantage_std_pre_norm"]
            _append_rollout(os.path.join(out_dir, "extended_rollouts.csv"), {
                "method": method,
                "seed": seed,
                "steps": agent.total_steps,
                "successes": successes,
                "episodes_completed": episodes,
                "success_rate": successes / episodes if episodes else "",
                "entropy": entropy,
                "advantage_std_pre_norm": advantage_std,
            })
        checkpoint = {
            "method": method,
            "seed": seed,
            "steps": agent.total_steps,
            "final_100_train_success": float(np.mean([
                episode[0] for episode in list(agent.episode_history)[-100:]
            ])),
            **_evaluate_v2(agent, method),
        }
        checkpoints.append(checkpoint)
        _append_rollout(os.path.join(out_dir, "extended_checkpoints.csv"), checkpoint)
        print(
            f"[extended {method} seed={seed}] step={agent.total_steps} "
            f"train100={checkpoint['final_100_train_success']:.3f} "
            f"validation={checkpoint['validation_success']:.3f}",
            flush=True,
        )
    return checkpoints


def _append_rollout(path, row):
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def run_extended(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    names = ("extended_rollouts.csv", "extended_checkpoints.csv")
    if any(os.path.exists(os.path.join(out_dir, name)) for name in names):
        raise FileExistsError(f"Refusing to overwrite extended outputs in {out_dir}")
    all_checkpoints = []
    for method in ("ppo", "recurrent_ppo"):
        for seed in SEEDS:
            all_checkpoints.extend(_run_extended(method, seed, out_dir))
    _write_csv(os.path.join(out_dir, "extended_summary.csv"), all_checkpoints)
    plot_extended_learning_curves(
        os.path.join(out_dir, "extended_checkpoints.csv"),
        os.path.join(out_dir, "learning_curves_1m.png"),
    )


def plot_extended_learning_curves(checkpoint_path, output_path):
    with open(checkpoint_path, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, metric, title in (
        (axes[0], "validation_success", "Validation success"),
        (axes[1], "final_100_train_success", "Final-100 training success"),
    ):
        for method, color, label in (
            ("ppo", "#1f77b4", "Plain PPO"),
            ("recurrent_ppo", "#d62728", "Recurrent PPO (GRU)"),
        ):
            method_rows = [row for row in rows if row["method"] == method]
            by_seed = {}
            for row in method_rows:
                by_seed.setdefault(int(row["seed"]), []).append(row)
            for seed, seed_rows in by_seed.items():
                seed_rows.sort(key=lambda row: int(row["steps"]))
                axis.plot(
                    [int(row["steps"]) / 1000 for row in seed_rows],
                    [float(row[metric]) for row in seed_rows],
                    color=color, alpha=0.25, linewidth=0.9,
                )
            means = {}
            for row in method_rows:
                means.setdefault(int(row["steps"]), []).append(float(row[metric]))
            x = sorted(means)
            y = [float(np.mean(means[step])) for step in x]
            sd = [
                float(np.std(means[step], ddof=1)) if len(means[step]) > 1 else 0.0
                for step in x
            ]
            axis.plot(np.asarray(x) / 1000, y, color=color, linewidth=2.2, label=label)
            axis.fill_between(
                np.asarray(x) / 1000,
                np.maximum(0, np.asarray(y) - np.asarray(sd)),
                np.minimum(1, np.asarray(y) + np.asarray(sd)),
                color=color, alpha=0.12,
            )
        axis.set(title=title, xlabel="Training environment steps (thousands)",
                 ylabel="Success rate", ylim=(0, 1))
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="diagnostics/benchmark_v2")
    parser.add_argument("--out", default="diagnostics/benchmark_v2_followup")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.prepare or not args.extended:
        if any(os.path.exists(os.path.join(args.out, name)) for name in (
            "blind_baselines_per_seed.csv", "learning_curves_200k.png"
        )):
            raise FileExistsError(f"Refusing to overwrite follow-up outputs in {args.out}")
        _, summary = evaluate_blind_baselines(args.out)
        plot_existing_learning_curves(args.source, args.out)
        for row in summary:
            print(
                f"[baseline {row['method']}] mean={row['mean_success']:.3f} "
                f"median={row['median_success']:.3f} sd={row['sample_sd']:.3f}",
                flush=True,
            )
    if args.extended:
        run_extended(args.out)


if __name__ == "__main__":
    main()
