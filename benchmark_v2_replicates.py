"""Checkpointed 1M-step v2 PPO replications on additional TRAIN seeds."""
import argparse
import csv
import os
import statistics
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from benchmark_v2 import (
    ROLLOUT_STEPS,
    _V2EpisodeStream,
    _append_csv,
    _evaluate_v2,
    _make_ppo,
    _set_seed,
)
from diagnostic_stage35 import RecurrentPPO
from env import (
    DEFAULT_MAX_STEPS,
    DEFAULT_N_OBSTACLES,
    DEFAULT_SIZE,
    TRAIN_SEEDS,
    V2_MIN_PATH_LEN,
    GridWorldV2,
)


EXTENDED_BUDGET = 1_000_000
CHECKPOINT_EVERY = 100_000
NEW_SEEDS = tuple(range(3, 10))
CHECKPOINT_SCHEMA = 1
LAYOUT_SIGNATURE = (
    DEFAULT_SIZE,
    DEFAULT_N_OBSTACLES,
    V2_MIN_PATH_LEN,
    DEFAULT_MAX_STEPS,
)


def _episode_seeds(seed):
    return [
        int(value)
        for value in np.random.RandomState(seed + 9157).permutation(TRAIN_SEEDS)
    ]


def _new_run(method, seed):
    _set_seed(seed)
    train_seeds = _episode_seeds(seed)
    env = GridWorldV2(seed=train_seeds[0], split="train")
    stream = _V2EpisodeStream(env, train_seeds)
    agent = (
        _make_ppo(seed, env)
        if method == "ppo"
        else RecurrentPPO(env.obs_dim, env.N_ACTIONS, seed)
    )
    return agent, env, stream, train_seeds


def _checkpoint_payload(method, seed, agent, env, stream, train_seeds,
                        checkpoint_row):
    import random

    return {
        "schema": CHECKPOINT_SCHEMA,
        "method": method,
        "seed": seed,
        "budget": EXTENDED_BUDGET,
        "checkpoint_every": CHECKPOINT_EVERY,
        "layout_signature": LAYOUT_SIGNATURE,
        "steps": agent.total_steps,
        "agent": agent,
        "environment": env,
        "train_seeds": train_seeds,
        "stream_index": stream._index,
        "stream_has_reset": stream._has_reset,
        "checkpoint_row": checkpoint_row,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
    }


def _save_checkpoint(path, payload):
    temporary_path = str(path) + ".tmp"
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def _load_checkpoint(path, method, seed):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    expected = {
        "schema": CHECKPOINT_SCHEMA,
        "method": method,
        "seed": seed,
        "budget": EXTENDED_BUDGET,
        "checkpoint_every": CHECKPOINT_EVERY,
        "layout_signature": LAYOUT_SIGNATURE,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                f"Checkpoint {path} has incompatible {key}: "
                f"{payload.get(key)!r} != {value!r}"
            )
    if payload["steps"] != payload["agent"].total_steps:
        raise ValueError(f"Checkpoint {path} has inconsistent step counters")
    if payload["train_seeds"] != _episode_seeds(seed):
        raise ValueError(f"Checkpoint {path} has a different TRAIN seed stream")
    import random

    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    torch.set_rng_state(payload["torch_rng"])

    env = payload["environment"]
    stream = _V2EpisodeStream(env, payload["train_seeds"])
    stream._index = payload["stream_index"]
    stream._has_reset = payload["stream_has_reset"]
    return payload["agent"], env, stream, payload["train_seeds"], payload


def _trim_csv(path, step_field, maximum_step):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows = [row for row in rows if int(row[step_field]) <= maximum_step]
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        os.remove(path)
    return rows


def _append_checkpoint_if_missing(path, row):
    if row is None:
        return
    rows = _read_csv(path)
    if any(
        int(existing["steps"]) == int(row["steps"])
        for existing in rows
    ):
        return
    _append_csv(path, row)


def _checkpoint_row(agent, method, seed):
    final_100 = [episode[0] for episode in list(agent.episode_history)[-100:]]
    if not final_100:
        raise RuntimeError(
            f"No completed training episodes at checkpoint {agent.total_steps}"
        )
    return {
        "method": method,
        "seed": seed,
        "steps": agent.total_steps,
        "final_100_train_success": float(np.mean(final_100)),
        **_evaluate_v2(agent, method),
    }


def _train_one(method, seed, out_dir, resume=True):
    run_dir = Path(out_dir) / f"{method}_seed{seed:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.pt"
    rollout_path = run_dir / "rollouts.csv"
    checkpoint_log_path = run_dir / "checkpoints.csv"
    temporary_checkpoint = Path(str(checkpoint_path) + ".tmp")
    if temporary_checkpoint.exists() and checkpoint_path.exists():
        temporary_checkpoint.unlink()

    if checkpoint_path.exists():
        if not resume:
            raise FileExistsError(
                f"Checkpoint exists at {checkpoint_path}; pass resume to continue"
            )
        agent, env, stream, train_seeds, payload = _load_checkpoint(
            checkpoint_path, method, seed
        )
        _trim_csv(rollout_path, "steps", payload["steps"])
        _trim_csv(checkpoint_log_path, "steps", payload["steps"])
        _append_checkpoint_if_missing(checkpoint_log_path, payload["checkpoint_row"])
        print(
            f"[resume {method} seed={seed}] from {payload['steps']} steps",
            flush=True,
        )
    else:
        if temporary_checkpoint.exists():
            temporary_checkpoint.unlink()
        if any(run_dir.iterdir()):
            raise FileExistsError(
                f"Run files exist without a resumable checkpoint in {run_dir}"
            )
        agent, env, stream, train_seeds = _new_run(method, seed)
        payload = None
        print(f"[start {method} seed={seed}] from 0 steps", flush=True)

    if agent.total_steps >= EXTENDED_BUDGET:
        return _trim_csv(checkpoint_log_path, "steps", EXTENDED_BUDGET)

    while agent.total_steps < EXTENDED_BUDGET:
        target_checkpoint = min(
            ((agent.total_steps // CHECKPOINT_EVERY) + 1) * CHECKPOINT_EVERY,
            EXTENDED_BUDGET,
        )
        while agent.total_steps < target_checkpoint:
            target = min(
                ROLLOUT_STEPS,
                target_checkpoint - agent.total_steps,
            )
            stream.used_this_rollout = []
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
            _append_csv(rollout_path, {
                "method": method,
                "seed": seed,
                "steps": agent.total_steps,
                "successes": successes,
                "episodes_completed": episodes,
                "success_rate": successes / episodes if episodes else "",
                "entropy": entropy,
                "advantage_std_pre_norm": advantage_std,
            })

        row = _checkpoint_row(agent, method, seed)
        _append_csv(checkpoint_log_path, row)
        payload = _checkpoint_payload(
            method, seed, agent, env, stream, train_seeds, row
        )
        _save_checkpoint(checkpoint_path, payload)
        print(
            f"[checkpoint {method} seed={seed}] step={agent.total_steps} "
            f"train100={row['final_100_train_success']:.3f} "
            f"validation={row['validation_success']:.3f}",
            flush=True,
        )
    return _trim_csv(checkpoint_log_path, "steps", EXTENDED_BUDGET)


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize_all_ten(out_dir, prior_checkpoints):
    old_rows = [
        row for row in _read_csv(prior_checkpoints)
        if row["method"] in ("ppo", "recurrent_ppo")
        and int(row["steps"]) == EXTENDED_BUDGET
        and int(row["seed"]) in (0, 1, 2)
    ]
    new_rows = []
    for method in ("ppo", "recurrent_ppo"):
        for seed in NEW_SEEDS:
            path = Path(out_dir) / f"{method}_seed{seed:02d}" / "checkpoints.csv"
            rows = [
                row for row in _read_csv(path)
                if int(row["steps"]) == EXTENDED_BUDGET
            ]
            if len(rows) != 1:
                raise RuntimeError(
                    f"Expected one completed final checkpoint in {path}, "
                    f"found {len(rows)}"
                )
            new_rows.extend(rows)

    all_rows = old_rows + new_rows
    if len(all_rows) != 20:
        raise RuntimeError(f"Expected 20 final rows for 10 paired seeds, got {len(all_rows)}")
    by_seed = {}
    for row in all_rows:
        by_seed.setdefault(int(row["seed"]), {})[row["method"]] = float(
            row["validation_success"]
        )
    if set(by_seed) != set(range(10)) or any(
        set(pair) != {"ppo", "recurrent_ppo"} for pair in by_seed.values()
    ):
        raise RuntimeError("The final data do not contain all 10 paired seeds")

    per_seed = []
    for seed in range(10):
        pair = by_seed[seed]
        per_seed.append({
            "seed": seed,
            "ppo_validation_success": pair["ppo"],
            "recurrent_ppo_validation_success": pair["recurrent_ppo"],
            "paired_difference_recurrent_minus_ppo": (
                pair["recurrent_ppo"] - pair["ppo"]
            ),
        })
    per_seed_path = Path(out_dir) / "all10_per_seed_validation.csv"
    _write_csv(per_seed_path, per_seed)

    summary = []
    for method, field in (
        ("ppo", "ppo_validation_success"),
        ("recurrent_ppo", "recurrent_ppo_validation_success"),
    ):
        values = [row[field] for row in per_seed]
        summary.append({
            "method": method,
            "n": len(values),
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "sample_sd": statistics.stdev(values),
        })
    differences = [
        row["paired_difference_recurrent_minus_ppo"] for row in per_seed
    ]
    difference_mean = statistics.mean(differences)
    difference_sd = statistics.stdev(differences)
    critical = float(t.ppf(0.975, df=len(differences) - 1))
    margin = critical * difference_sd / np.sqrt(len(differences))
    difference_summary = {
        "contrast": "recurrent_ppo - ppo",
        "n_paired_seeds": len(differences),
        "mean_difference": difference_mean,
        "median_difference": statistics.median(differences),
        "sample_sd_difference": difference_sd,
        "confidence_level": 0.95,
        "ci_low": difference_mean - margin,
        "ci_high": difference_mean + margin,
        "interval_method": "paired Student t interval across seed-level differences",
    }
    _write_csv(Path(out_dir) / "all10_summary.csv", summary)
    _write_csv(Path(out_dir) / "paired_difference_95ci.csv", [difference_summary])
    return per_seed, summary, difference_summary


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out_dir, prior_checkpoints, seeds=NEW_SEEDS, resume=True):
    os.makedirs(out_dir, exist_ok=True)
    for method in ("ppo", "recurrent_ppo"):
        for seed in seeds:
            _train_one(method, seed, out_dir, resume=resume)
    return summarize_all_ten(out_dir, prior_checkpoints)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="diagnostics/benchmark_v2_replicates")
    parser.add_argument(
        "--prior-checkpoints",
        default="diagnostics/benchmark_v2_followup/extended_checkpoints.csv",
    )
    parser.add_argument("--seed-start", type=int, default=3)
    parser.add_argument("--seed-count", type=int, default=7)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    seeds = tuple(range(args.seed_start, args.seed_start + args.seed_count))
    unexpected = set(seeds) - set(NEW_SEEDS)
    if unexpected:
        raise ValueError(f"Only requested new seeds 3–9 are allowed: {unexpected}")
    per_seed, summaries, difference = run(
        args.out, args.prior_checkpoints, seeds, resume=not args.no_resume
    )
    print("All 10 final 1M-step validation results:")
    for row in per_seed:
        print(
            f"seed={row['seed']} ppo={row['ppo_validation_success']:.3f} "
            f"recurrent={row['recurrent_ppo_validation_success']:.3f} "
            f"diff={row['paired_difference_recurrent_minus_ppo']:.3f}"
        )
    for row in summaries:
        print(
            f"{row['method']}: mean={row['mean']:.4f} "
            f"median={row['median']:.4f} sample_sd={row['sample_sd']:.4f}"
        )
    print(
        f"paired recurrent-minus-ppo difference={difference['mean_difference']:.4f} "
        f"95% CI [{difference['ci_low']:.4f}, {difference['ci_high']:.4f}] "
        f"({difference['interval_method']})"
    )


if __name__ == "__main__":
    main()
