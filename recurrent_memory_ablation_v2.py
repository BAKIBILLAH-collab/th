"""Resumable PPO-trained memory comparison on benchmark v2 VALIDATION."""
import argparse
import os
import statistics
import tempfile
import time
import csv
import random
import json
import numpy as np
import torch
from torch.distributions import Categorical
from pathlib import Path

from full_context_ablation_v2 import (
    _read_csv,
    _train_one,
    _write_csv,
)
from benchmark_v2 import _V2EpisodeStream, _set_seed, _append_csv
from diagnostic_stage35 import RecurrentPPO
from env import GridWorldV2, TRAIN_SEEDS, VALIDATION_SEEDS


SEEDS = (0, 1, 2)
BUDGET = 500_000
CHECKPOINT_EVERY = 100_000
TIMING_STEPS = 5_000
REFERENCE_CSV = (
    Path(__file__).parent
    / "diagnostics"
    / "benchmark_v2_followup"
    / "extended_checkpoints.csv"
)


def _reference_scores(reference_csv, seeds=SEEDS, step=BUDGET):
    rows = _read_csv(reference_csv)
    scores = {}
    for seed in seeds:
        matches = [
            row for row in rows
            if row["method"] == "recurrent_ppo"
            and int(row["seed"]) == seed
            and int(row["steps"]) == step
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one recurrent_ppo seed={seed} "
                f"checkpoint at {step} steps in {reference_csv}; "
                f"found {len(matches)}"
            )
        scores[seed] = {
            "validation_success": float(matches[0]["validation_success"]),
            "validation_episodes": int(matches[0]["validation_episodes"]),
        }
    return scores


def _summarize(out_dir, reference_csv=REFERENCE_CSV, method="rl2_memory_ppo"):
    reference = _reference_scores(reference_csv)
    comparisons = []
    for seed in SEEDS:
        path = Path(out_dir) / f"{method}_seed{seed:02d}" / "checkpoints.csv"
        matches = [
            row for row in _read_csv(path)
            if int(row["steps"]) == BUDGET
        ]
        if len(matches) != 1:
            raise RuntimeError(f"Expected final memory checkpoint in {path}")
        result = matches[0]
        comparisons.append({
            "seed": seed,
            "steps": BUDGET,
            f"{method}_validation_success": float(
                result["validation_success"]
            ),
            f"{method}_validation_episodes": int(
                result["validation_episodes"]
            ),
            "recurrent_ppo_validation_success": (
                reference[seed]["validation_success"]
            ),
            "recurrent_ppo_validation_episodes": (
                reference[seed]["validation_episodes"]
            ),
            f"paired_difference_{method}_minus_recurrent": (
                float(result["validation_success"])
                - reference[seed]["validation_success"]
            ),
        })
    _write_csv(Path(out_dir) / "comparison.csv", comparisons)
    differences = [
        row[f"paired_difference_{method}_minus_recurrent"]
        for row in comparisons
    ]
    summary = [{
        "n_paired_seeds": len(differences),
        "mean_difference": statistics.mean(differences),
        "median_difference": statistics.median(differences),
        "sample_sd_difference": statistics.stdev(differences),
    }]
    _write_csv(Path(out_dir) / "summary.csv", summary)
    return comparisons, summary[0]


def _episode_seeds(seed):
    return [
        int(value)
        for value in np.random.RandomState(seed + 9157).permutation(TRAIN_SEEDS)
    ]


@torch.no_grad()
def _evaluate_recurrent_ppo(agent, episodes_per_layout=2,
                            validation_seeds=VALIDATION_SEEDS):
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state().clone()
    agent_rng = agent.rng.get_state()
    history = list(agent.history)
    success, returns = [], []
    per_layout = {}
    try:
        for layout_seed in validation_seeds:
            env = GridWorldV2(seed=layout_seed, split="validation")
            layout_successes = []
            for _ in range(episodes_per_layout):
                obs = env.reset()
                agent.history.clear()
                episode_return = 0.0
                while True:
                    sequence = agent._window(agent.history, obs)
                    logits, _ = agent.model(
                        torch.as_tensor(sequence).unsqueeze(0)
                    )
                    action = int(Categorical(logits=logits).sample().item())
                    next_obs, reward, done, info = env.step(action)
                    episode_return += reward
                    agent.history.append(
                        np.asarray(obs, dtype=np.float32).copy()
                    )
                    obs = next_obs
                    if done:
                        success.append(float(info["success"]))
                        returns.append(float(episode_return))
                        layout_successes.append(float(info["success"]))
                        break
            per_layout[str(layout_seed)] = float(np.mean(layout_successes))
        return {
            "validation_success": float(np.mean(success)),
            "validation_return": float(np.mean(returns)),
            "validation_episodes": len(success),
            "validation_per_layout_success": json.dumps(per_layout),
        }
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
        agent.rng.set_state(agent_rng)
        agent.history = __import__("collections").deque(
            history, maxlen=16
        )


def _checkpoint_r0(path, seed, budget, checkpoint_every, agent, env,
                   stream, train_seeds, row):
    payload = {
        "schema": 1,
        "method": "R0",
        "seed": seed,
        "budget": budget,
        "checkpoint_every": checkpoint_every,
        "layout_signature": (
            env.size, env.n_obstacles, env.min_path_len, env.max_steps
        ),
        "steps": agent.total_steps,
        "agent": agent,
        "environment": env,
        "train_seeds": train_seeds,
        "stream_index": stream._index,
        "stream_has_reset": stream._has_reset,
        "checkpoint_row": row,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available() else None
        ),
        "history": list(agent.history),
        "episode_history": list(agent.episode_history),
        "optimizer_state": agent.optimizer.state_dict(),
    }
    temporary = str(path) + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _train_r0(seed, out_dir, budget=BUDGET,
              checkpoint_every=CHECKPOINT_EVERY):
    run_dir = Path(out_dir) / f"R0_seed{seed:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.pt"
    checkpoint_log = run_dir / "checkpoints.csv"
    if checkpoint_path.exists():
        payload = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        agent = payload["agent"]
        env = payload["environment"]
        train_seeds = payload["train_seeds"]
        stream = _V2EpisodeStream(env, train_seeds)
        stream._index = payload["stream_index"]
        stream._has_reset = payload["stream_has_reset"]
        random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        torch.set_rng_state(payload["torch_rng"])
        if payload.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
        agent.history = __import__("collections").deque(
            payload["history"], maxlen=16
        )
        agent.episode_history = __import__("collections").deque(
            payload["episode_history"], maxlen=100
        )
        agent.optimizer.load_state_dict(payload["optimizer_state"])
        train_seconds = float(
            payload["checkpoint_row"]["train_seconds_since_start"]
        )
        eval_seconds = float(
            payload["checkpoint_row"]["validation_seconds_since_start"]
        )
        print(
            f"[resume R0 seed={seed}] step={payload['steps']}",
            flush=True,
        )
    else:
        _set_seed(seed)
        train_seeds = _episode_seeds(seed)
        env = GridWorldV2(seed=train_seeds[0], split="train")
        stream = _V2EpisodeStream(env, train_seeds)
        agent = RecurrentPPO(env.obs_dim, env.N_ACTIONS, seed)
        train_seconds = 0.0
        eval_seconds = 0.0
    while agent.total_steps < budget:
        target = min(
            ((agent.total_steps // checkpoint_every) + 1) * checkpoint_every,
            budget,
        )
        while agent.total_steps < target:
            remaining = target - agent.total_steps
            started = time.perf_counter()
            batch = agent.collect(stream.policy_env, min(500, remaining))
            entropy = agent.update(batch)
            train_seconds += time.perf_counter() - started
        started = time.perf_counter()
        validation = _evaluate_recurrent_ppo(agent)
        eval_seconds += time.perf_counter() - started
        recent = list(agent.episode_history)[-100:]
        row = {
            "method": "R0",
            "seed": seed,
            "steps": agent.total_steps,
            "final_100_train_success": (
                float(np.mean([item[0] for item in recent]))
                if recent else 0.0
            ),
            "train_seconds_since_start": train_seconds,
            "validation_seconds_since_start": eval_seconds,
            "external_reward": (
                float(np.mean(batch["rewards"]))
                if "rewards" in batch else 0.0
            ),
            "policy_entropy": entropy,
            "ppo_policy_loss": agent.last_policy_loss,
            "ppo_value_loss": agent.last_value_loss,
            "approx_kl": agent.last_approx_kl,
            "clip_fraction": agent.last_clip_fraction,
            "explained_variance": agent.last_explained_variance,
            "episode_length": (
                float(batch["episode_length"])
                if "episode_length" in batch else 0.0
            ),
            **validation,
        }
        _append_csv(checkpoint_log, row)
        _checkpoint_r0(
            checkpoint_path, seed, budget, checkpoint_every,
            agent, env, stream, train_seeds, row,
        )
        print(
            f"[checkpoint R0 seed={seed}] step={agent.total_steps} "
            f"validation={row['validation_success']:.3f}",
            flush=True,
        )


def run(out_dir, reference_csv=REFERENCE_CSV, method="rl2_memory_ppo"):
    os.makedirs(out_dir, exist_ok=True)
    for seed in SEEDS:
        if method == "R0":
            _train_r0(seed, out_dir)
        else:
            _train_one(
                method, seed, out_dir,
                budget=BUDGET, checkpoint_every=CHECKPOINT_EVERY,
            )
    return _summarize(out_dir, reference_csv, method)


def timing_test(method="rl2_memory_ppo"):
    timings = {}
    with tempfile.TemporaryDirectory(
        prefix="recurrent-memory-v2-timing-"
    ) as out_dir:
        started = time.perf_counter()
        if method == "R0":
            _train_r0(
                0, out_dir,
                budget=TIMING_STEPS,
                checkpoint_every=TIMING_STEPS,
            )
        else:
            _train_one(
                method, 0, out_dir,
                budget=TIMING_STEPS, checkpoint_every=TIMING_STEPS,
            )
        wall_seconds = time.perf_counter() - started
        final_row = _read_csv(
            Path(out_dir) / f"{method}_seed00" / "checkpoints.csv"
        )[-1]
        timings = {
            "wall_seconds": wall_seconds,
            "training_seconds": float(final_row["train_seconds_since_start"]),
            "evaluation_seconds": float(
                final_row["validation_seconds_since_start"]
            ),
        }

    estimated_seconds = (
        3 * BUDGET * timings["training_seconds"] / TIMING_STEPS
        + len(SEEDS) * (BUDGET // CHECKPOINT_EVERY)
        * timings["evaluation_seconds"]
    )
    print(
        f"Timing test: {TIMING_STEPS:,} TRAIN steps plus one 100-episode "
        f"VALIDATION pass took {timings['wall_seconds']:.1f}s "
        f"(training {timings['training_seconds']:.1f}s, "
        f"validation {timings['evaluation_seconds']:.1f}s)."
    )
    print(
        "Estimated total for three 500k-step seeds and 15 "
        f"100-episode VALIDATION checkpoints: {estimated_seconds / 3600:.2f} "
        f"hours ({estimated_seconds / 60:.1f} minutes)."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default="diagnostics/recurrent_memory_ablation_v2"
    )
    parser.add_argument("--reference-csv", default=str(REFERENCE_CSV))
    parser.add_argument("--timing-test", action="store_true")
    parser.add_argument(
        "--method",
        choices=("R0", "R1", "R2", "R3", "R4a", "R4b",
                 "memory_ppo", "rl2_memory_ppo"),
        default="R1",
    )
    args = parser.parse_args()
    if args.timing_test:
        timing_test(args.method)
        return
    comparisons, summary = run(args.out, args.reference_csv, args.method)
    for row in comparisons:
        print(
            f"seed={row['seed']} {args.method}="
            f"{row[f'{args.method}_validation_success']:.3f} "
            f"recurrent_ppo="
            f"{row['recurrent_ppo_validation_success']:.3f} "
            f"diff={row[f'paired_difference_{args.method}_minus_recurrent']:.3f}"
        )
    print(
        f"Paired {args.method} minus recurrent PPO: "
        f"mean={summary['mean_difference']:.4f}, "
        f"median={summary['median_difference']:.4f}, "
        f"sample_sd={summary['sample_sd_difference']:.4f}"
    )


if __name__ == "__main__":
    main()
