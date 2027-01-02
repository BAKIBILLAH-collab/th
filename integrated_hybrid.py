"""Short smoke runner for H0-H4 integrated hybrid configurations."""
import argparse
import csv
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from benchmark_v2 import _set_seed
from env import GridWorldV2, TRAIN_SEEDS
from diagnostic_stage35 import RecurrentPPO
from full_context_ablation_v2 import (
    _checkpoint_payload,
    _evaluate_layout,
    _load_checkpoint,
    _new_run,
    _save_checkpoint,
    _train_one,
)
from recurrent_memory_ablation_v2 import _train_r0


SEEDS = (0,)
BUDGET = 5_000
CHECKPOINT_EVERY = 5_000
OUT_DEFAULT = "results/integrated_hybrid"


def _finite(value):
    return bool(np.isfinite(float(value)))


def _append_result(path, row):
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def _smoke_h0(out_dir):
    run_dir = Path(out_dir) / "smoke" / "H0"
    run_dir.mkdir(parents=True, exist_ok=True)
    _train_r0(
        0, str(run_dir), budget=BUDGET,
        checkpoint_every=CHECKPOINT_EVERY,
    )
    checkpoint = run_dir / "R0_seed00" / "checkpoints.csv"
    with open(checkpoint, newline="", encoding="utf-8") as stream:
        row = list(csv.DictReader(stream))[-1]
    return {
        "arm": "H0",
        "status": "passed",
        "steps": int(row["steps"]),
        "validation_success": float(row["validation_success"]),
        "validation_episodes": int(row["validation_episodes"]),
    }


def _smoke_agent_arm(method, out_dir):
    run_dir = Path(out_dir) / "smoke" / method
    run_dir.mkdir(parents=True, exist_ok=True)
    _train_one(
        method, 0, str(run_dir),
        budget=BUDGET, checkpoint_every=CHECKPOINT_EVERY,
    )
    checkpoint = run_dir / f"{method}_seed00" / "checkpoints.csv"
    with open(checkpoint, newline="", encoding="utf-8") as stream:
        row = list(csv.DictReader(stream))[-1]
    for key in (
        "validation_success", "raw_icm_prediction_error",
        "normalized_intrinsic_reward", "beta",
        "beta_scaled_intrinsic_reward", "intrinsic_extrinsic_ratio",
        "diayn_reward", "total_training_reward",
        "low_ppo_approx_kl", "policy_entropy",
    ):
        if key in row and not _finite(row[key]):
            raise RuntimeError(f"{method} emitted non-finite {key}")
    return {
        "arm": method,
        "status": "passed",
        "steps": int(row["steps"]),
        "validation_success": float(row["validation_success"]),
        "validation_episodes": int(row["validation_episodes"]),
        "icm_representation": row.get("icm_representation", "off"),
    }


def run_h4_dynamic_protocol(out_dir, old_seed=85, new_seed=1,
                            episodes=10):
    """Run H4 adaptation when explicitly invoked; not part of static smoke."""
    agent, env, stream, train_seeds = _new_run("H4_both", 0)
    agent.cfg.n_steps = 64
    env.set_layout(old_seed)
    env.reset()
    agent.start_episode(env.reset())
    old_batch, old_high, old_stats = agent.collect(env)
    old_stats = agent.update(old_batch, old_high, old_stats)
    old_eval = _evaluate_layout(
        agent, old_seed, split="train", episodes=episodes
    )

    switch_step = agent.total_steps
    env.set_layout(new_seed)
    env.reset()
    agent.start_episode(env.reset())
    new_batch, new_high, new_stats = agent.collect(env)
    new_stats = agent.update(new_batch, new_high, new_stats)
    new_eval = _evaluate_layout(
        agent, new_seed, split="train", episodes=episodes
    )

    protocol_dir = Path(out_dir) / "H4_dynamic"
    protocol_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = protocol_dir / "checkpoint.pt"
    row = {
        "arm": "H4_dynamic",
        "switch_step": switch_step,
        "steps": agent.total_steps,
        "detector_fires": len(agent.detector.fire_steps),
        "ewc_terms": len(agent.ewc),
        "replay_active": agent.replay is not None,
        "old_layout_success": old_eval["success"],
        "new_layout_success": new_eval["success"],
    }
    payload = _checkpoint_payload(
        "H4_both", 0, 500_000, 100_000,
        agent, env, stream, train_seeds, row,
    )
    payload["old_layout_seed"] = old_seed
    payload["new_layout_seed"] = new_seed
    payload["old_layout_eval"] = old_eval
    payload["new_layout_eval"] = new_eval
    _save_checkpoint(checkpoint_path, payload)
    return row


def run(out_dir=OUT_DEFAULT):
    os.makedirs(out_dir, exist_ok=True)
    smoke_path = Path(out_dir) / "smoke_results.csv"
    if smoke_path.exists():
        smoke_path.unlink()
    reward_path = Path(out_dir) / "reward_diagnostics.csv"
    if reward_path.exists():
        reward_path.unlink()
    skill_path = Path(out_dir) / "skill_diagnostics.csv"
    if skill_path.exists():
        skill_path.unlink()

    rows = []
    rows.append(_smoke_h0(out_dir))
    for method in ("H1_fixed", "H1_annealed", "H2", "H3", "H4_none"):
        rows.append(_smoke_agent_arm(method, out_dir))

    for row in rows:
        if row["arm"].startswith("H") and row["arm"] not in ("H4_dynamic",):
            if row["arm"] == "H0":
                checkpoint = (
                    Path(out_dir) / "smoke" / "H0"
                    / "R0_seed00" / "checkpoints.csv"
                )
            else:
                checkpoint = (
                    Path(out_dir) / "smoke" / row["arm"]
                    / f"{row['arm']}_seed00" / "checkpoints.csv"
                )
            with open(checkpoint, newline="", encoding="utf-8") as stream:
                diagnostic = list(csv.DictReader(stream))[-1]
            _append_result(
                Path(out_dir) / "reward_diagnostics.csv",
                {
                    "arm": row["arm"],
                    "external_reward": diagnostic.get(
                        "external_reward", 0.0
                    ),
                    "raw_icm_prediction_error": diagnostic.get(
                        "raw_icm_prediction_error", 0.0
                    ),
                    "normalized_icm_reward": diagnostic.get(
                        "normalized_intrinsic_reward", 0.0
                    ),
                    "beta": diagnostic.get("beta", 0.0),
                    "beta_scaled_icm_reward": diagnostic.get(
                        "beta_scaled_intrinsic_reward", 0.0
                    ),
                    "diayn_reward": diagnostic.get("diayn_reward", 0.0),
                    "total_training_reward": diagnostic.get(
                        "total_training_reward", 0.0
                    ),
                    "intrinsic_extrinsic_ratio": diagnostic.get(
                        "intrinsic_extrinsic_ratio", 0.0
                    ),
                    "ppo_policy_loss": diagnostic.get(
                        "ppo_policy_loss", 0.0
                    ),
                    "ppo_value_loss": diagnostic.get(
                        "ppo_value_loss", 0.0
                    ),
                    "approx_kl": diagnostic.get(
                        "low_ppo_approx_kl", 0.0
                    ),
                    "policy_entropy": diagnostic.get(
                        "policy_entropy", 0.0
                    ),
                    "episode_length": diagnostic.get("episode_length", 0.0),
                },
            )
            _append_result(
                Path(out_dir) / "skill_diagnostics.csv",
                {
                    "arm": row["arm"],
                    "skill_counts": diagnostic.get("skill_counts", "{}"),
                    "skill_competence": diagnostic.get(
                        "skill_competence", "{}"
                    ),
                    "skill_progress": diagnostic.get(
                        "skill_progress", "{}"
                    ),
                    "discriminator_loss": diagnostic.get(
                        "discriminator_loss", 0.0
                    ),
                },
            )

    for row in rows:
        _append_result(smoke_path, row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=OUT_DEFAULT)
    args = parser.parse_args()
    for row in run(args.out):
        print(
            f"{row['arm']} {row['status']} "
            f"steps={row['steps']} "
            f"validation={row['validation_success']}"
        )


if __name__ == "__main__":
    main()
