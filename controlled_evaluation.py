"""Controlled 500k static H0-H3 evaluation on benchmark V2."""
import argparse
import csv
import json
import os
import statistics
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from benchmark_v2 import _set_seed
from diagnostic_stage35 import RecurrentPPO
from env import GridWorldV2
from full_context_ablation_v2 import _new_run, _train_one
from recurrent_memory_ablation_v2 import _train_r0


SEEDS = (0, 1, 2)
BUDGET = 500_000
CHECKPOINT_EVERY = 100_000
ARMS = ("H0", "H1_annealed", "H2", "H3")


def audit_h0_parity(seed=0):
    _set_seed(seed)
    standalone = RecurrentPPO(52, 4, seed)
    h0, env, _, _ = _new_run("H0", seed)
    for name in (
        "weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0",
        "weight_ih_l0_reverse", "weight_hh_l0_reverse",
    ):
        if name not in standalone.model.gru.state_dict():
            continue
        torch.testing.assert_close(
            h0.enc.gru.state_dict()[name],
            standalone.model.gru.state_dict()[name],
            rtol=0,
            atol=0,
        )
    torch.testing.assert_close(
        h0.ac.pi.weight, standalone.model.pi.weight, rtol=0, atol=0
    )
    torch.testing.assert_close(
        h0.ac.v.weight, standalone.model.v.weight, rtol=0, atol=0
    )
    sequence = np.zeros((16, env.obs_dim), dtype=np.float32)
    h0_memory = h0._r0_window(h0.r0_history, sequence[-1])
    h0_state = h0._encode_observations(
        h0.T(sequence[-1]), h0_memory
    )
    with torch.no_grad():
        standalone_logits, standalone_value = standalone.model(
            torch.as_tensor(sequence).unsqueeze(0)
        )
        h0_logits, h0_value = h0.ac(h0_state, h0.zoh(0))
    torch.testing.assert_close(
        h0_logits, standalone_logits[0], rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(
        h0_value, standalone_value[0], rtol=1e-6, atol=1e-6
    )
    settings = {
        "lr": h0.cfg.lr,
        "epochs": h0.cfg.epochs,
        "minibatch": h0.cfg.minibatch,
        "gamma": h0.cfg.gamma,
        "lam": h0.cfg.lam,
        "clip": h0.cfg.clip,
        "ent_coef": h0.cfg.ent_coef,
    }
    expected = {
        "lr": standalone.optimizer.defaults["lr"],
        "epochs": standalone.epochs,
        "minibatch": standalone.minibatch,
        "gamma": standalone.gamma,
        "lam": standalone.lam,
        "clip": standalone.clip,
        "ent_coef": standalone.ent_coef,
    }
    if settings != expected:
        raise RuntimeError(
            f"H0 PPO parity mismatch: {settings!r} != {expected!r}"
        )
    return {
        "seed": seed,
        "forward_logits_match": True,
        "forward_value_match": True,
        "initialization_match": True,
        "settings_match": True,
    }


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out_dir):
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(
            f"Refusing to overwrite existing controlled output: {out}"
        )
    out.mkdir(parents=True, exist_ok=True)
    parity = audit_h0_parity()
    (out / "h0_parity.json").write_text(
        json.dumps(parity, indent=2) + "\n", encoding="utf-8"
    )
    (out / "experiment_config.json").write_text(json.dumps({
        "commit": "41f168620a77430c9c1335294e38bc7eee6b678d",
        "budget": BUDGET,
        "seeds": list(SEEDS),
        "checkpoint_every": CHECKPOINT_EVERY,
        "validation_layout_count": 50,
        "validation_episodes": 100,
        "test_layouts_used": False,
        "arms": {
            "H0": "standalone RecurrentPPO",
            "H1_annealed": "R0 backbone + isolated annealed ICM",
            "H2": "R0 + annealed ICM + DIAYN + hierarchy",
            "H3": "H2 + competence-progress curriculum",
        },
    }, indent=2) + "\n", encoding="utf-8")

    for seed in SEEDS:
        for arm in ARMS:
            run_dir = out / arm
            if arm == "H0":
                _train_r0(
                    seed, str(run_dir),
                    budget=BUDGET, checkpoint_every=CHECKPOINT_EVERY,
                )
            else:
                _train_one(
                    arm, seed, str(run_dir),
                    budget=BUDGET, checkpoint_every=CHECKPOINT_EVERY,
                )

    per_seed = []
    curves = []
    for arm in ARMS:
        for seed in SEEDS:
            method_dir = (
                out / arm
                / ("R0_seed" if arm == "H0" else f"{arm}_seed")
            )
            seed_dir = (
                out / arm / f"R0_seed{seed:02d}"
                if arm == "H0"
                else out / arm / f"{arm}_seed{seed:02d}"
            )
            path = seed_dir / "checkpoints.csv"
            rows = _read_csv(path)
            if not rows:
                raise RuntimeError(f"No checkpoint rows in {path}")
            final = rows[-1]
            per_seed.append({
                "arm": arm,
                "seed": seed,
                "final_validation_success": float(
                    final["validation_success"]
                ),
                "final_training_success": float(
                    final.get(
                        "final_100_train_success",
                        final.get("training_success", 0.0),
                    )
                ),
                "final_steps": int(final["steps"]),
                "validation_episodes": int(
                    final["validation_episodes"]
                ),
                "training_seconds": float(
                    final["train_seconds_since_start"]
                ),
                "validation_seconds": float(
                    final["validation_seconds_since_start"]
                ),
            })
            for row in rows:
                curves.append({
                    "arm": arm,
                    "seed": seed,
                    "steps": int(row["steps"]),
                    "training_success": float(
                        row.get(
                            "final_100_train_success",
                            row.get("training_success", 0.0),
                        )
                    ),
                    "validation_success": float(
                        row["validation_success"]
                    ),
                    "policy_entropy": float(
                        row.get("policy_entropy", 0.0)
                    ),
                    "ppo_policy_loss": float(
                        row.get("ppo_policy_loss", 0.0)
                    ),
                    "ppo_value_loss": float(
                        row.get("ppo_value_loss", 0.0)
                    ),
                    "approx_kl": float(
                        row.get(
                            "low_ppo_approx_kl",
                            row.get("approx_kl", 0.0),
                        )
                    ),
                    "clip_fraction": float(
                        row.get("clip_fraction", 0.0)
                    ),
                    "explained_variance": float(
                        row.get("explained_variance", 0.0)
                    ),
                    "episode_length": float(
                        row.get("episode_length", 0.0)
                    ),
                })
    _write_csv(out / "per_seed_results.csv", per_seed)
    _write_csv(out / "training_validation_curves.csv", curves)

    h0 = np.array([
        row["final_validation_success"]
        for row in per_seed if row["arm"] == "H0"
    ])
    comparisons = []
    for arm in ARMS[1:]:
        values = np.array([
            row["final_validation_success"]
            for row in per_seed if row["arm"] == arm
        ])
        differences = values - h0
        mean = float(differences.mean())
        sd = float(differences.std(ddof=1))
        margin = (
            float(t.ppf(0.975, df=len(differences) - 1))
            * sd / np.sqrt(len(differences))
        )
        comparisons.append({
            "comparison": f"{arm}_minus_H0",
            "n": len(differences),
            "mean_difference": mean,
            "sample_sd_difference": sd,
            "ci95_low": mean - margin,
            "ci95_high": mean + margin,
            "paired_differences": json.dumps(
                [float(value) for value in differences]
            ),
        })
    _write_csv(out / "paired_comparisons.csv", comparisons)

    report = [
        "# Controlled H0-H3 Static Evaluation",
        "",
        "This report is generated from completed runs only.",
        "",
        "## H0 parity",
        json.dumps(parity),
        "",
        "## Per-seed results",
    ]
    for row in per_seed:
        report.append(
            f"- {row['arm']} seed {row['seed']}: "
            f"{row['final_validation_success']:.3f}"
        )
    report.extend(["", "## Paired differences"])
    for row in comparisons:
        report.append(
            f"- {row['comparison']}: mean={row['mean_difference']:.4f}, "
            f"95% CI=[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]"
        )
    (out / "controlled_evaluation_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    return per_seed, comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default="results/controlled_evaluation/static"
    )
    args = parser.parse_args()
    per_seed, comparisons = run(args.out)
    for row in per_seed:
        print(
            f"{row['arm']} seed={row['seed']} "
            f"validation={row['final_validation_success']:.3f}"
        )
    for row in comparisons:
        print(
            f"{row['comparison']} mean={row['mean_difference']:.4f} "
            f"CI=[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]"
        )


if __name__ == "__main__":
    main()
