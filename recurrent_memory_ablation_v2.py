"""Resumable PPO-trained memory comparison on benchmark v2 VALIDATION."""
import argparse
import os
import statistics
import tempfile
import time
from pathlib import Path

from full_context_ablation_v2 import (
    _read_csv,
    _train_one,
    _write_csv,
)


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


def run(out_dir, reference_csv=REFERENCE_CSV, method="rl2_memory_ppo"):
    os.makedirs(out_dir, exist_ok=True)
    for seed in SEEDS:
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
        choices=("memory_ppo", "rl2_memory_ppo"),
        default="rl2_memory_ppo",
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
