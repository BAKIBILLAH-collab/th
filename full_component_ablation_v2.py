"""Resumable V2 ablations for EWC and hierarchical skill components."""
import argparse
import statistics
from pathlib import Path

from full_context_ablation_v2 import (
    CHECKPOINT_EVERY,
    METHODS as CONTEXT_METHODS,
    SEEDS,
    _read_csv,
    _train_one,
    _write_csv,
)


METHODS = ("full_no_ewc", "full_no_hierarchy_skills")
BUDGET = 500_000
REFERENCE_METHODS = CONTEXT_METHODS
REFERENCE_MAX_STEP_DRIFT = 10_000


def _closest_checkpoint(path, target_step):
    rows = _read_csv(path)
    if not rows:
        raise FileNotFoundError(f"No checkpoint rows found in {path}")
    row = min(rows, key=lambda item: abs(int(item["steps"]) - target_step))
    drift = abs(int(row["steps"]) - target_step)
    if drift > REFERENCE_MAX_STEP_DRIFT:
        raise RuntimeError(
            f"Closest checkpoint in {path} is {drift} steps from "
            f"requested step {target_step}"
        )
    return row


def _summary_row(method, values, source):
    return {
        "method": method,
        "source": source,
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "sample_sd": statistics.stdev(values),
    }


def _summarize(out_dir, reference_dir):
    out_dir = Path(out_dir)
    reference_dir = Path(reference_dir)
    per_seed = []
    for method in METHODS:
        for seed in SEEDS:
            path = out_dir / f"{method}_seed{seed:02d}" / "checkpoints.csv"
            row = _closest_checkpoint(path, BUDGET)
            per_seed.append({
                "method": method,
                "seed": seed,
                "steps": int(row["steps"]),
                "validation_success": float(row["validation_success"]),
                "validation_episodes": int(row["validation_episodes"]),
            })
    _write_csv(out_dir / "per_seed_validation.csv", per_seed)

    references = {}
    for method in REFERENCE_METHODS:
        for seed in SEEDS:
            path = reference_dir / f"{method}_seed{seed:02d}" / "checkpoints.csv"
            references[(method, seed)] = _closest_checkpoint(path, BUDGET)

    summaries = []
    for method in METHODS:
        values = [
            row["validation_success"]
            for row in per_seed
            if row["method"] == method
        ]
        summaries.append(_summary_row(method, values, "new_ablation"))
    for method in REFERENCE_METHODS:
        values = [
            float(references[(method, seed)]["validation_success"])
            for seed in SEEDS
        ]
        summaries.append(_summary_row(method, values, "existing_context_ablation"))
    _write_csv(out_dir / "summary_500k.csv", summaries)

    comparisons = []
    comparison_summaries = []
    for method in METHODS:
        method_rows = {
            row["seed"]: row for row in per_seed if row["method"] == method
        }
        for reference_method in REFERENCE_METHODS:
            paired_differences = []
            for seed in SEEDS:
                result = method_rows[seed]
                reference = references[(reference_method, seed)]
                difference = (
                    result["validation_success"]
                    - float(reference["validation_success"])
                )
                paired_differences.append(difference)
                comparisons.append({
                    "method": method,
                    "reference_method": reference_method,
                    "seed": seed,
                    "steps": result["steps"],
                    "reference_steps": int(reference["steps"]),
                    "validation_success": result["validation_success"],
                    "reference_validation_success": float(
                        reference["validation_success"]
                    ),
                    "difference_new_minus_reference": difference,
                })
            comparison_summaries.append({
                "method": method,
                "reference_method": reference_method,
                "n_paired_seeds": len(paired_differences),
                "mean_difference": statistics.mean(paired_differences),
                "median_difference": statistics.median(paired_differences),
                "sample_sd_difference": statistics.stdev(paired_differences),
            })
    _write_csv(out_dir / "comparisons_500k.csv", comparisons)
    _write_csv(out_dir / "comparison_summary_500k.csv", comparison_summaries)
    return per_seed, summaries, comparisons, comparison_summaries


def run(out_dir, reference_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        for seed in SEEDS:
            _train_one(
                method,
                seed,
                out_dir,
                budget=BUDGET,
                checkpoint_every=CHECKPOINT_EVERY,
            )
    return _summarize(out_dir, reference_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default="diagnostics/full_component_ablation_v2_500k"
    )
    parser.add_argument(
        "--reference-dir", default="diagnostics/full_context_ablation_v2"
    )
    args = parser.parse_args()
    per_seed, summaries, _, comparison_summaries = run(
        args.out, args.reference_dir
    )
    for row in per_seed:
        print(
            f"{row['method']} seed={row['seed']} steps={row['steps']} "
            f"validation={row['validation_success']:.3f} "
            f"episodes={row['validation_episodes']}"
        )
    for row in summaries:
        print(
            f"{row['source']} {row['method']}: "
            f"mean={row['mean']:.4f} median={row['median']:.4f} "
            f"sample_sd={row['sample_sd']:.4f}"
        )
    for row in comparison_summaries:
        print(
            f"{row['method']} minus {row['reference_method']}: "
            f"mean={row['mean_difference']:.4f} "
            f"median={row['median_difference']:.4f} "
            f"sample_sd={row['sample_sd_difference']:.4f}"
        )


if __name__ == "__main__":
    main()
