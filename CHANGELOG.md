# Changelog

## 2026-12-28 — Stage 1: recovered base verification

- **What:** Restored the supplied `acsd_backup_dec17.zip` project, added unit tests for evaluation RNG isolation, EWC coverage, high-level rollout snapshots, and hierarchical reward composition. Removed the ineffective evaluation seed assignment and normalized count novelty by its own running standard deviation before adding it to the beta-scaled intrinsic reward.
- **Why:** Preserve the recovered implementation while verifying the known correctness fixes and making the count-novelty term comparable in scale to ICM.
- **Validation:** `python -m unittest discover -s tests -v` — 5 tests passed. No training sweep was run.

## 2026-12-28 — Stage 2: procedural held-out benchmark

- **What:** Replaced fixed layouts with reproducible random obstacle/goal layouts, removed the layout-context observation bit (52 dimensions), enforced disjoint TRAIN/VALIDATION/TEST seed pools, updated training and evaluation call sites, and added `calibrate_benchmark.py`. Non-adaptive PPO no longer trains the auxiliary scenario classifier, keeping the calibration baseline plain PPO.
- **Why:** Establish a procedurally generated, held-out benchmark and calibrate it against the specified random-policy and PPO difficulty targets without using TEST layouts.
- **Calibration:** Frozen at 12x12, 15 obstacles, minimum path 14, and 70 steps. The selected candidate met the target (random 0.80%; PPO mean 46.00% across 3 seeds), with high between-seed variance (38.10 percentage points). Rejected candidates and their results are preserved in `BENCHMARK.md`.
- **Validation:** `python -m unittest discover -s tests -v` — 10 tests passed; Python compilation and a one-rollout `train.py` smoke test succeeded. Calibration used 50 TRAIN layouts, 3 PPO seeds × 200,000 steps, and 5 episodes × 50 VALIDATION layouts. No TEST layouts or full variant sweep were used.
