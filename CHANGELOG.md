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

## 2026-12-28 — Stage 3: latent context and unannounced change detection

- **What:** Added a 32-dimensional GRU context encoder over the previous 16 observation/action pairs, trained only by next-observation prediction. All presets, including PPO controls, receive detached context snapshots. Added prediction-error/return-based change detection with persistence and cooldown, internal EWC/replay triggers, capped EWC history, detector metrics, and an evaluation-only, sample-balanced layout-identity probe. Removed scenario-label training from RL; the optional SHAP classifier is fitted separately for analysis.
- **Why:** Allow the agent to infer environmental context and respond to changes without observing layout IDs or being told when a layout switch occurs, while keeping the context-learning objective self-supervised and comparisons fair.
- **Validation:** `python -m unittest discover -s tests -v` — 19 tests passed. `py_compile` succeeded for changed Python modules and tests. An adaptive hierarchical two-step smoke test completed an update, formed an EWC snapshot, and loaded the checkpoint. No benchmark calibration or training sweep was run.
