# Changelog

## 2026-12-28 — Stage 1: recovered base verification

- **What:** Restored the supplied `acsd_backup_dec17.zip` project, added unit tests for evaluation RNG isolation, EWC coverage, high-level rollout snapshots, and hierarchical reward composition. Removed the ineffective evaluation seed assignment and normalized count novelty by its own running standard deviation before adding it to the beta-scaled intrinsic reward.
- **Why:** Preserve the recovered implementation while verifying the known correctness fixes and making the count-novelty term comparable in scale to ICM.
- **Validation:** `python -m unittest discover -s tests -v` — 5 tests passed. No training sweep was run.
