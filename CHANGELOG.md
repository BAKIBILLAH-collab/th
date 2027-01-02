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

## 2026-12-29 — Stage 3.5 follow-up: training split, truncation bootstrap, and layout cadence

- **What:** Changed the `ppo` preset to a strict context-free 52-D baseline while retaining context-enabled PPO as an explicit control. Moved train retention/adaptation measurements to the two TRAIN layouts and added a separate aggregate score over all 50 VALIDATION layouts. Distinguished time-limit truncation from successful termination and bootstrapped the value targets at time limits for both low- and high-level PPO. Added per-rollout success counts, entropy, and pre-normalization advantage standard deviations. Updated the diagnostic to compare one TRAIN layout per rollout against a fresh TRAIN layout each episode on seeds 0–2 at 200,000 steps per run.
- **Why:** Avoid using held-out validation layouts as retention/adaptation evidence, establish a genuinely plain PPO control, and avoid treating the environment time limit as an absorbing state in either hierarchical value target. The cadence experiment isolates how often training layouts change without altering frozen benchmark parameters.
- **Diagnostic:** Per-seed and per-rollout outputs are in `diagnostics/stage3_5/layout_cadence/`. One-layout-per-rollout validation success was 0.560, 0.530, 0.630; episode-switch validation success was 0.910, 0.910, 0.890. The respective means were 0.573 (sample SD 0.051) and 0.903 (sample SD 0.012). Training success means were 0.588 and 0.751. All six runs reached 200,000 steps; 2,258 rollouts were logged, with zero one-layout-per-rollout violations. The 12x12 / 15-obstacle / path-14 / 70-step benchmark remains unchanged; only TRAIN and VALIDATION seeds were used.
- **Validation:** `python -m unittest discover -s tests -v` — 28 tests passed. `py_compile`, `git diff --check`, both-schedule 1,000-step smoke tests, and a 1,000-step `train.py` smoke test passed. The completed prior Stage 3.5 run contains 19 runs and no reported failures; summed per-run wall time was 2.58 hours versus a 3.83-hour timing extrapolation. No Stage 4 work or TEST-layout evaluation was performed.

## 2026-12-29 — Benchmark v2: randomized starts and goal directions

- **What:** Added a separate deterministic v2 layout generator and `GridWorldV2` with randomized feasible start positions, balanced eight-sector goal directions, a minimum path length of 6, and a new TRAIN layout at every episode reset. Added `benchmark_v2.py` to report v1 goal-location bias, run an obstacle-aware scripted sweep of the eight most common TRAIN goal cells, export v2 TRAIN/VALIDATION distributions, and calibrate plain and recurrent PPO. Fixed recurrent PPO's time-limit bootstrap to retain value at truncation. Preserved v1 generation and its frozen parameters.
- **Why:** Diagnose the v1 goal-position concentration and provide a separate benchmark that varies start and goal direction without exposing goal/direction metadata to the policy.
- **Results:** V1's top eight TRAIN goal cells comprise 78.5% of its TRAIN layouts; the scripted reference succeeds on 47/50 VALIDATION layouts but sees the full obstacle map and is not policy-fair. On v2, plain PPO validation success for seeds 0–2 was 17%, 5%, 33% (mean 18.33%, median 17%, sample SD 14.05 pp); recurrent PPO was 16%, 23%, 22% (mean 20.33%, median 22%, sample SD 3.79 pp). Runs used 200,000 steps per seed and 100 sampled-action episodes on VALIDATION. Results and raw distributions are in `diagnostics/benchmark_v2/`; no TEST seeds were generated or inspected.
- **Validation:** `python -m unittest discover -s tests -v` — 32 tests passed; `py_compile` and `git diff --check` passed. A 1,000-step end-to-end smoke test completed both methods and the scripted baseline. The full calibration completed six runs (1.2M training steps total) and logged 2,400 rollouts. No Stage 4 work was started.

## 2026-12-29 — V2 blind baselines and extended learning diagnostic

- **What:** Added an observation-only random baseline and partial-map frontier explorer on v2 VALIDATION, generated 10k-bin PPO/recurrent-PPO learning curves with final-100 success markers, and trained both methods to 1M steps on three seeds with 100k-step validation checkpoints. Saved raw per-seed, rollout, and checkpoint data plus plots in `diagnostics/benchmark_v2_followup/`.
- **Why:** Establish goal-blind reference performance and determine whether the 200k PPO baselines had exhausted their learning progress before considering a larger budget.
- **Results:** Random policy scored 9%, 12%, and 11%; the deterministic observation-only explorer scored 36% on each seed. Both algorithms improved across the last 50k at 200k, so both were extended. At 1M, PPO validation was 22%, 26%, 18% (mean 22.0%); recurrent PPO was 53%, 41%, 30% (mean 41.3%). Results are descriptive with only three seeds and are not monotonic across checkpoints.
- **Validation:** `python -m unittest discover -s tests -v` — 33 tests passed; Python compilation and `git diff --check` passed. The full 1M-step runs completed for all six seed/method pairs, with 100 sampled-action validation episodes at each 100k checkpoint. V1/v2 benchmark settings and results were preserved; no TEST layouts were used.

## 2026-12-29 — V2 ten-seed PPO replication

- **What:** Added a resumable checkpointed runner for plain and recurrent PPO and its checkpoint round-trip test. Completed seven additional seeds (3–9) at 1M steps per method, preserving per-seed TRAIN layout order across methods and evaluating on VALIDATION only. Saved checkpoints, per-rollout logs, per-checkpoint results, ten-seed per-seed scores, summaries, and the paired confidence interval under `diagnostics/benchmark_v2_replicates/`. Reported the full ten-seed comparison and bounded context-memory description in `BENCHMARK.md`.
- **Why:** Expand the v2 PPO comparison from three to ten seeds while preserving resumability and measuring the recurrent-minus-plain difference on matched seed IDs.
- **Results:** Plain PPO VALIDATION success was 16.9% mean, 18.0% median, and 5.80 pp sample SD; recurrent PPO was 32.5%, 29.0%, and 10.82 pp. The paired mean difference was +15.6 pp (95% paired Student-t CI: +8.63 to +22.57 pp). These results do not isolate recurrence as the cause or establish full-model performance.
- **Validation:** `python -m unittest discover -s tests -v` — 34 tests passed. `py_compile` and `git diff --check` passed. All 14 new method/seed runs reached 1,000,000 steps and logged ten 100-episode VALIDATION checkpoints each. V1/v2 settings were unchanged; no Stage 4 work or TEST-layout use occurred.

## 2026-12-30 — V2 full-model context-input ablation runner

- **What:** Added a resumable v2 runner comparing the full model with its learned 32-D context supplied to policy/controller inputs versus zeroed context inputs. Both arms retain identical full-model modules, self-supervised context training, hyperparameters, initialization per seed, and TRAIN layout order. The runner checkpoints every 100,000 steps, evaluates sampled policies on VALIDATION only, and writes per-rollout/checkpoint logs plus paired summaries to a new output folder.
- **Why:** Isolate whether consuming the inferred context representation helps the full model, while controlling for architecture, auxiliary encoder training, and seed-specific layout stream.
- **Timing:** A 5,000-step-per-arm timing run with 100 VALIDATION episodes per arm took 35.0 seconds context-on (20.2 s training, 11.9 s validation) and 19.9 seconds context-off (14.6 s training, 5.2 s validation). Estimated total for six 1M-step runs and 60 checkpoint validations: 5.95 hours. The requested full comparison was not started.
- **Validation:** `python -m unittest discover -s tests -v` — 38 tests passed; Python compilation and `git diff --check` passed. The timing run completed both arms at exactly 5,000 steps. No benchmark parameters were changed and no TEST layouts were used.

## 2026-12-30 — V2 full-model component ablations

- **What:** Added a resumable 500,000-step comparison of context-off full-model runs with EWC disabled and with hierarchy/DIAYN skills disabled. The runner reuses the v2 TRAIN stream and VALIDATION-only evaluation, checkpoints every 100,000 steps, and compares per-seed scores against the saved context-on/off 500,000-step checkpoints. Made flat-policy validation and EWC consolidation safe when no high-level policy exists.
- **Why:** Isolate EWC and hierarchical skill contributions while keeping context input off in both new arms and preserving the frozen v2 benchmark.
- **Validation:** `python -m unittest discover -s tests -v` — 41 tests passed; Python compilation and `git diff --check` passed. The run command is provided separately; no new training was started and no TEST layouts were used.

## 2027-01-01 — V2 PPO-trained recurrent memory

- **What:** Added an optional PPO-trained 16-observation GRU memory, direct policy/value heads for the memory-only PPO control, episode-boundary history resets, and sequence-aware rollout, PPO, evaluation, EWC, and replay paths. Added a resumable seeds 0–2, 500,000-step runner with 100,000-step checkpoints and per-seed comparison against saved recurrent-PPO results at 500,000 steps. Documented the matching design and historical reference scores.
- **Why:** Compare a recurrent policy whose memory is trained by PPO against the recurrent PPO baseline while allowing the remaining full-model components to stay independently configurable.
- **Timing:** A 5,000-step smoke run plus one 100-episode VALIDATION pass took 75.2 seconds (42.3 seconds training, 27.8 seconds validation). Estimated runtime for three 500,000-step seeds and 15 checkpoint validations is 3.64 hours. The requested 500,000-step comparison was not started.
- **Validation:** `python -m unittest discover -s tests -v` — 46 tests passed. Focused coverage includes recurrent architecture/initialization parity, PPO gradients into the GRU, episode reset, reference values, and a combined full-model update with EWC consolidation. Python compilation and `git diff --check` passed. No TEST layouts were used and v2 settings/results were not changed.

## 2027-01-01 — Hybrid branch: RL2-style memory, curiosity controls, and curricula

- **What:** Added a separate `RL2Memory` GRU variant whose 16-step input contains observation, previous action, previous reward, and termination/truncation status. Added configurable fixed or linear-annealed ICM beta, per-update reward-component logging, competence-progress skill selection, and RL2-compatible rollout/PPO/EWC/replay paths. Added the `rl2_memory_ppo` arm to the resumable runner and focused tests for action/reward/status inputs, PPO gradient flow, episode reset, curiosity schedules, and curriculum selection.
- **Why:** Build the recurrent memory backbone incrementally while keeping observation-only memory, the self-supervised context encoder, recurrent PPO, feedforward PPO, ICM, DIAYN/options, and continual adaptation as independently testable controls.
- **Validation:** `python -m unittest discover -s tests -v` — 51 tests passed. The 5,000-step RL2 smoke run plus one 100-episode VALIDATION pass took 64.5 seconds (35.4 seconds training, 24.4 seconds validation); estimated runtime for three 500,000-step seeds and 15 checkpoint validations is 3.06 hours. Python compilation and `git diff --check` passed. No TEST layouts were used.
- **Scope:** E3B is not added as an interchangeable ICM bonus because it requires a validated controllability/state-covariance formulation. Automatic environment-generation and MCMC extensions are deferred until the core memory and curiosity ablations establish a tested benefit.

## 2027-01-01 — Pre-training audit blockers

- **What:** Fixed first-ever and episode-transition RL2 status semantics; integrated competence preferences into the high-level categorical distribution and stored the exact rollout bias for PPO ratios; added isolated/shared ICM representation control; added explicit R0-R4b runner configurations; exported reward, KL, entropy, skill, competence and progress statistics; and extended checkpoint payloads with runtime history, optimizer state, RNG state and CUDA RNG state.
- **Why:** The technical pre-training audit identified a curriculum likelihood mismatch, ambiguous first-step status, untested ICM gradient isolation, missing arm definitions and incomplete checkpoint/runtime logging.
- **Validation:** `python -m unittest discover -s tests -v` — 57 tests passed. Short 5,000-step smoke runs passed for R0, R1, R2, R3, R4a and R4b using VALIDATION-only evaluation. No 500k run or TEST-layout evaluation was performed.

## 2027-01-02 — Integrated H0-H4 hybrid prototype

- **What:** Added an R0-compatible recurrent backbone mode, explicit H0-H4 configuration switches, fixed/annealed ICM logging, DIAYN/hierarchy/curriculum integration, independent EWC/replay options and an H0-H4 short smoke runner.
- **Why:** Build a scientifically controlled integrated hybrid while preserving the existing R0 recurrent PPO implementation and excluding the underperforming R1 memory variant from the main architecture.
- **Validation:** `python -m unittest discover -s tests -v` — 60 tests passed. Short 5,000-step smokes completed for H0, H1 fixed/annealed, H2, H3 and H4; no 500k training or TEST-layout selection was performed.

## 2027-01-02 — Minimal H4 smoke diagnostic corrections

- **What:** Corrected intrinsic/extrinsic ratio reporting to use absolute reward aggregates and separate numerator/denominator fields. Added an explicitly callable H4 dynamic-layout protocol with old/new layout evaluation and adaptation checkpoint payload. Added R0 policy/value/episode diagnostics and deterministic EWC/replay activation tests.
- **Why:** Address the confirmed H4 diagnostic gaps without changing the R0 backbone, PPO hyperparameters or experimental outputs.
- **Validation:** `python -m unittest discover -s tests -v` — 64 tests passed. No training, smoke runs or 500k experiments were executed during this correction phase.
