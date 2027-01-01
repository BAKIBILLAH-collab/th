# Benchmark status

## Frozen procedural benchmark

| Parameter | Frozen value |
|---|---:|
| Grid size | 12 × 12 |
| Obstacles per layout | 15 |
| Minimum shortest path | 14 moves |
| Episode limit | 70 steps |

Layout generation is deterministic by seed. It samples exactly the configured
number of obstacles and a hidden goal, then accepts only layouts where BFS
finds the goal reachable at least the minimum shortest-path distance away.
The agent observation is 52-dimensional: normalized position, local 5×5
obstacle patch, and local 5×5 episode-visit patch. It contains no goal,
layout ID, or layout-context bit.

The disjoint seed pools are TRAIN 0–199, VALIDATION 1000–1049, and TEST
5000–5099. Training and calibration use only TRAIN seeds; calibration
evaluates only VALIDATION seeds. TEST seeds are reserved for the final run.

### Calibration

Calibration used 50 TRAIN layouts to measure shortest-path distances and
random-policy success (5 episodes per layout), then trained plain PPO for
200,000 steps with each of 3 seeds. Each training rollout used a sampled
TRAIN layout. The non-adaptive PPO baseline does not train the scenario
classifier auxiliary head. Each PPO policy was evaluated for 5 episodes on
each of 50 VALIDATION layouts.

| Measure | Result |
|---|---:|
| TRAIN shortest path, n=50 | mean 14.66, std 0.72, min 14, median 15, max 17 moves |
| TRAIN random-policy success | 0.80% |
| VALIDATION PPO success, mean ± std across 3 seeds | 46.00% ± 38.10% |
| PPO per-seed VALIDATION success | seed 0: 17.20%; seed 1: 89.20%; seed 2: 31.60% |
| Calibration target | Met: random <1%; PPO mean between 30% and 60% |

The seed variance is large and must not be hidden: the target was defined on
the 3-seed PPO mean, and this calibration alone does not establish reliable
performance.

## Benchmark v2 diagnostic

V1 goal locations are concentrated toward the right/bottom edges. The 200
TRAIN layouts contain 26 distinct goal cells, and the 50 VALIDATION layouts
contain 12. The eight most common TRAIN cells account for 157/200 layouts
(78.5%): `(11,0)` 32, `(9,11)` 23, `(11,1)` 19, `(11,10)` 18, `(10,11)` 18,
`(11,9)` 17, `(10,0)` 16, and `(10,10)` 14. A scripted reference that
obstacle-aware navigates through these cells in frequency order, without
reading the goal, succeeds on 47/50 VALIDATION layouts (94%). It has access
to the full obstacle map, so this is not a policy-fair baseline. Per-cell and
per-layout raw results are in `diagnostics/benchmark_v2/`.

V2 is a separate benchmark: it keeps the 12x12 grid, 15 obstacles, 70-step
limit, and 52-dimensional observation, but randomizes feasible start cells
and samples goals in eight compass-direction sectors. The minimum path
constraint is 6. Direction assignment is balanced by a seeded permutation in
each block of eight layout seeds. Training selects a new TRAIN layout at each
episode reset; the policy-facing environment exposes only `reset` and `step`.
The v1 `GridWorld` generator and frozen v1 parameters are unchanged.

V2's 200 TRAIN layouts use 103 distinct starts and 101 distinct goals; its 50
VALIDATION layouts use 39 distinct starts and 41 distinct goals. TRAIN has
exactly 25 layouts in each goal-direction sector. VALIDATION has six or seven
per sector. Start quadrant counts (NW, NE, SW, SE) are 48, 51, 46, 55 for
TRAIN and 14, 12, 17, 7 for VALIDATION; goal quadrant counts are 56, 42, 43,
59 and 15, 11, 11, 13, respectively. The validation start counts show
sampling variation, so V2 randomizes spatial position rather than enforcing
equal per-quadrant quotas. Full distributions are saved as CSVs alongside the
results.

Plain PPO and recurrent PPO were trained for 200,000 environment steps on
each of the same three seeds (0–2), drawing new TRAIN layouts each episode.
Each validation score averages 100 sampled-action episodes, two on each of
the 50 VALIDATION layouts. Results are descriptive only (n=3); no TEST seeds
were generated or inspected.

| Method | Seed 0 | Seed 1 | Seed 2 | Validation mean | Median | Sample SD |
|---|---:|---:|---:|---:|---:|---:|
| Plain PPO | 17% | 5% | 33% | 18.33% | 17% | 14.05 pp |
| Recurrent PPO (GRU) | 16% | 23% | 22% | 20.33% | 22% | 3.79 pp |

Across only three seeds, recurrent PPO's validation mean is 2 percentage
points higher, with substantial uncertainty; these results do not establish
an advantage. Aggregate training success was 17.61% for PPO and 20.22% for
recurrent PPO. Per-seed metrics, rollout-level successes, pre-normalization
advantage standard deviations, entropy, layout usage, and complete split
distributions are in `diagnostics/benchmark_v2/`.

#### V2 ten-seed 1M-step replication

Seven additional seeds (3–9) extended both methods to 1,000,000 environment
steps, using the same per-seed TRAIN layout order across methods and a new
layout every training episode. Seeds 0–2 are the previously reported 1M-step
runs. Each final score is the mean over 100 sampled-action episodes on
VALIDATION layouts. No TEST layouts were generated, inspected, or used.

| Seed | Plain PPO | Recurrent PPO (GRU) | Paired difference |
|---:|---:|---:|---:|
| 0 | 22% | 53% | +31 pp |
| 1 | 26% | 41% | +15 pp |
| 2 | 18% | 30% | +12 pp |
| 3 | 12% | 39% | +27 pp |
| 4 | 14% | 18% | +4 pp |
| 5 | 11% | 24% | +13 pp |
| 6 | 18% | 42% | +24 pp |
| 7 | 7% | 27% | +20 pp |
| 8 | 21% | 23% | +2 pp |
| 9 | 20% | 28% | +8 pp |
| **Mean** | **16.9%** | **32.5%** | **+15.6 pp** |
| **Median** | **18.0%** | **29.0%** | **+14.0 pp** |
| **Sample SD** | **5.80 pp** | **10.82 pp** | **9.74 pp** |

The paired recurrent-minus-plain difference is +15.6 percentage points, with
a 95% paired Student-t confidence interval of **[+8.63, +22.57] pp** across
the ten seed-level differences. This supports a recurrent-PPO advantage on
this V2 protocol, but does not establish that the full adaptive hierarchical
model is better or identify memory as the cause. The full model also contains
a bounded GRU context encoder over the most recent 16 observation/action
pairs, producing a 32-dimensional representation trained by next-observation
prediction and provided to its policy/controller modules. A fair memory
comparison should hold layouts, seeds, training budget, optimization, and
other model components fixed, comparing memory-on/off controls (including
the full model) rather than attributing a difference between the overall
systems to recurrence alone.

Per-seed scores, summaries, and the paired interval are saved in
`diagnostics/benchmark_v2_replicates/all10_per_seed_validation.csv`,
`all10_summary.csv`, and `paired_difference_95ci.csv`. Per-checkpoint
validation and rollout logs for seeds 3–9 are in their method/seed folders.
Training checkpoints are retained locally to support resume.

#### PPO-trained observation memory ablation

The `use_ppo_memory` agent option replaces the feed-forward state encoder with
a GRU over a left-zero-padded window of the most recent 16 raw observations.
The PPO policy and value losses backpropagate through the GRU; the memory is
reset at each episode boundary. The memory-only comparison uses the recurrent
PPO baseline's 64-unit GRU, direct linear policy/value heads, PPO optimizer
settings, rollout length, TRAIN layout stream, and VALIDATION protocol. Its
initial GRU and output-head parameters are seeded to match the recurrent PPO
implementation. Unlike the full model's separate context encoder, this memory
is trained end-to-end by PPO and receives no observation/action-pair
prediction objective.

The 500,000-step baseline VALIDATION scores to compare against are 28%, 44%,
and 32% for seeds 0, 1, and 2 respectively (100 episodes per seed), from
`diagnostics/benchmark_v2_followup/extended_checkpoints.csv`. The resumable
memory-only runner writes checkpoints every 100,000 steps and reports paired
per-seed differences. The new memory-arm run is not included in these
historical scores; no TEST layouts or v2 parameter changes are involved.

#### RL2-style recurrent memory arm

The hybrid branch adds a separate `rl2_memory_ppo` arm. Its PPO-trained GRU
input contains the current observation, previous action encoded as a
one-hot vector, previous reward, and previous termination/truncation status.
The GRU window is 16 timesteps and starts with left padding. Memory is reset
at independent episode/layout boundaries. PPO policy and value gradients
reach the GRU, and recurrent memory is not trained by a separate
next-observation objective.

This arm is an alternative to the earlier observation-only PPO memory control,
not a replacement for recurrent PPO or the self-supervised context encoder.
It should be evaluated separately for procedural generalization and online
layout adaptation. Independent procedural episodes reset memory; online
adaptation may preserve memory within a task and switch it only at a task
boundary. The arm remains configurable alongside ICM/annealing, DIAYN/options,
competence-based skill selection, and change-triggered EWC/replay.

#### Calibration attempts

These candidate runs are retained to make the one-time tuning history
visible. The selected row is now frozen; do not retune against later
VALIDATION or TEST outcomes.

| Size | Obstacles | Min path | Max steps | TRAIN random success | VALIDATION PPO mean ± std | Result |
|---:|---:|---:|---:|---:|---:|---|
| 12 | 22 | 14 | 100 | 4.40% | 41.73% ± 7.00% | Random target missed |
| 12 | 22 | 18 | 100 | 0.80% | 2.13% ± 3.70% | PPO target missed |
| **12** | **15** | **14** | **70** | **0.80%** | **46.00% ± 38.10%** | **Targets met; frozen** |

## Recovered base snapshot

The recovered base project uses two fixed 12x12 layouts, a 100-step episode
limit, and an observable layout-context bit. It is not the unknown,
procedural, held-out benchmark. Stage 2 replaced this protocol; no benchmark
parameters were calibrated or frozen in the recovered baseline.

The Stage 1 correction normalizes count novelty by its own running
standard deviation, matching the ICM term's scale normalization, before
combining both under the same curiosity coefficient `beta`.

## Historical pilot results

The following values are transcribed from the recovered README. They are
historical, single-seed (seed 0) results and are not evidence for the new
benchmark or thesis-wide conclusions.

| Variant | Layout A final | Layout B final | Retention | Adaptation |
|---|---:|---:|---:|---|
| `ppo` control | 100% | 100% | 100% | reached B threshold 19,968 steps after shift |
| `hier` | 5% | 0% | 14.3% | threshold not reached |
| `full_nocount` | 0% | 0% | 0% | threshold not reached |
| `full` task-aware | 5% | 50% | 16.7% | threshold reached 20,153 steps after shift |
| `full` context-aware | 0% | 20% | 0% | threshold not reached |
| `full_replay` | 0% | 30% | 0% | threshold reached by evaluation immediately after discovery |

Stage 2 will replace this baseline protocol and define the benchmark
parameters; the historical results above do not apply to the frozen
procedural benchmark.
