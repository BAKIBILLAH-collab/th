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
