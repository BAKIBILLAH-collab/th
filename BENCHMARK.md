# Benchmark status

## Stage 1 baseline

The recovered base project uses two fixed 12x12 layouts, a 100-step episode
limit, and an observable layout-context bit. It is not the unknown,
procedural, held-out benchmark required by Stage 2. No benchmark parameters
have been calibrated or frozen for the thesis protocol.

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
parameters. Its calibration must be run once before those parameters are
frozen.
