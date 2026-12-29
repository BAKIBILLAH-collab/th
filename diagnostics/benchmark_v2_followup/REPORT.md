# V2 validation baselines and learning-curve diagnostic

Uses only the existing v2 TRAIN and VALIDATION pools. The v1 and v2 benchmark
settings and previously saved results are unchanged. No TEST layouts were
generated, loaded, evaluated, or inspected.

## Blind v2 VALIDATION baselines

Each baseline ran 100 episodes per seed, two sampled episodes on each of the
50 VALIDATION layouts. Results are mean success across three policy seeds.

| Policy | Seed 0 | Seed 1 | Seed 2 | Mean | Median | Sample SD |
|---|---:|---:|---:|---:|---:|---:|
| Uniform random actions | 9% | 12% | 11% | 10.67% | 11% | 1.53 pp |
| Scripted frontier explorer | 36% | 36% | 36% | 36.00% | 36% | 0.00 pp |

The scripted explorer receives only each 52-D observation. It reconstructs a
partial map from the local obstacle patch, tracks locally observed visits, and
routes to reachable frontiers. It has no goal, direction, layout ID, global
map, or switch information. All three seeds match because the policy is
deterministic for these episodes; the sample SD is zero, not evidence of
seed-robust generalization. Per-seed counts are in
`blind_baselines_per_seed.csv`.

## Learning progress at 200k steps

Training success is aggregated from completed episodes in non-overlapping
50k-step windows. For both algorithms, all three seeds improved from
100–150k to 150–200k:

| Method | Seed 0 | Seed 1 | Seed 2 | Pooled 100–150k | Pooled 150–200k |
|---|---:|---:|---:|---:|---:|
| Plain PPO | 16.3% → 18.0% | 17.8% → 21.7% | 20.8% → 22.9% | 18.32% | 20.88% |
| Recurrent PPO (GRU) | 18.7% → 20.5% | 23.3% → 26.1% | 18.2% → 23.5% | 20.03% | 23.38% |

Final-100-episode training success at 200k was PPO: seed 0 23%, seed 1 19%,
seed 2 30%; recurrent PPO: seed 0 10%, seed 1 33%, seed 2 25%. The saved
learning curve, individual 10k-bin values, and final-100 values are
`learning_curves_200k.png`, `learning_curve_10k.csv`, and
`learning_curve_final100.csv`.

## Runtime estimate for 1M-step runs

The existing 200k run wall times were 214.35 seconds per PPO seed and 341.93
seconds per recurrent-PPO seed. A timed 100-episode validation evaluation took
4.75 and 7.51 seconds, respectively. Scaling training to 1M steps and adding
validation every 100k gives an estimated total of about 8,530 seconds (2 hours
22 minutes) for both methods and all three seeds. This is a hardware-dependent
estimate; it assumes the saved training throughput continues. The existing
200k run did not save model checkpoints, so the 1M curves must be retrained
from initialization, not resumed.

## 1M-step results

Both methods were retrained from initialization on seeds 0–2 using the same
per-seed episode-by-episode TRAIN layout stream as the 200k runs. Each
checkpoint evaluates 100 sampled-action episodes, two on each VALIDATION
layout. No benchmark setting changed.

| Method | Seed | Validation success at 1M | Final-100 train success at 1M |
|---|---:|---:|---:|
| Plain PPO | 0 | 22% | 31% |
| Plain PPO | 1 | 26% | 32% |
| Plain PPO | 2 | 18% | 24% |
| Recurrent PPO (GRU) | 0 | 53% | 53% |
| Recurrent PPO (GRU) | 1 | 41% | 35% |
| Recurrent PPO (GRU) | 2 | 30% | 34% |

At 1M, mean validation success was 22.0% for PPO (median 22%, sample SD
4.0 pp) and 41.3% for recurrent PPO (median 41%, sample SD 11.5 pp). At 200k,
the same runs' validation means were 18.3% and 20.3%, respectively. Recurrent
PPO improves more over the additional budget, while plain PPO's mean changes
little; these are small-sample descriptive results, not a significance test.
Both methods fluctuate across checkpoints and seeds, so the curves do not
show monotonic learning.

| Method | Seed | Validation at 200k → 500k → 1M |
|---|---:|---:|
| Plain PPO | 0 | 17% → 26% → 22% |
| Plain PPO | 1 | 5% → 24% → 26% |
| Plain PPO | 2 | 33% → 15% → 18% |
| Recurrent PPO (GRU) | 0 | 16% → 28% → 53% |
| Recurrent PPO (GRU) | 1 | 23% → 44% → 41% |
| Recurrent PPO (GRU) | 2 | 22% → 32% → 30% |

Checkpoint-by-checkpoint validation and final-100 train success are in
`extended_checkpoints.csv`; rollout training records are in
`extended_rollouts.csv`; the plotted 1M curves are in
`learning_curves_1m.png`. A separate 200k plot with per-seed learning traces
and final-100 markers is `learning_curves_200k.png`.
