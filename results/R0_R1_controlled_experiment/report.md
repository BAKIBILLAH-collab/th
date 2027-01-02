# Controlled R0 vs R1 Experiment

## Summary

The result does not support a benefit from the windowed PPO-trained GRU memory in this comparison. R1 underperformed R0 on all three seeds at 500k environment steps.

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | Sample SD | Best checkpoint |
|---|---:|---:|---:|---:|---:|---:|
| R0 recurrent PPO | 28% | 44% | 32% | 34.67% | 8.33 pp | 45% (seed 1, 400k) |
| R1 windowed recurrent PPO | 27% | 32% | 20% | 26.33% | 6.03 pp | 40% (seed 1, 400k) |
| R1 - R0 | -1 pp | -12 pp | -12 pp | -8.33 pp | 6.35 pp | - |

The mean paired difference was **-8.33 percentage points** (95% paired t interval: **[-24.11, +7.44] pp**). The interval includes zero, so the paired result is not statistically convincing despite R1 losing every seed.

## Learning curves

| Method | Seed | 100k | 200k | 300k | 400k | 500k |
|---|---:|---:|---:|---:|---:|---:|
| R0 | 0 | 24% | 16% | 17% | 25% | 28% |
| R0 | 1 | 24% | 23% | 32% | 45% | 44% |
| R0 | 2 | 11% | 22% | 26% | 36% | 32% |
| R1 | 0 | 12% | 21% | 11% | 20% | 27% |
| R1 | 1 | 22% | 18% | 32% | 40% | 32% |
| R1 | 2 | 13% | 22% | 21% | 21% | 20% |

Normalized validation AUC over 100k-500k:

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| R0 | 0.168 | 0.268 | 0.211 |
| R1 | 0.143 | 0.234 | 0.161 |

R1 had lower validation AUC for every seed, which does not indicate faster learning on this run.

## Answers

1. **Did PPO-trained windowed GRU memory outperform recurrent PPO?** No.
2. **Was improvement consistent?** R1 was worse on all three seeds. This is a consistent negative direction, not evidence of a benefit.
3. **Did memory improve learning speed?** No in these checkpoints; R1's validation AUC was lower for seeds 0, 1 and 2.
4. **Did memory improve final validation generalization?** No. R1 scored 27%, 32% and 20%, versus 28%, 44% and 32% for R0.
5. **Was the difference statistically convincing?** No. The 95% paired interval includes zero. Only three paired seeds are available.
6. **Limitations:** Training and evaluation variance are substantial. R1's run is also substantially slower on this CPU. The existing export did not preserve policy/value losses or episode length, so these measurements are not available in the per-checkpoint evidence.

## Runtime

R0 training time by seed:

| Seed | 500k training seconds |
|---|---:|
| 0 | 960.8 |
| 1 | 869.2 |
| 2 | 867.6 |

R1 training time by seed:

| Seed | 500k training seconds |
|---|---:|
| 0 | 1832.9 |
| 1 | 1756.4 |
| 2 | 1698.9 |

Both arms used 100 VALIDATION episodes per checkpoint, no TEST layouts, and commit `ebd04b00e487fea2670843ebc9d0719f8cf902bf`.

## Integrity and missing fields

The completed runs used seeds 0-2, 500k steps, 100k checkpoints, 50 V2 VALIDATION layouts and 100 episodes per checkpoint. R0 uses `RecurrentPPO` with the existing 16-observation window. R1 uses `use_rl2_memory=True` with 16 observation/action/reward/status features, but no ICM, hierarchy, DIAYN, adaptive curiosity, competence curriculum, EWC or replay.

Policy loss, value loss and episode length were not present in the current checkpoint CSV format. Approximate KL and entropy are available for R1 but policy/value loss is unavailable for both arms. This report does not fabricate those values.
