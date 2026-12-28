# TRAIN layout-cadence diagnostic

Plain PPO, 200,000 training environment steps per run, same three seeds (0, 1, 2) under both schedules. The rollout schedule keeps one TRAIN layout fixed for a rollout and changes it between rollouts; the episode schedule draws a new TRAIN layout after every episode. Both use the frozen benchmark parameters (12x12, 15 obstacles, minimum path 14, max steps 70). Validation is reported separately over all 50 VALIDATION layouts. No TEST layouts are generated or inspected.

Per-rollout logging records completed-episode successes, pre-normalization advantage standard deviation, and sampled-action entropy. The policy receives only reset/step access and raw observations; layout identifiers are retained only by the external diagnostic logger.

## Per-seed results

| Cadence | Seed | Train success | Last-100 train success | Validation success | Mean pre-norm advantage SD | Mean entropy | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| rollout | 0 | 0.560 | 0.740 | 0.560 | 0.0804 | 0.8044 | 200000 |
| rollout | 1 | 0.595 | 0.710 | 0.530 | 0.0859 | 0.6816 | 200000 |
| rollout | 2 | 0.608 | 0.630 | 0.630 | 0.0899 | 0.7919 | 200000 |
| episode | 0 | 0.818 | 0.900 | 0.910 | 0.1185 | 0.4655 | 200000 |
| episode | 1 | 0.735 | 0.880 | 0.910 | 0.1330 | 0.5806 | 200000 |
| episode | 2 | 0.701 | 0.900 | 0.890 | 0.1391 | 0.5097 | 200000 |

## Across-seed summary

| Cadence | Metric | n | Mean | Median | Sample SD |
|---|---|---:|---:|---:|---:|
| rollout | training_success_rate | 3 | 0.5878 | 0.5948 | 0.0245 |
| rollout | final_100_train_success | 3 | 0.6933 | 0.7100 | 0.0569 |
| rollout | mean_advantage_std_pre_norm | 3 | 0.0854 | 0.0859 | 0.0048 |
| rollout | mean_rollout_entropy | 3 | 0.7593 | 0.7919 | 0.0676 |
| rollout | validation_success | 3 | 0.5733 | 0.5600 | 0.0513 |
| rollout | validation_return | 3 | 0.5733 | 0.5600 | 0.0513 |
| rollout | wall_seconds | 3 | 513.9298 | 469.2775 | 300.2345 |
| episode | training_success_rate | 3 | 0.7512 | 0.7351 | 0.0602 |
| episode | final_100_train_success | 3 | 0.8933 | 0.9000 | 0.0115 |
| episode | mean_advantage_std_pre_norm | 3 | 0.1302 | 0.1330 | 0.0106 |
| episode | mean_rollout_entropy | 3 | 0.5186 | 0.5097 | 0.0581 |
| episode | validation_success | 3 | 0.9033 | 0.9100 | 0.0115 |
| episode | validation_return | 3 | 0.9033 | 0.9100 | 0.0115 |
| episode | wall_seconds | 3 | 245.9621 | 245.3343 | 4.7263 |

Rollouts logged: 2258. One-layout-per-rollout violations: 0. Per-rollout data are in `rollouts.csv`.
