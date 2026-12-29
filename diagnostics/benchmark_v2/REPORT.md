# Benchmark v2 diagnostic and calibration

All layout-distribution analyses and calibrations use TRAIN seeds 0–199 and VALIDATION seeds 1000–1049 only. TEST seeds are neither generated nor read. Benchmark v1's implementation and frozen parameters remain unchanged.

## V1 goal distribution and scripted sweep

V1's 200 TRAIN layouts used 26 distinct goal cells; its 50 VALIDATION layouts used 12 distinct goal cells. The complete grid-cell counts are in `v1_goal_distribution.csv`. The most frequent TRAIN goal cells (top 8) account for 157/200 layouts (78.5%). They are listed in `v1_common_goal_cells.csv`.

A scripted obstacle-aware sweep that visits those common cells in TRAIN frequency order, without reading the goal, succeeded on 47/50 VALIDATION layouts (94.0%). This baseline uses the full obstacle map for navigation and is reported as a scripted reference, not a policy-fair comparison. Per-layout outcomes are in `v1_scripted_sweep_validation.csv`.

## V2 design

V2 uses a 12x12 grid, 15 obstacles, minimum Manhattan/path length 6, and 70 steps. Starts are sampled from feasible free cells for the selected direction. Goal directions are the eight 45-degree compass sectors (E, NE, N, NW, W, SW, S, SE); a seeded random permutation gives one of each direction per block of eight layout seeds. Training draws a new TRAIN seed after every episode reset. The 52-D observation contains no goal or direction label, and the learner's environment view exposes only reset and step.

V2 TRAIN starts occupy 103 distinct cells; among occupied cells, per-cell counts range from 1 to 6. TRAIN direction counts: E=25, NE=25, N=25, NW=25, W=25, SW=25, S=25, SE=25. Start quadrant counts (NW, NE, SW, SE) are (48, 51, 46, 55) for TRAIN and (14, 12, 17, 7) for VALIDATION; goal quadrant counts are (56, 42, 43, 59) and (15, 11, 11, 13). Full start, goal, and direction distributions for TRAIN and VALIDATION are in the corresponding `v2_*_distribution.csv` files.

Calibration budget: 200,000 training steps per seed, 3 matched seeds per method, new TRAIN layout every episode, and 100 sampled-action VALIDATION episodes per seed (two per each of 50 layouts). Results are descriptive, not a significance test.

## Per-seed calibration results

| Method | Seed | Train success | Last-100 train success | Validation success | Mean pre-norm advantage SD | Mean entropy |
|---|---:|---:|---:|---:|---:|---:|
| ppo | 0 | 0.170 | 0.230 | 0.170 | 0.1029 | 0.6942 |
| ppo | 1 | 0.181 | 0.190 | 0.050 | 0.1048 | 0.5650 |
| ppo | 2 | 0.178 | 0.300 | 0.330 | 0.1070 | 0.6568 |
| recurrent_ppo | 0 | 0.188 | 0.100 | 0.160 | 0.1150 | 0.7698 |
| recurrent_ppo | 1 | 0.247 | 0.330 | 0.230 | 0.1207 | 0.9115 |
| recurrent_ppo | 2 | 0.171 | 0.250 | 0.220 | 0.1025 | 0.9258 |

## Across-seed summary

| Method | Metric | n | Mean | Median | Sample SD |
|---|---|---:|---:|---:|---:|
| ppo | training_success_rate | 3 | 0.1761 | 0.1776 | 0.0053 |
| ppo | final_100_train_success | 3 | 0.2400 | 0.2300 | 0.0557 |
| ppo | mean_advantage_std_pre_norm | 3 | 0.1049 | 0.1048 | 0.0020 |
| ppo | mean_rollout_entropy | 3 | 0.6387 | 0.6568 | 0.0665 |
| ppo | validation_success | 3 | 0.1833 | 0.1700 | 0.1405 |
| ppo | validation_return | 3 | 0.1833 | 0.1700 | 0.1405 |
| ppo | validation_entropy | 3 | 0.2975 | 0.2886 | 0.0265 |
| ppo | wall_seconds | 3 | 214.3512 | 214.4664 | 0.3984 |
| recurrent_ppo | training_success_rate | 3 | 0.2022 | 0.1882 | 0.0399 |
| recurrent_ppo | final_100_train_success | 3 | 0.2267 | 0.2500 | 0.1168 |
| recurrent_ppo | mean_advantage_std_pre_norm | 3 | 0.1127 | 0.1150 | 0.0093 |
| recurrent_ppo | mean_rollout_entropy | 3 | 0.8690 | 0.9115 | 0.0863 |
| recurrent_ppo | validation_success | 3 | 0.2033 | 0.2200 | 0.0379 |
| recurrent_ppo | validation_return | 3 | 0.2033 | 0.2200 | 0.0379 |
| recurrent_ppo | validation_entropy | 3 | 0.6970 | 0.7328 | 0.0629 |
| recurrent_ppo | wall_seconds | 3 | 341.9306 | 340.7577 | 2.0504 |

Per-rollout results, including the layouts actually used, successes, pre-normalization advantage standard deviation, and entropy, are in `rollouts.csv`.
