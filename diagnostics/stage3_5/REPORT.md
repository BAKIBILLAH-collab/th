# Stage 3.5 diagnostic

Budget: 200,000 training environment steps per run. The 10 plain-PPO stability runs also supply the three plain-PPO pilot seeds. Pilot methods use seeds (0, 1, 2), matching the plain-PPO runs. Each run uses the same seed-specific TRAIN layouts, with one unannounced switch requested at 100,000 steps and applied at the next natural episode boundary. Validation uses 100 sampled-action episodes across all 50 VALIDATION layouts at each 10,000-step checkpoint. Frozen benchmark parameters remain size=12, obstacles=15, minimum_path=14, max_steps=70. No TEST layouts are generated or inspected.

Training goal positions vary across 11 distinct cells among 20 used TRAIN layouts; VALIDATION goals use 12 distinct cells across 50 layouts. Sparse episode return equals binary success in this environment.

Plain PPO final validation success across 10 seeds has sample SD=0.0937; the seed-specific two-layout mean shortest-path range is 14.0–15.5. Exploratory Pearson r between mean TRAIN path length and final validation success: 0.140. Because initialization/action randomness and TRAIN layouts both vary by seed, this design cannot causally separate their contributions.

## Information access audit

All four methods receive the same 52-D observation and sparse reward. No method receives a layout ID, privileged observation context bit, scenario label, or external switch flag. Context-enabled methods receive only their learned latent context from observation/action history. Switch timing is retained by the runner only for offline scoring. The adaptive controller's new-position signal is computed from positions observed by the agent; training no longer reads the environment's complete grid or global visit map. Policy evaluation uses sampled actions; it restores the training Torch/NumPy/agent RNG states.

## Methods

- **plain_ppo:** Raw 52-D observations; no context encoder, ICM, skills, EWC, or replay.
- **context_ppo:** PPO plus 16-step self-supervised context encoder; no ICM, skills, EWC, or replay.
- **recurrent_ppo:** GRU over a 16-observation raw-state window; no context bit, ICM, skills, EWC, or replay.
- **full:** Adaptive hierarchical preset; ICM, DIAYN skills, context encoder, count novelty, EWC.

## Per-seed results

| Method | Seed | Final train success (last 100) | Final validation success | Validation return | Train entropy | Switch step | Detector fires | Detection delay | False alarms / 10k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain_ppo | 0 | 0.730 | 0.100 | 0.100 | 0.275 | 100011 | [] |  | N/A |
| plain_ppo | 1 | 1.000 | 0.060 | 0.060 | 0.002 | 100004 | [] |  | N/A |
| plain_ppo | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 100009 | [] |  | N/A |
| plain_ppo | 3 | 0.000 | 0.060 | 0.060 | 0.761 | 100010 | [] |  | N/A |
| plain_ppo | 4 | 1.000 | 0.110 | 0.110 | 0.301 | 100015 | [] |  | N/A |
| plain_ppo | 5 | 0.000 | 0.260 | 0.260 | 0.753 | 100011 | [] |  | N/A |
| plain_ppo | 6 | 0.000 | 0.000 | 0.000 | 0.136 | 100003 | [] |  | N/A |
| plain_ppo | 7 | 0.000 | 0.000 | 0.000 | 0.333 | 100030 | [] |  | N/A |
| plain_ppo | 8 | 1.000 | 0.190 | 0.190 | 0.002 | 100030 | [] |  | N/A |
| plain_ppo | 9 | 1.000 | 0.210 | 0.210 | 0.010 | 100008 | [] |  | N/A |
| context_ppo | 0 | 0.000 | 0.000 | 0.000 | 0.004 | 100000 | [] |  | N/A |
| context_ppo | 1 | 0.000 | 0.000 | 0.000 | 0.142 | 100028 | [] |  | N/A |
| context_ppo | 2 | 0.000 | 0.170 | 0.170 | 0.516 | 100005 | [] |  | N/A |
| recurrent_ppo | 0 | 0.000 | 0.000 | 0.000 | 0.655 | 100030 | [] |  | N/A |
| recurrent_ppo | 1 | 1.000 | 0.170 | 0.170 | 0.077 | 100018 | [] |  | N/A |
| recurrent_ppo | 2 | 0.000 | 0.130 | 0.130 | 0.420 | 100013 | [] |  | N/A |
| full | 0 | 0.020 | 0.050 | 0.050 | 1.134 | 100011 | [4019, 6764, 13070, 14610, 19023, 30430, 31045, 41783, 43986, 44691, 50507, 58148, 60891, 63050, 64439, 65215, 68994, 70345, 74318, 75288, 77399, 77969, 81758, 86410, 88333, 89573, 91550, 93225, 95965, 97572, 98020, 107863, 114580, 124957, 126180, 126992, 130283, 131973, 134056, 136745, 137251, 139568, 142413, 142755, 143629, 153005, 160766, 162198, 163722, 164897, 169276, 177072, 182164, 193615, 193992, 194518, 195585, 199244, 199739] | 7852 | 3.100 |
| full | 1 | 0.050 | 0.170 | 0.170 | 1.192 | 100066 | [2003, 4334, 6506, 8437, 16916, 18197, 20210, 24227, 36516, 38680, 42598, 46223, 48544, 55944, 58028, 62037, 63475, 64791, 69937, 72481, 82667, 83138, 83837, 89914, 90681, 101051, 102685, 109567, 111491, 112662, 119458, 119600, 125061, 131338, 142330, 144381, 145869, 152597, 164548, 166290, 168027, 188679] | 985 | 2.498 |
| full | 2 | 0.280 | 0.110 | 0.110 | 1.187 | 100006 | [753, 1389, 3214, 6499, 13285, 15883, 18984, 22484, 23054, 26956, 29073, 29572, 31029, 36065, 41417, 41668, 45315, 54169, 66077, 78647, 84722, 85032, 94461, 96183, 101624, 102094, 113709, 114153, 118261, 118964, 124785, 126654, 130262, 131610, 135172, 136320, 138767, 146071, 147267, 153158, 153767, 155841, 157608, 161704, 170696, 172233, 172869, 177899, 179247, 180136, 188005, 197280, 198516, 199993] | 1618 | 2.400 |

## Across-seed summary

| Method | Metric | n | Mean | Median | Sample SD |
|---|---|---:|---:|---:|---:|
| plain_ppo | final_train_success_100 | 10 | 0.4730 | 0.3650 | 0.5050 |
| plain_ppo | final_train_return_100 | 10 | 0.4730 | 0.3650 | 0.5050 |
| plain_ppo | final_train_entropy_100 | 10 | 0.2574 | 0.2055 | 0.2943 |
| plain_ppo | final_validation_success | 10 | 0.0990 | 0.0800 | 0.0937 |
| plain_ppo | final_validation_return | 10 | 0.0990 | 0.0800 | 0.0937 |
| plain_ppo | final_validation_entropy | 10 | 0.2453 | 0.1706 | 0.2256 |
| plain_ppo | switch_time | 10 | 100013.1000 | 100010.5000 | 9.5505 |
| plain_ppo | wall_seconds | 10 | 370.9888 | 309.1033 | 94.5387 |
| context_ppo | final_train_success_100 | 3 | 0.0000 | 0.0000 | 0.0000 |
| context_ppo | final_train_return_100 | 3 | 0.0000 | 0.0000 | 0.0000 |
| context_ppo | final_train_entropy_100 | 3 | 0.2208 | 0.1421 | 0.2651 |
| context_ppo | final_validation_success | 3 | 0.0567 | 0.0000 | 0.0981 |
| context_ppo | final_validation_return | 3 | 0.0567 | 0.0000 | 0.0981 |
| context_ppo | final_validation_entropy | 3 | 0.1663 | 0.0243 | 0.2582 |
| context_ppo | switch_time | 3 | 100011.0000 | 100005.0000 | 14.9332 |
| context_ppo | wall_seconds | 3 | 600.8840 | 606.1278 | 16.5403 |
| recurrent_ppo | final_train_success_100 | 3 | 0.3333 | 0.0000 | 0.5774 |
| recurrent_ppo | final_train_return_100 | 3 | 0.3333 | 0.0000 | 0.5774 |
| recurrent_ppo | final_train_entropy_100 | 3 | 0.3842 | 0.4205 | 0.2910 |
| recurrent_ppo | final_validation_success | 3 | 0.1000 | 0.1300 | 0.0889 |
| recurrent_ppo | final_validation_return | 3 | 0.1000 | 0.1300 | 0.0889 |
| recurrent_ppo | final_validation_entropy | 3 | 0.4749 | 0.3976 | 0.1748 |
| recurrent_ppo | switch_time | 3 | 100020.3333 | 100018.0000 | 8.7369 |
| recurrent_ppo | wall_seconds | 3 | 481.2622 | 477.1784 | 10.2479 |
| full | final_train_success_100 | 3 | 0.1167 | 0.0500 | 0.1422 |
| full | final_train_return_100 | 3 | 0.1167 | 0.0500 | 0.1422 |
| full | final_train_entropy_100 | 3 | 1.1711 | 1.1866 | 0.0321 |
| full | final_validation_success | 3 | 0.1100 | 0.1100 | 0.0600 |
| full | final_validation_return | 3 | 0.1100 | 0.1100 | 0.0600 |
| full | final_validation_entropy | 3 | 1.1639 | 1.1670 | 0.0121 |
| full | switch_time | 3 | 100027.6667 | 100011.0000 | 33.2916 |
| full | false_alarms_before_switch | 3 | 26.6667 | 25.0000 | 3.7859 |
| full | false_alarms_per_10000_stable_steps | 3 | 2.6660 | 2.4984 | 0.3788 |
| full | detected_after_switch | 3 | 1.0000 | 1.0000 | 0.0000 |
| full | detection_delay | 3 | 3485.0000 | 1618.0000 | 3795.1534 |
| full | wall_seconds | 3 | 777.7364 | 763.1189 | 38.3240 |

Skill counts distinguish low-level action steps from high-level option selections. `skill_behavior.csv` compares mean displacements from the same held-out starts; skills are marked behaviorally distinguishable when their nearest peer differs by at least one cell in mean displacement. These are exploratory measures.

`summary.csv` reports n, mean, median and sample standard deviation for each numeric metric.

## Deviations and limitations

- The three plain-PPO pilot runs reuse seeds 0–2 from the ten-seed stability set; they are not rerun.
- The four pilot methods use 200,000 total steps each; full-model skill discovery is learned within this budget, with no separate pretraining allocation.
- The diagnostic uses one requested switch at 100,000 steps, applied at the next natural episode boundary. The actual transition step is logged and used only for offline detector scoring; this is not Stage 4's five-phase stream.
- An initial run attempt was stopped after source audit found that its collector API received a switch-specific rollout-stop flag. Its partial checkpoints are excluded; the final runner changes layouts behind ordinary environment resets and sends no switch-specific argument to any learner.
- Evaluation uses sampled actions. Sparse returns are identical to binary success here, so they are not independent performance evidence.
- The pilot has three seeds per non-plain method and is descriptive, not a significance test. All failures and tracebacks are in `failures.csv` when present.

Failures recorded: 0. See `failures.csv` for tracebacks.
