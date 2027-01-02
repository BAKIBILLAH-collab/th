# Adaptive Curiosity + Skill Discovery (2D gridworld)

Architecture -> file map
| Box in your design | Where |
|---|---|
| State encoder (MLP) | `models.StateEncoder` |
| Optional scenario analysis (+SHAP) | `models.ScenarioClassifier`, `explain_shap.py` |
| PPO (skill-conditioned actor-critic) | `models.ActorCritic`, `Agent._update_low` |
| ICM + episodic count novelty | `models.ICM`, `GridWorld.step`, `Agent.update` |
| Adaptive curiosity controller (REINFORCE on learning-progress meta-reward) | `models.CuriosityController`, `Agent._coordinate` |
| MCMC uncertainty (Metropolis, Bayesian quadratic model of beta -> meta-reward) | `agent.BetaPosterior` |
| DIAYN | `models.Discriminator`, reward `log q(z|s') - log p(z)` |
| Hierarchical RL (options, high-level PPO) | `models.HighLevel`, `Agent._update_high` |
| Continual learning (EWC or replay/distillation) | `Agent._consolidate`, `Agent._replay_loss_low` |
| LCORPP | NOT implemented (see notes) |

## Run
    pip install -r requirements.txt
    python train.py --variant full --seed 0 --steps 200000 --shift 100000     # one run (~4-5 min CPU)
    python run_all.py --variants hier full_nocount full --seeds 5 --steps 200000 --workers 1
    python analyze.py --runs runs --out analysis                               # tables, t-tests, figures
    python explain_shap.py --run runs/full/seed0 --out analysis                # optional SHAP

## Variants (ablation ladder = your staged plan)
ppo -> ppo_icm -> diayn -> hier_free -> hier -> full_nocount -> full ; plus full_replay, full_mcmc.
`full` adds within-episode inverse-square-root state-count novelty to ICM. Each intrinsic term is normalized by its own running standard deviation before the shared `beta` scaling; `full_nocount` is the matched ablation.
`hier_free` keeps DIAYN skills reward-free; `hier` and the full variants also train skill policies with
the sparse task reward, preventing the high-level selector from being the only component that can learn
to discover the target.

## Experiment protocol
### Integrated H0-H4 hybrid

H0 preserves the exact R0 recurrent PPO implementation. H1-H4 use the
R0-compatible recurrent backbone and do not use the underperforming R1
windowed GRU memory inputs.

Short smoke commands:
```
python integrated_hybrid.py --out results/integrated_hybrid
```

Exact H configuration runner commands:
```
python recurrent_memory_ablation_v2.py --method R0 --out diagnostics/H0
python recurrent_memory_ablation_v2.py --method R1 --out diagnostics/H1_fixed
```

H1 fixed/annealed, H2, H3 and H4 are represented by `H1_fixed`,
`H1_annealed`, `H2`, `H3`, `H4_none`, `H4_ewc`, `H4_replay`, and
`H4_both` in `RUN_OVERRIDES` in `full_context_ablation_v2.py`.

Examples:
```
python -c "from full_context_ablation_v2 import _train_one; _train_one('H1_fixed',0,'diagnostics/H1_fixed',budget=500000,checkpoint_every=100000)"
python -c "from full_context_ablation_v2 import _train_one; _train_one('H1_annealed',0,'diagnostics/H1_annealed',budget=500000,checkpoint_every=100000)"
python -c "from full_context_ablation_v2 import _train_one; _train_one('H2',0,'diagnostics/H2',budget=500000,checkpoint_every=100000)"
python -c "from full_context_ablation_v2 import _train_one; _train_one('H3',0,'diagnostics/H3',budget=500000,checkpoint_every=100000)"
python -c "from full_context_ablation_v2 import _train_one; _train_one('H4_both',0,'diagnostics/H4_both',budget=500000,checkpoint_every=100000)"
```

The H4 dynamic protocol is callable separately and is not part of static smoke:
```
python -c "from integrated_hybrid import run_h4_dynamic_protocol; print(run_h4_dynamic_protocol('results/integrated_hybrid'))"
```

No TEST layouts are used by these development runners.

### R0-R4 windowed recurrent memory experiment

The new recurrent arm is **windowed recurrent PPO with PPO-trained GRU memory**
and RL2-inspired previous-action, reward and termination inputs. It uses a
sliding 16-step sequence and does not claim persistent cross-episode hidden
state. Independent layout episodes reset the recurrent history; within a task,
evaluation episodes preserve the online RL2-style history until the task boundary.

R0 and R1-R4b use the same benchmark, seeds, 500k budget, PPO settings and
VALIDATION-only evaluation. EWC and replay remain disabled for R0-R4b. TEST
layout seeds are reserved and are not used by these commands.

Short smoke runs:
```
python recurrent_memory_ablation_v2.py --method R0 --timing-test
python recurrent_memory_ablation_v2.py --method R1 --timing-test
python recurrent_memory_ablation_v2.py --method R2 --timing-test
python recurrent_memory_ablation_v2.py --method R3 --timing-test
python recurrent_memory_ablation_v2.py --method R4a --timing-test
python recurrent_memory_ablation_v2.py --method R4b --timing-test
```

Full resumable runs:
```
python recurrent_memory_ablation_v2.py --method R0 --out diagnostics/R0_recurrent_ppo_500k
python recurrent_memory_ablation_v2.py --method R1 --out diagnostics/R1_windowed_memory_500k
python recurrent_memory_ablation_v2.py --method R2 --out diagnostics/R2_windowed_memory_fixed_icm_500k
python recurrent_memory_ablation_v2.py --method R3 --out diagnostics/R3_windowed_memory_annealed_icm_500k
python recurrent_memory_ablation_v2.py --method R4a --out diagnostics/R4a_hierarchy_skills_500k
python recurrent_memory_ablation_v2.py --method R4b --out diagnostics/R4b_competence_curriculum_500k
```

R2 and R3 use isolated ICM feature representations, so ICM inverse-dynamics
loss does not directly update policy memory. The separate `shared` setting
preserves the existing shared-representation behavior for an explicit ablation.
The environment now generates seeded layouts with random obstacles and a reachable random hidden goal.
The observation has 52 values: normalized position, a local 5x5 obstacle patch, and a local 5x5
episode-visit patch; it contains no goal or layout-context field. TRAIN seeds are 0-199, VALIDATION
seeds are 1000-1049, and TEST seeds are 5000-5099. Development and calibration do not use TEST.

`ppo` is the strict plain baseline: raw 52-D observations and no context encoder. Context-enabled
variants (including `ppo_icm`) default to a 32-dimensional context input; use
`Config.from_preset("ppo", context_dim=32)` or the `context_ppo` Stage 3.5 diagnostic to compare
against plain PPO. `EnvContextEncoder` processes the previous 16 observation/action pairs. It is
optimized only by self-supervised next-observation prediction; policy, high-level, and controller
inputs use detached context snapshots, so their losses cannot train the context encoder. The agent
does not receive layout IDs or the scheduled layout switch. `ChangeDetector` uses a running ICM-error
z-score and recent-return drop, requires persistent anomalies, and applies a 100-step cooldown. A
detected change triggers the configured EWC consolidation or replay snapshot and raises the
controller's internal change feature; EWC is capped at four terms.

`train.py` reports adaptation on the currently trained layout and retention on earlier TRAIN layouts;
it reports aggregate held-out VALIDATION performance in separate fields. Evaluation state and random
number streams are restored after each evaluation.

Run `python probe_context.py --run runs/ppo/seed0` (and the equivalent path for other variants) to
measure validation-layout identity decodability. The linear probe holds out one episode per layout,
balances layout samples before fitting and scoring, and reports both the number of distinct layouts
and the corresponding uniform chance level. `train.py` logs detector delay and stable-period false
positive rate. The optional scenario classifier is fitted separately for SHAP analysis and has no
path into RL optimization.

## Metrics (analysis/summary.md, metrics.png)
- pre_AUC_succA: learning speed on A; final_succ_A / final_succ_B
- retention = final success on A / peak success on A before shift
- adapt_steps: steps after shift until success on B >= 0.5
- first_discovery_A / first_discovery_B_after_shift: first training success in each phase
- final_steps_to_goal_*: mean episode length among successful final-evaluation episodes
- final_mi_*: I(Z; displacement) in bits, plug-in estimate (max log2 K = 2.58); useful_skills: distinct skills with displacement >= 2 cells
- coverage: fraction of free cells visited per episode
- compose_gain: hierarchical success minus best single skill success
- train_ret_std (stability), mean_beta, steps_per_sec (compute cost)
- Welch t-tests vs ppo_icm and hier (ttests_vs_*.csv)

## Honest notes
- Run at least five independent seeds per variant before making performance claims; report mean and
  standard deviation, and retain `full_nocount` as the ablation for the added count-based novelty term.
- Layout A is hard (sparse reward); expect high seed variance. Use >=5 seeds, ideally 10.
- The controller gets few updates (~400 per run); its benefit must be shown empirically.
  If full == hier, that is a valid negative result.
- Skill-MI uses 40 start cells/skill (plug-in estimate is biased upward, but equally for all variants).
- The detector is heuristic and has not yet been validated on a multi-seed stream experiment; its synthetic unit test is not evidence of reliable real-world change detection.
- LCORPP needs ASP reasoning + POMDP planning and does not plug into a neural RL agent; omitted.
- Tune: beta_max, diayn_coef, ewc_lambda in agent.Config.

## Historical pilot results

The fixed-layout, single-seed results below predate the procedural benchmark. They are historical
observations only, not evidence that a variant is effective or that the thesis hypothesis is supported.

| Variant | Layout A final | Layout B final | Retention | Adaptation |
|---|---:|---:|---:|---:|
| `ppo` control | 100% | 100% | 100% | reached B threshold 19,968 steps after shift |
| `hier` | 5% | 0% | 14.3% | threshold not reached |
| `full_nocount` | 0% | 0% | 0% | threshold not reached |
| `full` task-aware | 5% | 50% | 16.7% | threshold reached 20,153 steps after shift |
| `full` context-aware | 0% | 20% | 0% | threshold not reached |
| `full_replay` | 0% | 30% | 0% | threshold reached by evaluation immediately after discovery |

See [BENCHMARK.md](BENCHMARK.md) for the calibrated procedural benchmark, its frozen parameters,
and the unvarnished calibration results.
