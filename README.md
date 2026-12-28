# Adaptive Curiosity + Skill Discovery (2D gridworld)

Architecture -> file map
| Box in your design | Where |
|---|---|
| State encoder (MLP) | `models.StateEncoder` |
| Scenario classifier (+SHAP) | `models.ScenarioClassifier`, `explain_shap.py` |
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
The goal is deliberately hidden; the agent must discover it from sparse success reward. A layout
context bit is observable, but does not encode the target; this matches the supplied environment-change
signal and lets the policy retain context-specific behavior. The start is midway along the left edge
so the two layouts' corner goals are comparable in distance. Layout A is used for `--shift` steps,
then layout B introduces new obstacles and a relocated hidden goal. Every
`--eval_every` steps both layouts are evaluated, so you get learning curves, discovery and retention.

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
- Env-change indicator is given to the agent (triggers EWC/replay), a simplification; a detector could replace it.
- LCORPP needs ASP reasoning + POMDP planning and does not plug into a neural RL agent; omitted.
- Tune: beta_max, diayn_coef, ewc_lambda in agent.Config.

## Thesis benchmark status

The hidden-target benchmark was balanced to give layouts A and B comparable shortest-path distance
(14 and 13 moves). All metrics below use one seed (seed 0) and are only seed-level evidence.

| Variant | Layout A final | Layout B final | Retention | Adaptation |
|---|---:|---:|---:|---:|
| `ppo` control | 100% | 100% | 100% | reached B threshold 19,968 steps after shift |
| `hier` | 5% | 0% | 14.3% | threshold not reached |
| `full_nocount` | 0% | 0% | 0% | threshold not reached |
| `full` task-aware | 5% | 50% | 16.7% | threshold reached 20,153 steps after shift |
| `full` context-aware | 0% | 20% | 0% | threshold not reached |
| `full_replay` | 0% | 30% | 0% | threshold reached by evaluation immediately after discovery |

A defensible thesis can report the adaptation benefit of the task-aware coordinated variant, while
explicitly treating it as a staged ablation result rather than a solved benchmark claim. The plain
PPO control establishes that the environment is learnable; low ablation scores establish that the
hierarchical and continual-learning components add real inductive cost. Before making performance
claims, run at least five seeds for `ppo`, `hier`, `full_nocount`, `full`, and `full_replay`.
