# Integrated Hybrid Smoke Diagnostic Audit

Audit scope: existing H0-H4 smoke outputs at commit `ebd04b0`, no retraining,
500k run, source modification or TEST-layout access.

## 1. H4_dynamic: 140-step stop

**Cause:** intentional smoke-loop termination, not an exception or checkpoint
failure.

`_dynamic_h4_smoke` in `integrated_hybrid.py:82-111` performs two independent
rollout calls with `agent.cfg.n_steps = 64`. Hierarchical collection stops after
option boundaries once the configured rollout length is reached
(`agent.py:608-616`). The two calls accounted for 140 visible environment steps.
The smoke loop then completed normally.

The completed stdout for the static/H4 smoke in shell 248 contains no traceback,
stderr, or failure message. The dynamic result ended in
`smoke_results.csv` as `H4_dynamic,passed,140,,0,0,0,False`.

No H4_dynamic checkpoint or dedicated log was created. It was an in-memory
two-rollout diagnostic only.

## 2. Dynamic layout and adaptation

The initial layout seed was 85. `_dynamic_h4_smoke` called
`env.set_layout(1)` and `env.reset()` before the second rollout
(`integrated_hybrid.py:91-101`). Thus layout 85 was changed to layout 1,
and no layout ID or switch signal was passed to the policy.

This is a real layout change, but it is not an adaptation study:

- No post-switch validation episodes were run.
- No old-layout retention score was recorded.
- No new-layout success score was recorded.
- The change detector and continual modules were not exercised to a statistically
  meaningful state.
- No adaptation or checkpoint recovery was verified.

## 3. Change detector, EWC and replay

The 140-step smoke recorded `change_detector_fires=0`,
`ewc_terms=0`, and `replay_active=False`.

That result is because the detector did not fire; it is not evidence that
EWC/replay are broken. H4_both configures `continual="ewc"` and
`use_replay=True` (`full_context_ablation_v2.py:181-182`). Detected changes:

- call `_consolidate` for EWC (`agent.py:1106-1108`);
- set a replay snapshot when replay or `use_replay` is enabled
  (`agent.py:1110-1130`);
- apply replay loss and EWC loss during PPO updates
  (`agent.py:918-921`, `agent.py:1097-1100`).

The short 140-step run is below a useful change-detection validation window.
It should not be reported as EWC/replay smoke evidence.

## 4. H0 parity

**Verdict: PASS for smoke execution.**

H0 calls `_train_r0`, the existing `RecurrentPPO` implementation
(`integrated_hybrid.py:28-44`; `diagnostic_stage35.py:86-220`).

Confirmed:

- 16 raw observation window.
- Hidden dimension 64.
- Direct policy/value heads.
- lr 5e-4.
- epochs 4.
- minibatch 128.
- 5000 steps and 100 V2 validation episodes.

No ICM, DIAYN, hierarchy, competence curriculum, EWC or replay was enabled.
The smoke run scored 15% validation success. This is a 5k weak-result marker,
not a performance claim.

## 5. H1_fixed and H1_annealed

**Verdict: READY WITH REWARD-DIAGNOSTIC FIX.**

Both completed 5000 steps and exported finite ICM diagnostics.
Fixed ICM remained beta 0.01. Annealed ICM moved to 0.0099 at 5k.

Confirmed ICM isolation:

- `R0RecurrentBackbone` supplies the recurrent representation
  (`models.py:15-27`, `agent.py:159-164`).
- Isolated ICM feature conversion detaches policy features
  (`models.py:192-215`).
- `_update_low` uses isolated ICM features for inverse/forward loss
  (`agent.py:925-940`).

No ICM gradients were observed reaching the R0 policy memory in isolated mode.

**Confirmed diagnostic bug:** the intrinsic/extrinsic ratio denominator uses
`abs(mean external) + 1e-8` (`agent.py:829-831`). When a short sparse-reward
smoke has mean external reward near zero, the ratio becomes millions or billions.
The result is finite but scientifically misleading.

H1 fixed: 3144769.5 in the existing CSV.
H1 annealed: 2065413.125.

This does not indicate an intrinsic-reward gradient or ICM bug; it indicates
the ratio reporting scale needs robust aggregation.

## 6. H2

**Verdict: READY WITH SHORT-RUN CAUTION.**

H2 completed 5000 steps with ICM, DIAYN and hierarchy enabled.

Reward log:

- External reward: 0.00216
- Beta-scaled ICM reward: 0.05876
- DIAYN reward: -0.00035
- Policy entropy: 1.23376
- Discriminator loss: 1.76996

ICM was isolated; the DIAYN discriminator loss reached the existing
discriminator only. The low 5000-step mean is not evidence of dominance or
performance.

The intrinsic/extrinsic ratio also inherited the near-zero-external denominator
bug.

## 7. H3 and competence-progress

**Verdict: READY WITH CAUTION.**

H3 completed 5000 steps and used six skill decisions with a balanced-looking
distribution: 15, 12, 15, 10, 10 and 11 selections.

Competence and learning progress were training-derived:

- Skills 1, 2, 4 and 5 had nonzero competence in the smoke.
- Progress values were finite.
- No validation or test success entered competence calculations.

The curriculum preference is integrated into the high-level categorical
distribution before sampling (`agent.py:447-465`,
`agent.py:386-410`).

The rollout stores the exact `curriculum_bias` and adjusted log probability
for the sampled skill. `_update_high` adds that stored bias to the new base
logits during PPO optimization (`agent.py:911-934`).

The first PPO ratio should be approximately one before high-level parameter
updates, and existing regression coverage checks this behavior.

No confirmed curriculum bug is present in the 5k diagnostic.

## 8. H4_none

**Verdict: PASS.**

H4_none completed 5000 steps with the H3 architecture and no continual-learning
updates. It logged the same H3 reward and skill state.

No EWC or replay update path was activated.

## 9. ICM and DIAYN interaction

The short diagnostics show intrinsic and DIAYN rewards are finite and separately
logged. Isolated ICM and DIAYN are not coupled through policy-memory gradients:

- ICM isolated representation is detached from the R0 backbone.
- DIAYN cross-entropy trains the existing discriminator.
- DIAYN reward is separate in `R_total`.

The combined reward is:

`R_total = R_external + beta * R_ICM + diayn_coef * R_DIAYN`

The sparse H1/H2/H3 ratios require robust reporting. They are not evidence that
curiosity dominates learning at 500k.

## 10. Experimental integrity

Confirmed:

- No TEST layout seed was referenced by the smoke runner.
- H0-H4 static smokes used V2 and VALIDATION-only evaluation.
- H4_dynamic switched 85 to 1 and did not expose layout identity to policy input.
- Evaluation did not call PPO/ICM/discriminator updates.
- Static checkpoints exist for H0, H1_fixed, H1_annealed, H2, H3 and H4_none.
- No source or hyperparameter was changed during this audit.

Remaining integrity issues:

- H4_dynamic had no dedicated checkpoint or post-switch evaluation.
- H0 reward and loss diagnostic fields are sparse in existing outputs.
- H4_dynamic's short step count is implementation-real but not an adaptation
  study.
- `smoke_results.csv` labels H4_dynamic `passed`; this can be interpreted too
  strongly and should be relabeled `executed-no-dynamic-evidence`.

## Confirmed implementation bugs

1. Intrinsic/extrinsic ratio reporting is unstable for zero/near-zero external
   reward.
2. H4_dynamic does not create a checkpoint or report old/new layout retention
   and success.
3. H4_dynamic's "passed" status does not distinguish execution from adaptation
   evidence.
4. H0 reward/loss diagnostics are missing from the integrated reward CSV.

## Weak preliminary results, not bugs

- H1/H2/H3 5k validation values.
- H1 fixed versus annealed at 5k.
- H3 skill balance.
- H4_dynamic no detector fire.
- ICM/DIAYN reward magnitudes in sparse short runs.

## Smallest fix set before controlled experiments

1. Replace the ratio denominator with a stable aggregate such as
   `mean_abs_beta_scaled_icm / (mean_abs_external + eps)` and log both
   numerator/denominator. Avoid multiplying a ratio by a near-zero external mean.
2. Give H4_dynamic a declared 5000-step short protocol: pre-switch segment,
   switch layout, post-switch segment, checkpoint, old/new success and detector
   event fields.
3. Save an H4_dynamic checkpoint and runtime state.
4. Export R0 policy loss, value loss, approximate KL and episode length into
   the integrated reward CSV.
5. Add H4 synthetic/fire-and-EWC/replay tests and a dynamic-layout smoke assertion
   for detector state, EWC terms and replay activation.

No 500k run is recommended until fixes 1-3 are implemented.

## Runtime warning investigation

The NumPy empty-slice warnings observed during H2 seed 0 are diagnostic-only.

**Exact source**

- File: `full_context_ablation_v2.py`
- Function: `_evaluate`
- Sequence: `layout_successes = []` is initialized for each validation layout,
  but no success value is appended when an episode completes.
- Line: the per-layout result calls
  `float(np.mean(layout_successes))` for each layout.
- Result: `layout_successes` remains empty, so NumPy emits
  `RuntimeWarning: Mean of empty slice` and `invalid value encountered in scalar
  divide`, producing `NaN` in `validation_per_layout_success`.

**Affected state**

- Aggregate validation success remains computed from the separate
  `successes` list in `_evaluate`.
- Training success, training return, ICM/reward, DIAYN, skill selection,
  competence, PPO losses and validation aggregate success are not calculated
  from `layout_successes`.
- Episode length and skill diagnostics use their own guarded buffers.
- The warning is isolated to the per-layout diagnostic JSON/CSV field.

**H2 seed 0 evidence**

The H2 seed 0 checkpoint shows finite aggregate validation success and finite
PPO/reward fields, while every entry in `validation_per_layout_success` is
`NaN`. The existing file is preserved unchanged.

**Required follow-up**

Append one episode success to `layout_successes` at every completed validation
episode and then recompute per-layout statistics in a future implementation
phase. Do not reinterpret the existing H2 seed 0 `NaN` per-layout values as
invalid training or reward results.
## Implementation status

The five minimal corrections have now been implemented in source and unit
tests:

1. The intrinsic/extrinsic ratio uses absolute aggregate reward magnitudes,
   with separate numerator and denominator fields.
2. A dedicated H4 dynamic protocol is implemented, with no static smoke call.
   It changes the layout, collects changed observations, evaluates old/new
   layouts and creates a checkpoint payload.
3. Old-layout and new-layout success/episode fields are available in that
   protocol.
4. R0 checkpoint rows include external reward, policy entropy, PPO losses,
   approximate KL and episode length.
5. Deterministic unit tests cover EWC-only, replay-only and EWC+replay activation.

H4 does not have demonstrated adaptation until the dynamic protocol is executed
experimentally and the old/new success results are observed. Option-boundary
completion is not treated as adaptation evidence.
