# Integrated Hybrid Architecture Report

## Backbone

H0 is the exact existing `RecurrentPPO` implementation from
`diagnostic_stage35.py`: a 16-observation GRU, hidden dimension 64, direct
policy/value heads, lr 5e-4, PPO epochs 4, minibatch 128.

H1-H4 use the same 16-observation recurrent backbone through
`R0RecurrentBackbone` in `models.py`. They do not use the R1
observation/action/reward/status windowed memory variant.

## Modules

- ICM: existing forward/inverse dynamics, with isolated feature representation
  as the primary H1-H4 condition. Shared representation remains available.
- DIAYN: existing discriminator and skill-conditioned actor.
- Hierarchy: existing high-level skill PPO plus low-level actor.
- Curriculum: competence EMA and absolute learning-progress preference
  blended into the high-level categorical distribution before sampling.
- Continual learning: existing change detector, EWC and replay switches.

## Reward

For hierarchical configurations:

`R_total = R_external + beta * R_ICM + diayn_coef * R_DIAYN`

ICM and DIAYN components are logged independently.

## Known limitations

- This is an implementation prototype, not proof of performance.
- H1-H4 smoke tests do not establish relative 500k performance.
- The H4 dynamic smoke exercises a layout switch, but not the full matched
  adaptation and retention protocol.
- TEST layouts remain unavailable for tuning and smoke validation.

## Architecture diagram

```mermaid
flowchart LR
  O[52-D observation] --> G[R0 recurrent GRU 16 steps]
  G --> P[Low-level PPO actor]
  G --> V[Critic]
  G --> I[ICM isolated feature]
  I --> IR[Intrinsic reward]
  P --> A[Actions]
  G --> D[DIAYN discriminator]
  D --> DR[Skill reward]
  G --> H[High-level PPO skill policy]
  LP[Competence progress] --> H
  IR --> R[Reward combination]
  DR --> R
  R --> P
  CD[Change detector] --> EWC[EWC]
  CD --> Replay[Experience replay]
```
