# Controlled H0-H3 Launch Audit

## Verdict

**SAFE TO LAUNCH STATIC H0-H3**

The implementation baseline is commit `41f168620a77430c9c1335294e38bc7eee6b678d`
and the branch is `hybrid-recurrent-ppo`. Unit preflight passed 65 tests.

## H0 parity

H0 uses the existing standalone `RecurrentPPO` implementation. A direct unit
test verifies matching GRU and direct policy/value initialization tensors and
matching logits/value output for an identical zero sequence.

R0 and H0 use:

- hidden dimension 64
- 16-observation window
- direct policy/value heads
- lr 5e-4
- PPO epochs 4
- minibatch 128
- gamma 0.99
- lambda 0.95
- clip 0.2
- entropy coefficient 0.01

## Static arm controls

- H0: standalone `RecurrentPPO`
- H1: R0 backbone plus isolated annealed ICM
- H2: R0 backbone plus annealed ICM, DIAYN and hierarchy
- H3: H2 plus competence-progress selection

All static arms use:

- 500k environment steps
- seeds 0, 1 and 2
- 100k checkpoints
- V2 TRAIN/VALIDATION pools
- 100 VALIDATION episodes per checkpoint
- no TEST layouts
- no EWC or replay

H2 and H3 explicitly disable count novelty. H1-H3 use the R0-compatible
16-observation recurrent backbone. H2/H3 ICM anneals from beta 0.01 to zero
over 500k.

## Remaining limitations

- H4 is excluded from the static launch.
- The H4 dynamic protocol remains a separate experiment.
- Three seeds are an initial screening run, not a definitive statistical study.
- Controlled evaluation plots and report are generated after completed runs.
