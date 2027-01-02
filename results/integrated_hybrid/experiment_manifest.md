# Integrated Hybrid Experiment Manifest

| Arm | ICM | DIAYN | Hierarchy | Curriculum | Continual |
|---|---|---|---|---|---|
| H0 | off | off | off | off | none |
| H1 fixed | fixed beta 0.01 | off | off | off | none |
| H1 annealed | beta 0.01 to 0 over 500k | off | off | off | none |
| H2 | fixed beta 0.01 | on | on | off | none |
| H3 | fixed beta 0.01 | on | on | on | none |
| H4 | fixed beta 0.01 | on | on | on | EWC/replay independently configurable |

Static screening: 500k steps, seeds 0-2, 100k checkpoints, 50 V2
VALIDATION layouts, 100 episodes per checkpoint.

No 500k runs were started in this implementation task. No TEST layouts were
used or inspected.
