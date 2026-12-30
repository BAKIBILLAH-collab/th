import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from full_component_ablation_v2 import _closest_checkpoint
from full_context_ablation_v2 import (
    _checkpoint_payload,
    _evaluate,
    _load_checkpoint,
    _new_run,
    _save_checkpoint,
    _write_csv,
)


class FullComponentAblationV2Tests(unittest.TestCase):
    def test_ewc_off_arm_keeps_full_hierarchy_but_disables_context_and_ewc(self):
        agent, _, _, _ = _new_run("full_no_ewc", 0)

        self.assertFalse(agent.cfg.use_context_input)
        self.assertEqual(agent.cfg.context_dim, 32)
        self.assertEqual(agent.cfg.continual, "none")
        self.assertTrue(agent.cfg.use_hier)
        self.assertTrue(agent.cfg.use_diayn)
        torch.testing.assert_close(
            agent.current_context(),
            torch.zeros(agent.cfg.context_dim),
            rtol=0,
            atol=0,
        )

    def test_flat_arm_evaluates_and_consolidates_ewc_without_high_policy(self):
        agent, env, stream, train_seeds = _new_run(
            "full_no_hierarchy_skills", 1
        )
        self.assertFalse(agent.cfg.use_hier)
        self.assertFalse(agent.cfg.use_diayn)
        self.assertFalse(agent.cfg.use_context_input)
        self.assertEqual(agent.cfg.continual, "ewc")
        self.assertIsNone(agent.high)
        self.assertIsNone(agent.disc)

        result = _evaluate(
            agent, episodes_per_layout=1, validation_seeds=(1000,)
        )
        self.assertEqual(result["validation_episodes"], 1)

        agent.cfg.n_steps = 64
        batch, high_rollout, stats = agent.collect(stream.policy_env)
        stats = agent.update(batch, high_rollout, stats)
        self.assertEqual(agent.total_steps, 64)

        obs = agent.T(np.stack([env.reset(), env.reset()]))
        ctx = torch.zeros((2, agent.cfg.context_dim))
        z = torch.zeros(2, dtype=torch.long)
        agent._consolidate(obs, z, ctx, None, n=1)
        self.assertEqual(len(agent.ewc), 1)
        self.assertTrue(all(not key.startswith("high.") for key in agent.ewc[0][0]))

        agent.start_episode(stream.policy_env.reset())
        payload = _checkpoint_payload(
            "full_no_hierarchy_skills", 1, 500_000, 100_000,
            agent, env, stream, train_seeds, None,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            _save_checkpoint(checkpoint, payload)
            restored, _, _, _, _ = _load_checkpoint(
                checkpoint, "full_no_hierarchy_skills", 1, 500_000, 100_000
            )
        self.assertFalse(restored.cfg.use_hier)
        self.assertFalse(restored.cfg.use_diayn)
        self.assertEqual(len(restored.ewc), 1)

    def test_reference_uses_nearest_checkpoint_to_500k(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_log = Path(directory) / "checkpoints.csv"
            _write_csv(checkpoint_log, [
                {"steps": 400_000, "validation_success": 0.1},
                {"steps": 500_006, "validation_success": 0.2},
                {"steps": 600_000, "validation_success": 0.3},
            ])
            row = _closest_checkpoint(checkpoint_log, 500_000)

        self.assertEqual(int(row["steps"]), 500_006)
        self.assertEqual(float(row["validation_success"]), 0.2)


if __name__ == "__main__":
    unittest.main()
