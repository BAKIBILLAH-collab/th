import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from full_context_ablation_v2 import (
    _checkpoint_payload,
    _evaluate,
    _load_checkpoint,
    _new_run,
    _save_checkpoint,
)


class FullContextAblationV2Tests(unittest.TestCase):
    def test_hierarchical_rollout_can_stop_at_exact_limit(self):
        agent, _, stream, _ = _new_run("H2", 0)
        agent.cfg.n_steps = 64
        batch, _, _ = agent.collect(
            stream.policy_env,
            stop_at_limit=True,
        )
        self.assertEqual(len(batch["obs"]), 64)

    def test_arms_share_initial_parameters_and_training_layout_order(self):
        on_agent, on_env, _, on_seeds = _new_run("context_on", 0)
        off_agent, off_env, _, off_seeds = _new_run("context_off", 0)

        self.assertEqual(on_seeds, off_seeds)
        self.assertEqual(on_env.layout_seed, off_env.layout_seed)
        for name in ("enc", "ac", "high", "icm", "disc", "ctrl", "env_context"):
            on_state = getattr(on_agent, name).state_dict()
            off_state = getattr(off_agent, name).state_dict()
            for key in on_state:
                torch.testing.assert_close(
                    on_state[key], off_state[key], rtol=0, atol=0
                )
        torch.testing.assert_close(
            off_agent.current_context(),
            torch.zeros(off_agent.cfg.context_dim),
            rtol=0,
            atol=0,
        )

    def test_validation_restores_training_random_streams(self):
        agent, _, _, _ = _new_run("context_on", 2)
        python_rng = random.getstate()
        numpy_rng = np.random.get_state()
        torch_rng = torch.get_rng_state().clone()
        agent_rng = agent.rng.get_state()

        result = _evaluate(agent, episodes_per_layout=1, validation_seeds=(1000,))

        self.assertEqual(result["validation_episodes"], 1)
        self.assertEqual(random.getstate(), python_rng)
        restored_numpy = np.random.get_state()
        self.assertEqual(restored_numpy[0], numpy_rng[0])
        np.testing.assert_array_equal(restored_numpy[1], numpy_rng[1])
        self.assertEqual(restored_numpy[2:], numpy_rng[2:])
        torch.testing.assert_close(torch.get_rng_state(), torch_rng, rtol=0, atol=0)
        self.assertEqual(agent.rng.get_state()[0], agent_rng[0])
        np.testing.assert_array_equal(agent.rng.get_state()[1], agent_rng[1])

    def test_context_off_checkpoint_restores_agent_and_layout_stream(self):
        method, seed, budget, interval = "context_off", 1, 10_000, 5_000
        agent, env, stream, train_seeds = _new_run(method, seed)
        agent.start_episode(stream.policy_env.reset())
        payload = _checkpoint_payload(
            method, seed, budget, interval, agent, env, stream, train_seeds, None
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            _save_checkpoint(checkpoint, payload)
            restored_agent, restored_env, restored_stream, restored_seeds, _ = (
                _load_checkpoint(checkpoint, method, seed, budget, interval)
            )

        self.assertFalse(restored_agent.cfg.use_context_input)
        self.assertEqual(restored_agent.total_steps, agent.total_steps)
        self.assertEqual(restored_env.layout_seed, env.layout_seed)
        self.assertEqual(restored_stream._index, stream._index)
        self.assertEqual(restored_seeds, train_seeds)


if __name__ == "__main__":
    unittest.main()
