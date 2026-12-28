import unittest

import numpy as np
import torch
from torch.distributions import Categorical

from agent import Agent, Config
from env import (
    TEST_SEEDS,
    TRAIN_SEEDS,
    VALIDATION_SEEDS,
    GridWorld,
    make_layout,
    shortest_path_len,
)


class ProceduralBenchmarkTests(unittest.TestCase):
    def test_layout_pools_are_disjoint_and_have_declared_sizes(self):
        pools = [set(TRAIN_SEEDS), set(VALIDATION_SEEDS), set(TEST_SEEDS)]
        self.assertEqual([len(pool) for pool in pools], [200, 50, 100])
        self.assertFalse(pools[0] & pools[1])
        self.assertFalse(pools[0] & pools[2])
        self.assertFalse(pools[1] & pools[2])

    def test_seeded_layout_is_reproducible_and_meets_path_constraint(self):
        params = dict(size=12, n_obstacles=22, min_path_len=14)
        grid, goal = make_layout(37, **params)
        grid_again, goal_again = make_layout(37, **params)

        np.testing.assert_array_equal(grid, grid_again)
        self.assertEqual(goal, goal_again)
        self.assertEqual(int(grid.sum()), params["n_obstacles"])
        self.assertGreaterEqual(
            shortest_path_len(grid, (1, (params["size"] - 1) // 2), goal),
            params["min_path_len"],
        )

    def test_observation_has_only_52_position_and_local_map_values(self):
        env = GridWorld(seed=1000, split="validation")
        obs = env.reset()

        self.assertEqual(env.obs_dim, 52)
        self.assertEqual(obs.shape, (52,))
        self.assertFalse(hasattr(env, "layout_id"))
        np.testing.assert_array_equal(
            obs,
            np.concatenate([
                env.pos / (env.size - 1),
                env._patch(env.grid, 1).flatten(),
                np.minimum(env._patch(env.visit, 0), 5).flatten() / 5.0,
            ]).astype(np.float32),
        )

    def test_layout_switch_cannot_cross_declared_split(self):
        env = GridWorld(seed=0, split="train")

        with self.assertRaises(ValueError):
            env.set_layout(1000)

    def test_plain_ppo_does_not_train_the_scenario_classifier(self):
        env = GridWorld()
        cfg = Config.from_preset("ppo", h_dim=8, epochs=1, minibatch=2)
        agent = Agent(cfg, env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=3)
        obs = agent.T(np.stack([env.reset(), env.reset()]))
        actions = agent.T([0, 1], torch.long)
        skills = agent.T([0, 0], torch.long)
        one_hot = torch.nn.functional.one_hot(skills, agent.K).float()
        contexts = torch.zeros((2, cfg.context_dim))
        with torch.no_grad():
            policy_state = torch.cat([agent.enc(obs), contexts], -1)
            logits, _ = agent.ac(policy_state, one_hot)
            old_logp = Categorical(logits=logits).log_prob(actions)
        classifier_before = [parameter.detach().clone() for parameter in agent.clf.parameters()]

        agent._update_low(
            obs, obs, contexts, actions, skills, one_hot, old_logp,
            agent.T([-1.0, 1.0]), agent.T([0.0, 0.0]),
            torch.zeros((2, 4)),
        )

        for before, after in zip(classifier_before, agent.clf.parameters()):
            torch.testing.assert_close(after, before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
