import unittest

import numpy as np
import torch

from agent import Agent, Config
from env import GridWorld, unannounced_layout_stream
from models import RecurrentActorCritic


class Stage35Tests(unittest.TestCase):
    def test_plain_ppo_has_no_context_encoder_and_round_trips_checkpoint(self):
        env = GridWorld(max_steps=4)
        cfg = Config.from_preset(
            "ppo", context_dim=0, n_steps=2, epochs=0, h_dim=8,
        )
        agent = Agent(cfg, env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=12)

        self.assertIsNone(agent.env_context)
        self.assertIsNone(agent.opt_context)
        self.assertIsNone(agent.icm)
        self.assertIsNone(agent.disc)
        self.assertIsNone(agent.high)
        self.assertIsNone(agent.ctrl)
        self.assertEqual(agent.ewc, [])
        self.assertIsNone(agent.replay)
        state = agent.state_dict()
        self.assertNotIn("env_context", state)
        self.assertNotIn("icm", state)
        self.assertNotIn("high", state)

        clone = Agent(cfg, env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=13)
        clone.load_state_dict(state)

    def test_training_agent_only_gets_observation_reward_and_done_metadata(self):
        class RestrictedEnvironment:
            def __init__(self):
                self.inner = GridWorld(max_steps=4)

            def reset(self):
                return self.inner.reset()

            def step(self, action):
                observation, reward, done, info = self.inner.step(action)
                if set(info) != {"success"}:
                    raise AssertionError(f"Unexpected training metadata: {info}")
                return observation, reward, done, info

            def __getattr__(self, name):
                if name in {"grid", "goal", "layout_seed", "global_visits", "scenario", "layout_id"}:
                    raise AssertionError(f"Agent attempted privileged access: {name}")
                raise AttributeError(name)

        env = RestrictedEnvironment()
        agent = Agent(
            Config.from_preset("ppo", context_dim=0, n_steps=2, epochs=0, h_dim=8),
            env.inner.obs_dim,
            env.inner.N_ACTIONS,
            env.inner.N_SCENARIOS,
            seed=14,
        )

        batch, _, _ = agent.collect(env)

        self.assertEqual(len(batch["obs"]), 2)

    def test_layout_switch_is_hidden_behind_natural_environment_reset(self):
        base = GridWorld(max_steps=2)
        env, scoring_state = unannounced_layout_stream(
            base, next_seed=100, switch_after=2
        )
        env.reset()
        self.assertFalse(env.step(2)[2])
        self.assertTrue(env.step(2)[2])
        self.assertIsNone(scoring_state["actual_switch_step"])
        self.assertFalse(hasattr(env, "actual_switch_step"))

        observation = env.reset()

        self.assertEqual(scoring_state["actual_switch_step"], 2)
        self.assertEqual(observation.shape, (52,))

    def test_recurrent_baseline_consumes_raw_observation_windows(self):
        policy = RecurrentActorCritic(obs_dim=52, hidden_dim=8, n_actions=4)
        sequences = torch.zeros((3, 16, 52))

        logits, values = policy(sequences)

        self.assertEqual(tuple(logits.shape), (3, 4))
        self.assertEqual(tuple(values.shape), (3,))


if __name__ == "__main__":
    unittest.main()
