import unittest

import numpy as np
import torch
from unittest.mock import patch

from agent import Agent, Config, gae
from env import GridWorld, TRAIN_SEEDS, VALIDATION_SEEDS, unannounced_layout_stream
from diagnostic_stage35 import _layout_cadence_stream
from models import RecurrentActorCritic
from train import _evaluate, _training_layout_seeds, _training_phase_metrics
from full_context_ablation_v2 import _new_run


class Stage35Tests(unittest.TestCase):
    def test_default_plain_ppo_has_no_context_input(self):
        cfg = Config.from_preset("ppo")

        self.assertEqual(cfg.context_dim, 0)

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
                if set(info) != {"success", "truncated"}:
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

    def test_retention_and_adaptation_metrics_are_training_only(self):
        agent = Agent(
            Config.from_preset("ppo"),
            GridWorld().obs_dim,
            seed=15,
        )
        observed_splits = []

        def fake_episode(_agent, env, **_kwargs):
            observed_splits.append((env.split, env.layout_seed))
            return False, {tuple(env.pos)}, 1

        with patch("train.run_episode", side_effect=fake_episode), patch(
            "train.skill_table", return_value=np.zeros((1, 1, 2))
        ):
            metrics, _ = _evaluate(agent, seed=7, n_eps=1)

        expected_train = _training_layout_seeds(7)
        seen_train = [seed for split, seed in observed_splits if split == "train"]
        seen_validation = [
            seed for split, seed in observed_splits if split == "validation"
        ]
        self.assertEqual(seen_train, list(expected_train))
        self.assertEqual(set(seen_validation), set(VALIDATION_SEEDS))
        self.assertTrue(all(seed in TRAIN_SEEDS for seed in seen_train))
        self.assertIn("train_succ_A", metrics)
        self.assertIn("train_succ_B", metrics)
        self.assertIn("validation_success", metrics)

        phase = _training_phase_metrics(
            {"train_succ_A": 0.25, "train_succ_B": 0.75,
             "validation_success": 1.0},
            shifted=True,
        )
        self.assertEqual(phase["train_retention_success"], 0.25)
        self.assertEqual(phase["train_adaptation_success"], 0.75)
        self.assertNotEqual(
            phase["train_adaptation_success"], phase["validation_success"]
        )

    def test_time_limit_bootstraps_low_and_high_level_values(self):
        env = GridWorld(max_steps=1, seed=16)
        cfg = Config.from_preset(
            "hier", context_dim=0, n_skills=2, h_dim=8, n_steps=2,
            option_len=1, epochs=0,
        )
        agent = Agent(cfg, env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=16)
        batch, high_rollout, _ = agent.collect(
            env, stop_at_episode_end=True
        )

        self.assertEqual(batch["truncated"], [1.0, 1.0])
        self.assertEqual(batch["low_terminated"], [0.0, 0.0])
        self.assertTrue(all(value is not None for value in batch["bootstrap_v"]))
        self.assertEqual(high_rollout["terminated"], [False, False])
        self.assertEqual(high_rollout["episode_end"], [True, True])
        self.assertTrue(all(
            value is not None for value in high_rollout["bootstrap_v"]
        ))

        low_adv, low_returns = gae(
            np.asarray(batch["r"], dtype=np.float32),
            np.asarray(batch["v"], dtype=np.float32),
            np.asarray(batch["low_terminated"], dtype=np.float32),
            0.0,
            cfg.gamma,
            cfg.lam,
            bootstrap_values=batch["bootstrap_v"],
            episode_end=np.asarray(batch["low_done"], dtype=np.float32),
        )
        expected_low = (
            np.asarray(batch["r"], dtype=np.float32)
            + cfg.gamma * np.asarray(batch["bootstrap_v"], dtype=np.float32)
            - np.asarray(batch["v"], dtype=np.float32)
        )
        np.testing.assert_allclose(low_adv, expected_low, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            low_returns, low_adv + np.asarray(batch["v"], dtype=np.float32)
        )

        high_adv, high_returns = gae(
            np.zeros(2, dtype=np.float32),
            np.asarray(high_rollout["v"], dtype=np.float32),
            np.asarray(high_rollout["terminated"], dtype=np.float32),
            0.0,
            0.95,
            0.9,
            bootstrap_values=high_rollout["bootstrap_v"],
            episode_end=np.asarray(high_rollout["episode_end"], dtype=np.float32),
        )
        expected_high = (
            0.95 * np.asarray(high_rollout["bootstrap_v"], dtype=np.float32)
            - np.asarray(high_rollout["v"], dtype=np.float32)
        )
        np.testing.assert_allclose(high_adv, expected_high, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            high_returns,
            high_adv + np.asarray(high_rollout["v"], dtype=np.float32),
        )
        with patch.object(agent, "_update_low"), patch(
            "agent.gae", wraps=gae
        ) as gae_calls:
            agent.update(batch, high_rollout, {
                "succ": 0.0, "ret": 0.0, "n_eps": 2, "new_cells": 0.0,
            })
        self.assertEqual(len(gae_calls.call_args_list), 2)
        self.assertEqual(
            gae_calls.call_args_list[0].kwargs["bootstrap_values"],
            batch["bootstrap_v"],
        )
        self.assertEqual(
            gae_calls.call_args_list[1].kwargs["bootstrap_values"],
            high_rollout["bootstrap_v"],
        )

    def test_hierarchical_truncated_rollout_preserves_bootstrap_list(self):
        agent, _, stream, _ = _new_run("H2", 22)
        agent.cfg.n_steps = 64
        batch, high_rollout, stats = agent.collect(
            stream.policy_env,
            stop_at_limit=True,
        )
        self.assertEqual(len(batch["obs"]), 64)
        self.assertLessEqual(
            len(high_rollout["bootstrap_v"]),
            len(high_rollout["h"]) + 1,
        )
        self.assertTrue(all(
            value is None or np.isfinite(value)
            for value in high_rollout["bootstrap_v"]
        ))

    def test_rollout_statistics_include_success_count_entropy_and_raw_advantage_sd(self):
        env = GridWorld(max_steps=4, seed=17)
        agent = Agent(
            Config.from_preset(
                "ppo", n_steps=4, epochs=0, h_dim=8,
            ),
            env.obs_dim,
            env.N_ACTIONS,
            env.N_SCENARIOS,
            seed=17,
        )
        batch, high_rollout, stats = agent.collect(env)
        stats = agent.update(batch, high_rollout, stats)

        self.assertIn("successes", stats)
        self.assertGreaterEqual(stats["completed_episodes"], 1)
        self.assertGreaterEqual(stats["successes"], 0)
        self.assertGreaterEqual(stats["action_entropy"], 0.0)
        self.assertGreaterEqual(stats["advantage_std_pre_norm"], 0.0)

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

    def test_layout_cadence_switches_are_not_exposed_to_the_policy(self):
        for cadence in ("rollout", "episode"):
            base = GridWorld(max_steps=1, seed=0)
            env, state, begin_rollout = _layout_cadence_stream(
                base, (0, 1, 2), cadence
            )
            env.reset()
            env.step(0)
            self.assertFalse(hasattr(env, "layout_seed"))
            self.assertEqual(state["used_layouts"], [0])

            if cadence == "episode":
                env.reset()
                self.assertEqual(base.layout_seed, 1)
                env.step(0)
                self.assertEqual(state["used_layouts"], [0, 1])
            else:
                env.reset()
                self.assertEqual(base.layout_seed, 0)
                begin_rollout()
                self.assertEqual(base.layout_seed, 1)
                env.step(0)
                self.assertEqual(state["used_layouts"], [1])

    def test_recurrent_baseline_consumes_raw_observation_windows(self):
        policy = RecurrentActorCritic(obs_dim=52, hidden_dim=8, n_actions=4)
        sequences = torch.zeros((3, 16, 52))

        logits, values = policy(sequences)

        self.assertEqual(tuple(logits.shape), (3, 4))
        self.assertEqual(tuple(values.shape), (3,))


if __name__ == "__main__":
    unittest.main()
