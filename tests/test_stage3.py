import unittest

import numpy as np
import torch
from torch.distributions import Categorical

from agent import Agent, Config
from context_analysis import (
    detection_metrics,
    linear_probe_accuracy,
    probe_chance_level,
)
from env import GridWorld
from models import ChangeDetector


class Stage3Tests(unittest.TestCase):
    def test_detector_fires_promptly_on_synthetic_switch_and_cools_down(self):
        detector = ChangeDetector(
            min_history=10, z_threshold=3.0, return_drop=0.2,
            cooldown=5, persistent_steps=3,
        )
        for _ in range(20):
            self.assertFalse(detector.update(0.1, 1.0))

        fired_at = None
        for offset in range(1, 6):
            if detector.update(1.0, 0.0):
                fired_at = offset
                break

        self.assertIsNotNone(fired_at)
        self.assertLessEqual(fired_at, 3)
        self.assertEqual(len(detector.fire_steps), 1)
        self.assertFalse(detector.update(1.0, 0.0))

    def test_stable_detector_trace_has_no_false_positives(self):
        detector = ChangeDetector(min_history=10, cooldown=5)
        for _ in range(100):
            detector.update(0.1, 1.0)

        self.assertEqual(detector.fire_steps, [])
        metrics = detection_metrics(detector.fire_steps, None, stable_steps=100)
        self.assertEqual(metrics["false_positive_rate"], 0.0)
        self.assertIsNone(metrics["detection_delay"])

    def test_detection_metrics_report_delay_and_stable_false_positive_rate(self):
        metrics = detection_metrics([3, 12], switch_step=10, stable_steps=10)

        self.assertEqual(metrics["detection_delay"], 2)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["false_positive_rate"], 0.1)

    def test_ewc_terms_are_capped(self):
        env = GridWorld()
        agent = Agent(
            Config.from_preset("hier", n_skills=2, h_dim=8, epochs=0),
            env.obs_dim,
            env.N_ACTIONS,
            env.N_SCENARIOS,
            seed=4,
        )
        observations = agent.T(np.stack([env.reset(), env.reset()]))
        contexts = torch.zeros((2, agent.cfg.context_dim))
        skills = agent.T([0, 1], torch.long)
        with torch.no_grad():
            high_states = torch.cat([agent.enc(observations), contexts], -1)

        for _ in range(agent.ewc_max_terms + 2):
            agent._consolidate(
                observations, skills, contexts, high_states, n=2
            )

        self.assertEqual(len(agent.ewc), agent.ewc_max_terms)

    def test_probe_chance_uses_number_of_distinct_layouts(self):
        n_layouts, chance = probe_chance_level([1000, 1000, 1001, 1002, 1002])

        self.assertEqual(n_layouts, 3)
        self.assertEqual(chance, 1.0 / 3)

    def test_linear_probe_balances_layout_samples(self):
        train_labels = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2])
        test_labels = np.array([0, 0, 0, 1, 2, 2])
        train_contexts = np.stack([train_labels, train_labels], axis=1).astype(np.float32)
        test_contexts = np.stack([test_labels, test_labels], axis=1).astype(np.float32)

        result = linear_probe_accuracy(
            train_contexts, train_labels, test_contexts, test_labels, epochs=2,
        )

        self.assertEqual(result["n_layouts"], 3)
        self.assertEqual(result["chance_level"], 1.0 / 3)
        self.assertEqual(result["train_samples_per_layout"], 2)
        self.assertEqual(result["test_samples_per_layout"], 1)

    def test_context_encoder_trains_from_next_observation_prediction(self):
        env = GridWorld(max_steps=4)
        agent = Agent(
            Config.from_preset(
                "ppo", context_dim=32, n_steps=2, epochs=1, minibatch=2, h_dim=8
            ),
            env.obs_dim,
            env.N_ACTIONS,
            env.N_SCENARIOS,
            seed=2,
        )
        before = [p.detach().clone() for p in agent.env_context.parameters()]
        classifier_before = [p.detach().clone() for p in agent.clf.parameters()]
        batch, rollout, stats = agent.collect(env)
        stats = agent.update(batch, rollout, stats)

        self.assertGreater(stats["context_loss"], 0.0)
        self.assertTrue(any(
            not torch.equal(old, new)
            for old, new in zip(before, agent.env_context.parameters())
        ))
        for old, new in zip(classifier_before, agent.clf.parameters()):
            torch.testing.assert_close(new, old, rtol=0, atol=0)

    def test_agent_collection_does_not_read_layout_id(self):
        class NoLayoutIdGridWorld(GridWorld):
            @property
            def layout_id(self):
                raise AssertionError("Agent attempted to read layout_id")

        env = NoLayoutIdGridWorld(max_steps=4)
        agent = Agent(
            Config.from_preset("ppo", n_steps=2, epochs=0),
            env.obs_dim,
            env.N_ACTIONS,
            env.N_SCENARIOS,
            seed=1,
        )

        batch, _, _ = agent.collect(env)

        self.assertEqual(len(batch["obs"]), 2)

    def test_policy_update_does_not_train_context_encoder(self):
        env = GridWorld()
        cfg = Config.from_preset(
            "ppo", context_dim=32, h_dim=8, epochs=1, minibatch=2
        )
        agent = Agent(cfg, env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=5)
        observations = agent.T(np.stack([env.reset(), env.reset()]))
        actions = agent.T([0, 1], torch.long)
        skills = agent.T([0, 0], torch.long)
        one_hot = torch.nn.functional.one_hot(skills, agent.K).float()
        contexts = torch.zeros((2, cfg.context_dim))

        with torch.no_grad():
            policy_state = torch.cat([agent.enc(observations), contexts], -1)
            old_logp = Categorical(logits=agent.ac(policy_state, one_hot)[0]).log_prob(actions.long())
        context_before = [p.detach().clone() for p in agent.env_context.parameters()]

        agent._update_low(
            observations, observations, contexts, actions, skills,
            one_hot, old_logp, agent.T([-1.0, 1.0]), agent.T([0.0, 0.0]),
            torch.zeros((2, 4)),
        )

        for before, after in zip(context_before, agent.env_context.parameters()):
            torch.testing.assert_close(after, before, rtol=0, atol=0)

    def test_context_input_ablation_preserves_full_model_initialization(self):
        env = GridWorld()
        common = {
            "context_dim": 32,
            "h_dim": 16,
            "n_skills": 3,
        }
        torch.manual_seed(31)
        context_on = Agent(
            Config.from_preset("full", **common, use_context_input=True),
            env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=31,
        )
        torch.manual_seed(31)
        context_off = Agent(
            Config.from_preset("full", **common, use_context_input=False),
            env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=31,
        )

        self.assertIsNotNone(context_off.env_context)
        self.assertEqual(context_off.current_context().shape, (32,))
        torch.testing.assert_close(
            context_off.current_context(), torch.zeros(32), rtol=0, atol=0
        )
        for name in ("enc", "ac", "high", "icm", "disc", "ctrl", "env_context"):
            on_state = getattr(context_on, name).state_dict()
            off_state = getattr(context_off, name).state_dict()
            self.assertEqual(on_state.keys(), off_state.keys())
            for key in on_state:
                torch.testing.assert_close(
                    on_state[key], off_state[key], rtol=0, atol=0,
                    msg=f"{name}.{key} differs at initialization",
                )


if __name__ == "__main__":
    unittest.main()
