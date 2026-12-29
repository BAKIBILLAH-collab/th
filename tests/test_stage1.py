import unittest

import numpy as np
import torch
from torch.distributions import Categorical

from agent import Agent, Config
from env import GridWorld
from train import evaluate


def make_agent(variant="hier", **overrides):
    env = GridWorld()
    cfg = Config.from_preset(variant, **overrides)
    agent = Agent(cfg, env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=7)
    return agent, env


class Stage1Tests(unittest.TestCase):
    def test_evaluation_restores_agent_and_torch_rng_streams(self):
        agent, _ = make_agent("ppo", epochs=0)
        agent_rng_before = agent.rng.get_state()
        torch_rng_before = torch.get_rng_state().clone()

        evaluate(agent, seed=19, n_eps=1)

        agent_rng_after = agent.rng.get_state()
        self.assertEqual(agent_rng_before[0], agent_rng_after[0])
        np.testing.assert_array_equal(agent_rng_before[1], agent_rng_after[1])
        self.assertEqual(agent_rng_before[2:], agent_rng_after[2:])
        self.assertTrue(torch.equal(torch_rng_before, torch.get_rng_state()))

    def test_ewc_penalty_is_requested_for_low_and_high_updates(self):
        agent, env = make_agent("hier", n_skills=2, h_dim=8, epochs=1, minibatch=2)
        calls = []
        agent._ewc_penalty = lambda modules: calls.append(tuple(modules)) or 0.0
        obs = agent.T(np.stack([env.reset(), env.reset()]))
        nobs = obs.clone()
        actions = agent.T([0, 1], torch.long)
        skills = agent.T([0, 1], torch.long)
        skill_one_hot = torch.nn.functional.one_hot(skills, agent.K).float()
        contexts = torch.zeros((2, agent.cfg.context_dim))
        with torch.no_grad():
            policy_state = torch.cat([agent.enc(obs), contexts], -1)
            logits, _ = agent.ac(policy_state, skill_one_hot)
            old_logp = Categorical(logits=logits).log_prob(actions)
            high_states = torch.cat([agent.enc(obs), contexts], -1).detach()
            high_logits, high_values = agent.high(high_states)
            high_logp = Categorical(logits=high_logits).log_prob(skills)

        agent._update_low(
            obs, nobs, contexts, actions, skills, skill_one_hot, old_logp,
            agent.T([-1.0, 1.0]), agent.T([0.0, 0.0]),
            torch.zeros((2, 4)),
        )
        high_rollout = {
            "obs": list(obs.numpy()),
            "h": list(high_states),
            "z": [0, 1],
            "logp": high_logp.tolist(),
            "v": high_values.tolist(),
            "terminated": [False, False],
            "episode_end": [False, False],
            "bootstrap_v": [None, None],
        }
        agent._update_high(
            {"opt": [0, 1]}, high_rollout, np.array([1.0, 0.0]),
            np.zeros(2, np.float32), 0.0,
        )

        self.assertIn(("enc", "ac"), calls)
        self.assertIn(("high",), calls)

    def test_high_level_update_uses_rollout_snapshots(self):
        agent, env = make_agent(
            "hier", n_skills=2, h_dim=8, n_steps=2, option_len=1,
            epochs=1, minibatch=2,
        )
        batch, rollout, stats = agent.collect(env)
        self.assertGreaterEqual(len(rollout["h"]), 2)
        self.assertIsInstance(rollout["last_v"], float)

        saved_states = torch.stack(rollout["h"]).clone()
        z = agent.T(rollout["z"], torch.long)
        old_logp = agent.T(rollout["logp"])
        with torch.no_grad():
            logits, _ = agent.high(saved_states)
            ratios = (Categorical(logits=logits).log_prob(z) - old_logp).exp()
        torch.testing.assert_close(ratios, torch.ones_like(ratios), atol=1e-6, rtol=0)

        with torch.no_grad():
            next(agent.enc.parameters()).add_(0.25)
        seen_inputs = []
        hook = agent.high.register_forward_pre_hook(
            lambda _module, args: seen_inputs.append(args[0].detach().clone())
        )
        try:
            agent._update_high(
                batch, rollout, np.asarray(batch["r"], np.float32),
                np.zeros(len(batch["r"]), np.float32),
                rollout["last_v"],
            )
        finally:
            hook.remove()
        self.assertTrue(seen_inputs)
        for state in seen_inputs[0]:
            self.assertTrue(any(torch.equal(state, saved) for saved in saved_states))

        captured_bootstrap = []
        rollout["last_v"] = 123.5
        agent._update_low = lambda *args: None
        agent._update_high = lambda *args: captured_bootstrap.append(args[-1])
        agent.update(batch, rollout, dict(stats))
        self.assertEqual(captured_bootstrap, [123.5])

    def test_hierarchical_low_level_reward_composition(self):
        agent, _ = make_agent("hier", n_skills=2)
        agent.beta = 0.3
        agent.cfg.diayn_coef = 0.2
        ext = np.array([1.0, 0.0], dtype=np.float32)
        intrinsic = np.array([2.0, 4.0], dtype=np.float32)
        diversity = np.array([0.5, -0.5], dtype=np.float32)

        actual = agent._compose_low_reward(ext, intrinsic, diversity)

        np.testing.assert_allclose(actual, ext + 0.3 * intrinsic + 0.2 * diversity)

    def test_count_novelty_is_normalized_before_beta_scaling(self):
        agent, env = make_agent(
            "full", use_icm=False, use_diayn=False, use_hier=False,
            adaptive=False, use_count_novelty=True, epochs=0, h_dim=8,
        )
        agent.obs = env.reset()
        agent.beta = 0.25
        observations = np.stack([agent.obs, agent.obs, agent.obs])
        count_bonus = np.array([1.0, 0.5, 0.25], dtype=np.float32)
        batch = {
            "obs": observations,
            "nobs": observations,
            "z": [0, 0, 0],
            "a": [0, 1, 2],
            "logp": [0.0, 0.0, 0.0],
            "v": [0.0, 0.0, 0.0],
            "r": [0.0, 0.0, 0.0],
            "done": [0.0, 0.0, 0.0],
            "low_done": [0.0, 0.0, 0.0],
            "spos": [np.zeros(2), np.zeros(2), np.zeros(2)],
            "opt": [0, 0, 0],
            "count_novelty": count_bonus,
            "ctx": np.zeros((3, agent.cfg.context_dim), dtype=np.float32),
            "ctx_pairs": np.zeros(
                (3, 16, env.obs_dim + env.N_ACTIONS), dtype=np.float32
            ),
        }
        captured = []
        captured_rewards = []
        compose = agent._compose_low_reward

        def capture_intrinsic(ext, intrinsic, diversity):
            captured.append(intrinsic.copy())
            reward = compose(ext, intrinsic, diversity)
            captured_rewards.append(reward.copy())
            return reward

        agent._compose_low_reward = capture_intrinsic
        agent.update(
            batch, {"obs": [], "h": []},
            {"succ": 0.0, "ret": 0.0, "n_eps": 0, "new_cells": 0.0},
        )

        expected = agent.cfg.count_novelty_coef * count_bonus / (count_bonus.std() + 1e-6)
        np.testing.assert_allclose(captured[0], expected, rtol=1e-6)
        np.testing.assert_allclose(captured_rewards[0], agent.beta * expected, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
