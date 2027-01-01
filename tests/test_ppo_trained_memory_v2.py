import unittest

import numpy as np
import torch

from agent import Agent, Config
from env import GridWorldV2
from diagnostic_stage35 import RecurrentPPO, _set_seed
from full_context_ablation_v2 import _episode_seeds, _evaluate, _new_run
from models import RL2Memory
from recurrent_memory_ablation_v2 import _reference_scores


class OneStepEnvironment:
    def __init__(self, obs_dim):
        self.obs_dim = obs_dim
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1
        return np.full(self.obs_dim, self.reset_count / 10, dtype=np.float32)

    def step(self, action):
        next_obs = np.full(self.obs_dim, 0.9, dtype=np.float32)
        return next_obs, 0.0, True, {"success": 0.0, "truncated": False}


class PPOTrainedMemoryV2Tests(unittest.TestCase):
    def test_memory_policy_matches_recurrent_ppo_architecture_and_init(self):
        agent, env, _, _ = _new_run("memory_ppo", 0)
        _set_seed(0)
        baseline = RecurrentPPO(env.obs_dim, env.N_ACTIONS, 0)

        self.assertTrue(agent.cfg.use_ppo_memory)
        self.assertFalse(agent.cfg.use_icm)
        self.assertFalse(agent.cfg.use_diayn)
        self.assertFalse(agent.cfg.use_hier)
        self.assertFalse(agent.cfg.adaptive)
        self.assertEqual(agent.cfg.context_dim, 0)
        for key, value in baseline.model.gru.state_dict().items():
            torch.testing.assert_close(
                agent.enc.gru.state_dict()[key], value, rtol=0, atol=0
            )
        for key, value in baseline.model.pi.state_dict().items():
            torch.testing.assert_close(
                agent.ac.pi.state_dict()[key], value, rtol=0, atol=0
            )
        for key, value in baseline.model.v.state_dict().items():
            torch.testing.assert_close(
                agent.ac.v.state_dict()[key], value, rtol=0, atol=0
            )

        sequence = np.zeros((16, env.obs_dim), dtype=np.float32)
        sequence[-1] = env.reset()
        with torch.no_grad():
            baseline_logits, baseline_value = baseline.model(
                torch.as_tensor(sequence).unsqueeze(0)
            )
            encoded = agent._encode_observations(
                agent.T(sequence[-1]), sequence
            )
            agent_logits, agent_value = agent.ac(encoded, agent.zoh(0))
        torch.testing.assert_close(agent_logits, baseline_logits[0], rtol=0, atol=0)
        torch.testing.assert_close(agent_value, baseline_value[0], rtol=0, atol=0)

    def test_ppo_update_propagates_gradients_into_memory_gru(self):
        agent, _, stream, _ = _new_run("memory_ppo", 1)
        agent.cfg.n_steps = 64
        batch, high_rollout, stats = agent.collect(stream.policy_env)
        agent.update(batch, high_rollout, stats)

        gradient = agent.enc.gru.weight_ih_l0.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_episode_boundary_clears_recurrent_history(self):
        agent, _, _, _ = _new_run("memory_ppo", 2)
        agent.cfg.n_steps = 2
        batch, _, _ = agent.collect(
            OneStepEnvironment(agent.obs_dim), stop_at_limit=True
        )
        sequences = np.asarray(batch["memory_seq"])

        np.testing.assert_array_equal(
            sequences[1, :-1], np.zeros((15, agent.obs_dim), np.float32)
        )
        np.testing.assert_array_equal(
            sequences[1, -1],
            np.full(agent.obs_dim, 0.2, dtype=np.float32),
        )
        self.assertEqual(len(agent.memory_history), 0)

    def test_memory_can_be_combined_with_full_model_components(self):
        _set_seed(3)
        train_seeds = _episode_seeds(3)
        env = GridWorldV2(seed=train_seeds[0], split="train")
        config = Config.from_preset(
            "full", use_ppo_memory=True, n_steps=64, epochs=1, minibatch=32
        )
        agent = Agent(config, env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=3)
        batch, high_rollout, stats = agent.collect(env)
        agent.update(batch, high_rollout, stats)

        self.assertTrue(agent.cfg.use_icm)
        self.assertTrue(agent.cfg.use_diayn)
        self.assertTrue(agent.cfg.use_hier)
        self.assertTrue(agent.cfg.adaptive)
        self.assertTrue(agent.cfg.use_ppo_memory)
        agent._consolidate(
            agent.T(np.asarray(batch["obs"])),
            agent.T(batch["z"], torch.long),
            agent.T(np.asarray(batch["ctx"])),
            None,
            n=1,
            memory_sequences=agent.T(np.asarray(batch["memory_seq"])),
        )
        self.assertEqual(len(agent.ewc), 1)

    def test_rl2_memory_receives_action_reward_and_status(self):
        agent, env, _, _ = _new_run("memory_ppo", 4)
        agent.cfg.use_rl2_memory = True
        agent.enc = RL2Memory(
            env.obs_dim, env.N_ACTIONS,
            h_dim=agent.cfg.h_dim,
            window=agent.cfg.memory_window,
        )
        agent.start_episode(env.reset())
        agent.previous_action = 2
        agent.previous_reward = -0.25
        agent.previous_status = 1.0
        sequence = agent._rl2_window(env.reset())

        self.assertEqual(sequence.shape, (16, env.obs_dim + env.N_ACTIONS + 2))
        self.assertEqual(sequence[-1, env.obs_dim + 2], 1.0)
        self.assertEqual(sequence[-1, env.obs_dim + env.N_ACTIONS], -0.25)
        self.assertEqual(sequence[-1, env.obs_dim + env.N_ACTIONS + 1], 1.0)

    def test_rl2_update_propagates_gradients_and_resets_history(self):
        agent, _, stream, _ = _new_run("memory_ppo", 5)
        agent.cfg.use_rl2_memory = True
        agent.enc = RL2Memory(
            agent.obs_dim, agent.nA,
            h_dim=agent.cfg.h_dim,
            window=agent.cfg.memory_window,
        )
        agent.cfg.n_steps = 64
        batch, high_rollout, stats = agent.collect(stream.policy_env)
        agent.update(batch, high_rollout, stats)

        gradient = agent.enc.gru.weight_ih_l0.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0.0)
        self.assertLessEqual(len(agent.rl2_history), 15)

    def test_rl2_runner_arm_is_context_free_and_validation_safe(self):
        agent, _, _, _ = _new_run("rl2_memory_ppo", 8)
        self.assertTrue(agent.cfg.use_rl2_memory)
        self.assertFalse(agent.cfg.use_context_input)
        self.assertEqual(agent.cfg.context_dim, 0)
        result = _evaluate(
            agent, episodes_per_layout=1, validation_seeds=(1000,)
        )
        self.assertEqual(result["validation_episodes"], 1)

    def test_fixed_and_annealed_curiosity_betas_are_configurable(self):
        agent, env, _, _ = _new_run("memory_ppo", 6)
        agent.cfg.use_icm = True
        agent.cfg.adaptive = False
        agent.cfg.beta_fixed = 0.01
        agent.cfg.beta_floor = 0.0
        agent.cfg.curiosity_schedule = "fixed"
        agent.total_steps = 500_000
        agent._update_curiosity_schedule()
        self.assertAlmostEqual(agent.beta, 0.01)

        agent.cfg.curiosity_schedule = "linear_anneal"
        agent.cfg.curiosity_anneal_steps = 1_000_000
        agent.total_steps = 500_000
        agent._update_curiosity_schedule()
        self.assertAlmostEqual(agent.beta, 0.005)

    def test_competence_curriculum_selects_untried_then_tracks_progress(self):
        agent, _, _, _ = _new_run("memory_ppo", 7)
        agent.cfg.use_competence_curriculum = True
        agent.cfg.use_diayn = True
        agent.K = 6
        agent.skill_competence = {
            skill: {"attempts": 0, "competence": 0.0, "progress": 0.0}
            for skill in range(agent.K)
        }

        selected = agent._select_curriculum_skill()
        self.assertIn(selected, range(agent.K))
        agent._update_skill_competence(selected, 1.0)
        self.assertEqual(agent.skill_competence[selected]["attempts"], 1)
        self.assertGreater(agent.skill_competence[selected]["competence"], 0.0)
        self.assertGreater(agent.skill_competence[selected]["progress"], 0.0)

    def test_reference_uses_same_seed_500k_recurrent_results(self):
        scores = _reference_scores(
            "diagnostics/benchmark_v2_followup/extended_checkpoints.csv"
        )
        self.assertEqual(
            [scores[seed]["validation_success"] for seed in (0, 1, 2)],
            [0.28, 0.44, 0.32],
        )
        self.assertTrue(all(
            scores[seed]["validation_episodes"] == 100
            for seed in (0, 1, 2)
        ))


if __name__ == "__main__":
    unittest.main()
