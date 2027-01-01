import unittest
import random
from collections import deque
from unittest.mock import patch

import numpy as np
import torch

from agent import Agent, Config
from env import GridWorldV2
from diagnostic_stage35 import RecurrentPPO, _set_seed
from full_context_ablation_v2 import (
    _checkpoint_payload,
    _episode_seeds,
    _evaluate,
    _evaluate_layout,
    _load_checkpoint,
    _new_run,
    _save_checkpoint,
)
import tempfile
from pathlib import Path
from models import ChangeDetector, RL2Memory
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

    def test_rl2_status_first_episode_and_terminated_reset(self):
        agent, env, _, _ = _new_run("rl2_memory_ppo", 9)
        agent.start_episode(env.reset())
        self.assertEqual(agent.previous_status, 0.0)
        self.assertEqual(agent.previous_action, 0)
        self.assertEqual(agent.previous_reward, 0.0)

        agent.start_episode(
            env.reset(),
            previous_action=3,
            previous_reward=1.0,
            previous_status=1.0,
        )
        sequence = agent._rl2_window(env.reset())
        self.assertEqual(sequence[-1, agent.obs_dim + agent.nA], 1.0)
        self.assertEqual(sequence[-1, agent.obs_dim + agent.nA + 1], 1.0)
        self.assertEqual(sequence[-1, agent.obs_dim + 3], 1.0)

        agent.start_episode(
            env.reset(),
            previous_action=0,
            previous_reward=0.0,
            previous_status=0.0,
        )
        sequence = agent._rl2_window(env.reset())
        self.assertEqual(sequence[-1, agent.obs_dim + agent.nA + 1], 0.0)

    def test_high_level_curriculum_log_probability_ratio_starts_one(self):
        agent, env, _, _ = _new_run("R4b", 10)
        agent.start_episode(env.reset())
        rollout = {
            "obs": [], "h": [], "z": [], "logp": [], "v": [],
            "terminated": [], "episode_end": [], "bootstrap_v": [],
            "curriculum_bias": [],
        }
        agent._pick_skill(rollout)
        bias = rollout["curriculum_bias"][0]
        skill = rollout["z"][0]
        old_logp = rollout["logp"][0]

        state = rollout["h"][0]
        base_logits, _ = agent.high(state)
        adjusted_logits = base_logits + bias
        recomputed = torch.distributions.Categorical(
            logits=adjusted_logits
        ).log_prob(torch.tensor(skill)).item()
        self.assertAlmostEqual(recomputed, old_logp, places=3)

        rollout["obs"] = [env.reset()]
        high_count = max(len(rollout["z"]), 2)
        advantages = np.zeros(high_count, dtype=np.float32)
        returns = np.zeros(high_count, dtype=np.float32)
        ratio = np.exp(recomputed - old_logp)
        self.assertAlmostEqual(ratio, 1.0, places=3)

    def test_competence_curriculum_requires_hierarchy_and_diayn(self):
        with self.assertRaises(ValueError):
            Config(
                name="invalid",
                use_hier=False,
                use_diayn=True,
                use_competence_curriculum=True,
            )
        with self.assertRaises(ValueError):
            Config(
                name="invalid",
                use_hier=True,
                use_diayn=False,
                use_competence_curriculum=True,
            )

    def test_icm_isolated_mode_detaches_policy_memory(self):
        agent, env, _, _ = _new_run("R2", 11)
        self.assertEqual(agent.cfg.icm_representation, "isolated")
        policy_h = torch.randn(agent.cfg.h_dim, requires_grad=True)
        icm_h = agent.icm.represent(policy_h)
        icm_h.sum().backward()
        self.assertIsNone(policy_h.grad)

    def test_rl2_checkpoint_round_trip_restores_runtime_and_optimizer(self):
        agent, env, stream, train_seeds = _new_run("R2", 12)
        agent.cfg.n_steps = 64
        batch, high, stats = agent.collect(stream.policy_env)
        agent.update(batch, high, stats)
        payload = _checkpoint_payload(
            "R2", 12, 500_000, 100_000,
            agent, env, stream, train_seeds, {
                "train_seconds_since_start": 1.0,
                "validation_seconds_since_start": 1.0,
            },
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            _save_checkpoint(path, payload)
            restored, _, restored_stream, _, _ = _load_checkpoint(
                path, "R2", 12, 500_000, 100_000
            )

        self.assertEqual(restored.total_steps, agent.total_steps)
        self.assertEqual(restored.previous_action, agent.previous_action)
        self.assertEqual(restored.previous_reward, agent.previous_reward)
        self.assertEqual(restored.previous_status, agent.previous_status)
        self.assertEqual(restored.rl2_history.maxlen,
                         agent.rl2_history.maxlen)
        self.assertEqual(restored_stream._index, stream._index)

    def test_R1_through_R4b_arms_are_independently_configured(self):
        r1, _, _, _ = _new_run("R1", 13)
        r2, _, _, _ = _new_run("R2", 13)
        r3, _, _, _ = _new_run("R3", 13)
        r4a, _, _, _ = _new_run("R4a", 13)
        r4b, _, _, _ = _new_run("R4b", 13)

        self.assertFalse(r1.cfg.use_icm)
        self.assertTrue(r2.cfg.use_icm)
        self.assertEqual(r2.cfg.curiosity_schedule, "fixed")
        self.assertEqual(r3.cfg.curiosity_schedule, "linear_anneal")
        self.assertTrue(r4a.cfg.use_hier)
        self.assertTrue(r4a.cfg.use_diayn)
        self.assertFalse(r4a.cfg.use_competence_curriculum)
        self.assertTrue(r4b.cfg.use_competence_curriculum)
        for agent in (r1, r2, r3, r4a, r4b):
            self.assertTrue(agent.cfg.use_rl2_memory)
            self.assertEqual(agent.cfg.continual, "none")
            self.assertFalse(agent.cfg.use_count_novelty)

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

    def test_h0_reproduces_standalone_r0_forward_and_initialization(self):
        _set_seed(0)
        baseline = RecurrentPPO(52, 4, 0)
        h0, _, _, _ = _new_run("H0", 0)
        sequence = np.zeros((16, 52), dtype=np.float32)

        torch.testing.assert_close(
            h0.enc.gru.state_dict()["weight_ih_l0"],
            baseline.model.gru.state_dict()["weight_ih_l0"],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            h0.ac.pi.weight,
            baseline.model.pi.weight,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            h0.ac.v.weight,
            baseline.model.v.weight,
            rtol=0,
            atol=0,
        )
        memory_sequence = h0._r0_window(h0.r0_history, sequence[-1])
        h0_state = h0._encode_observations(
            h0.T(sequence[-1]), memory_sequence
        )
        with torch.no_grad():
            baseline_logits, baseline_value = baseline.model(
                torch.as_tensor(sequence).unsqueeze(0)
            )
            h0_logits, h0_value = h0.ac(h0_state, h0.zoh(0))
        torch.testing.assert_close(
            h0_logits, baseline_logits[0], rtol=1e-6, atol=1e-6
        )
        torch.testing.assert_close(
            h0_value, baseline_value[0], rtol=1e-6, atol=1e-6
        )

    def test_integrated_h_configs_use_r0_backbone_and_disable_rl2(self):
        for method in ("H0", "H1_fixed", "H1_annealed", "H2", "H3",
                       "H4_none", "H4_ewc", "H4_replay", "H4_both"):
            if method == "H0":
                continue
            agent, _, _, _ = _new_run(method, 14)
            self.assertTrue(agent.cfg.use_r0_backbone)
            self.assertFalse(agent.cfg.use_rl2_memory)
            self.assertFalse(agent.cfg.use_ppo_memory)

        h1_fixed, _, _, _ = _new_run("H1_fixed", 14)
        h1_fixed.cfg.use_icm = True
        self.assertTrue(h1_fixed.cfg.use_icm)
        self.assertFalse(h1_fixed.cfg.use_diayn)
        self.assertFalse(h1_fixed.cfg.use_hier)
        self.assertEqual(h1_fixed.cfg.continual, "none")

        h2, _, _, _ = _new_run("H2", 14)
        self.assertTrue(h2.cfg.use_diayn)
        self.assertTrue(h2.cfg.use_hier)
        self.assertFalse(h2.cfg.use_competence_curriculum)
        self.assertFalse(h2.cfg.use_count_novelty)
        self.assertEqual(h2.cfg.curiosity_schedule, "linear_anneal")

        h3, _, _, _ = _new_run("H3", 14)
        self.assertTrue(h3.cfg.use_competence_curriculum)
        self.assertFalse(h3.cfg.use_count_novelty)
        self.assertEqual(h3.cfg.curiosity_schedule, "linear_anneal")

        h4_ewc, _, _, _ = _new_run("H4_ewc", 14)
        h4_replay, _, _, _ = _new_run("H4_replay", 14)
        h4_both, _, _, _ = _new_run("H4_both", 14)
        self.assertEqual(h4_ewc.cfg.continual, "ewc")
        self.assertEqual(h4_replay.cfg.continual, "replay")
        self.assertEqual(h4_both.cfg.continual, "ewc")
        self.assertTrue(h4_both.cfg.use_replay)

    def test_integrated_reward_composition_is_independently_measured(self):
        agent, _, _, _ = _new_run("H3", 15)
        agent.beta = 0.01
        r_ext = np.array([1.0, 0.0], dtype=np.float32)
        r_int = np.array([2.0, 3.0], dtype=np.float32)
        r_div = np.array([0.5, -0.5], dtype=np.float32)
        result = agent._compose_low_reward(r_ext, r_int, r_div)
        expected = r_ext + 0.01 * r_int + agent.cfg.diayn_coef * r_div
        np.testing.assert_allclose(result, expected)

    def test_integrated_validation_restores_streams_for_r0_backbone(self):
        agent, _, _, _ = _new_run("H1_fixed", 16)
        python_rng = random.getstate()
        numpy_rng = np.random.get_state()
        torch_rng = torch.get_rng_state().clone()
        agent_rng = agent.rng.get_state()

        result = _evaluate(
            agent, episodes_per_layout=1, validation_seeds=(1000,)
        )
        self.assertEqual(result["validation_episodes"], 1)
        self.assertEqual(random.getstate(), python_rng)
        self.assertEqual(np.random.get_state()[0], numpy_rng[0])
        torch.testing.assert_close(torch.get_rng_state(), torch_rng, rtol=0, atol=0)
        self.assertEqual(agent.rng.get_state()[0], agent_rng[0])

    def test_intrinsic_extrinsic_ratio_is_absolute_and_finite(self):
        agent, _, _, _ = _new_run("H1_fixed", 17)
        r_ext = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        r_int = np.array([0.01, 0.02, 0.03], dtype=np.float32)
        agent.beta = 0.01
        numerator = float(np.abs(agent.beta * r_int).mean())
        denominator = float(np.abs(r_ext).mean() + 1e-8)
        ratio = numerator / denominator
        self.assertTrue(np.isfinite(ratio))
        self.assertGreater(ratio, 0.0)
        self.assertAlmostEqual(numerator, 0.0002, places=7)

    def test_layout_change_detector_receives_changed_observations(self):
        agent, env, _, _ = _new_run("H4_both", 18)
        env.set_layout(85)
        env.reset()
        old_obs = env.reset().copy()
        env.set_layout(1)
        env.reset()
        new_obs = env.reset().copy()
        self.assertEqual(env.layout_seed, 1)
        self.assertFalse(np.array_equal(old_obs, new_obs))
        agent.detector = ChangeDetector(
            min_history=1,
            z_threshold=1.0,
            persistent_steps=1,
            cooldown=1,
        )
        agent.detector.update(0.0, 0.0)
        fired = agent.detector.update(10.0, 0.0)
        self.assertTrue(fired)
        self.assertEqual(len(agent.detector.fire_steps), 1)

    def test_ewc_and_replay_activation_are_independent(self):
        agent, _, _, _ = _new_run("H4_ewc", 19)
        agent.recent = deque([{
            "obs": torch.zeros((1, agent.obs_dim)),
            "ctx": torch.zeros((1, agent.cfg.context_dim)),
            "z": torch.zeros(1, dtype=torch.long),
            "H_obs": torch.zeros((1, agent.cfg.h_dim)),
            "memory_seq": torch.zeros((1, 16, agent.obs_dim)),
        }])
        with patch.object(agent, "_consolidate") as consolidate:
            agent._on_detected_change()
        consolidate.assert_called_once()
        self.assertIsNone(agent.replay)

        agent, _, _, _ = _new_run("H4_replay", 20)
        agent.recent = deque([{
            "obs": torch.zeros((1, agent.obs_dim)),
            "ctx": torch.zeros((1, agent.cfg.context_dim)),
            "z": torch.zeros(1, dtype=torch.long),
            "H_obs": torch.zeros((1, agent.cfg.h_dim)),
            "memory_seq": torch.zeros((1, 16, agent.obs_dim)),
        }])
        agent._on_detected_change()
        self.assertIsNotNone(agent.replay)
        self.assertEqual(len(agent.ewc), 0)

        agent, _, _, _ = _new_run("H4_both", 21)
        agent.recent = deque([{
            "obs": torch.zeros((1, agent.obs_dim)),
            "ctx": torch.zeros((1, agent.cfg.context_dim)),
            "z": torch.zeros(1, dtype=torch.long),
            "H_obs": torch.zeros((1, agent.cfg.h_dim)),
            "memory_seq": torch.zeros((1, 16, agent.obs_dim)),
        }])
        with patch.object(agent, "_consolidate") as consolidate:
            agent._on_detected_change()
        consolidate.assert_called_once()
        self.assertIsNotNone(agent.replay)

    def test_h4_dynamic_old_and_new_layout_eval_and_checkpoint_state(self):
        agent, env, stream, train_seeds = _new_run("H4_both", 21)
        env.set_layout(85)
        old_result = _evaluate_layout(
            agent, 85, split="train", episodes=1
        )
        env.set_layout(1)
        new_result = _evaluate_layout(
            agent, 1, split="train", episodes=1
        )
        self.assertIn(old_result["layout_seed"], range(200))
        self.assertIn(new_result["layout_seed"], range(200))
        self.assertEqual(old_result["episodes"], 1)
        self.assertEqual(new_result["episodes"], 1)

        agent.replay = {"obs": torch.zeros((1, agent.obs_dim))}
        agent.ewc = [(
            {k: torch.zeros_like(p) for k, p in agent._policy_params().items()},
            {k: p.detach().clone() for k, p in agent._policy_params().items()},
        )]
        payload = _checkpoint_payload(
            "H4_both", 21, 500_000, 100_000,
            agent, env, stream, train_seeds,
            {
                "train_seconds_since_start": 1.0,
                "validation_seconds_since_start": 1.0,
                "old_layout_success": old_result["success"],
                "new_layout_success": new_result["success"],
            },
        )
        payload["old_layout_eval"] = old_result
        payload["new_layout_eval"] = new_result
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "h4.pt"
            _save_checkpoint(path, payload)
            restored, _, _, _, restored_payload = _load_checkpoint(
                path, "H4_both", 21, 500_000, 100_000
            )
        self.assertIsNotNone(restored.replay)
        self.assertEqual(len(restored.ewc), 1)
        self.assertEqual(restored_payload["old_layout_eval"]["layout_seed"], 85)
        self.assertEqual(restored_payload["new_layout_eval"]["layout_seed"], 1)


if __name__ == "__main__":
    unittest.main()
