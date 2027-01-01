"""Resumable full-model context-input ablation on benchmark v2."""
import argparse
import csv
import os
import random
import statistics
import tempfile
import time
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t
from torch.distributions import Categorical

from agent import Agent, Config
from benchmark_v2 import (
    ROLLOUT_STEPS,
    _V2EpisodeStream,
    _append_csv,
    _set_seed,
)
from env import (
    DEFAULT_MAX_STEPS,
    DEFAULT_N_OBSTACLES,
    DEFAULT_SIZE,
    TRAIN_SEEDS,
    VALIDATION_SEEDS,
    V2_MIN_PATH_LEN,
    GridWorldV2,
)


METHODS = ("context_on", "context_off")
SEEDS = (0, 1, 2)
BUDGET = 1_000_000
CHECKPOINT_EVERY = 100_000
CHECKPOINT_SCHEMA = 1
RUN_OVERRIDES = {
    "H0": {
        "context_dim": 0,
        "use_context_input": False,
        "use_r0_backbone": True,
        "use_rl2_memory": False,
        "use_ppo_memory": False,
        "use_icm": False,
        "use_diayn": False,
        "use_hier": False,
        "adaptive": False,
        "continual": "none",
    },
    "H1_fixed": {
        "context_dim": 0,
        "use_context_input": False,
        "use_r0_backbone": True,
        "use_rl2_memory": False,
        "use_ppo_memory": False,
        "use_icm": True,
        "use_diayn": False,
        "use_hier": False,
        "adaptive": False,
        "continual": "none",
        "beta_fixed": 0.01,
        "curiosity_schedule": "fixed",
        "icm_representation": "isolated",
    },
    "H1_annealed": {
        "context_dim": 0,
        "use_context_input": False,
        "use_r0_backbone": True,
        "use_rl2_memory": False,
        "use_ppo_memory": False,
        "use_icm": True,
        "use_diayn": False,
        "use_hier": False,
        "adaptive": False,
        "continual": "none",
        "beta_fixed": 0.01,
        "curiosity_schedule": "linear_anneal",
        "curiosity_anneal_steps": 500000,
        "beta_floor": 0.0,
        "icm_representation": "isolated",
    },
    "H2": {
        "context_dim": 0,
        "use_context_input": False,
        "use_r0_backbone": True,
        "use_rl2_memory": False,
        "use_ppo_memory": False,
        "use_icm": True,
        "use_diayn": True,
        "use_hier": True,
        "adaptive": False,
        "continual": "none",
        "use_count_novelty": False,
        "beta_fixed": 0.01,
        "curiosity_schedule": "linear_anneal",
        "curiosity_anneal_steps": 500000,
        "beta_floor": 0.0,
        "icm_representation": "isolated",
        "use_competence_curriculum": False,
    },
    "H3": {
        "context_dim": 0,
        "use_context_input": False,
        "use_r0_backbone": True,
        "use_rl2_memory": False,
        "use_ppo_memory": False,
        "use_icm": True,
        "use_diayn": True,
        "use_hier": True,
        "adaptive": False,
        "continual": "none",
        "use_count_novelty": False,
        "beta_fixed": 0.01,
        "curiosity_schedule": "linear_anneal",
        "curiosity_anneal_steps": 500000,
        "beta_floor": 0.0,
        "icm_representation": "isolated",
        "use_competence_curriculum": True,
        "curriculum_epsilon": 0.1,
    },
    "H4_none": {
        "context_dim": 0,
        "use_context_input": False,
        "use_r0_backbone": True,
        "use_rl2_memory": False,
        "use_ppo_memory": False,
        "use_icm": True,
        "use_diayn": True,
        "use_hier": True,
        "adaptive": False,
        "continual": "none",
        "use_count_novelty": False,
        "beta_fixed": 0.01,
        "curiosity_schedule": "fixed",
        "icm_representation": "isolated",
        "use_competence_curriculum": True,
        "curriculum_epsilon": 0.1,
    },
    "H4_ewc": {
        "context_dim": 0,
        "use_context_input": False,
        "use_r0_backbone": True,
        "use_rl2_memory": False,
        "use_ppo_memory": False,
        "use_icm": True,
        "use_diayn": True,
        "use_hier": True,
        "adaptive": False,
        "continual": "ewc",
        "use_count_novelty": False,
        "beta_fixed": 0.01,
        "curiosity_schedule": "fixed",
        "icm_representation": "isolated",
        "use_competence_curriculum": True,
        "curriculum_epsilon": 0.1,
    },
    "H4_replay": {
        "context_dim": 0,
        "use_context_input": False,
        "use_r0_backbone": True,
        "use_rl2_memory": False,
        "use_ppo_memory": False,
        "use_icm": True,
        "use_diayn": True,
        "use_hier": True,
        "adaptive": False,
        "continual": "replay",
        "use_count_novelty": False,
        "beta_fixed": 0.01,
        "curiosity_schedule": "fixed",
        "icm_representation": "isolated",
        "use_competence_curriculum": True,
        "curriculum_epsilon": 0.1,
    },
    "H4_both": {
        "context_dim": 0,
        "use_context_input": False,
        "use_r0_backbone": True,
        "use_rl2_memory": False,
        "use_ppo_memory": False,
        "use_icm": True,
        "use_diayn": True,
        "use_hier": True,
        "adaptive": False,
        "continual": "ewc",
        "use_count_novelty": False,
        "use_replay": True,
        "beta_fixed": 0.01,
        "curiosity_schedule": "fixed",
        "icm_representation": "isolated",
        "use_competence_curriculum": True,
        "curriculum_epsilon": 0.1,
    },
    "memory_ppo": {
        "context_dim": 0,
        "use_context_input": False,
        "use_ppo_memory": True,
    },
    "rl2_memory_ppo": {
        "context_dim": 0,
        "use_context_input": False,
        "use_rl2_memory": True,
        "memory_window": 16,
    },
    "R1": {
        "context_dim": 0,
        "use_context_input": False,
        "use_rl2_memory": True,
        "use_icm": False,
        "use_diayn": False,
        "use_hier": False,
        "adaptive": False,
        "continual": "none",
    },
    "R2": {
        "context_dim": 0,
        "use_context_input": False,
        "use_rl2_memory": True,
        "use_icm": True,
        "use_diayn": False,
        "use_hier": False,
        "adaptive": False,
        "continual": "none",
        "use_count_novelty": False,
        "beta_fixed": 0.01,
        "curiosity_schedule": "fixed",
        "icm_representation": "isolated",
    },
    "R3": {
        "context_dim": 0,
        "use_context_input": False,
        "use_rl2_memory": True,
        "use_icm": True,
        "use_diayn": False,
        "use_hier": False,
        "adaptive": False,
        "continual": "none",
        "beta_fixed": 0.01,
        "curiosity_schedule": "linear_anneal",
        "curiosity_anneal_steps": 500_000,
        "beta_floor": 0.0,
        "icm_representation": "isolated",
    },
    "R4a": {
        "context_dim": 0,
        "use_context_input": False,
        "use_rl2_memory": True,
        "use_icm": True,
        "use_diayn": True,
        "use_hier": True,
        "adaptive": False,
        "continual": "none",
        "use_count_novelty": False,
        "beta_fixed": 0.01,
        "curiosity_schedule": "fixed",
        "icm_representation": "isolated",
        "use_competence_curriculum": False,
    },
    "R4b": {
        "context_dim": 0,
        "use_context_input": False,
        "use_rl2_memory": True,
        "use_icm": True,
        "use_diayn": True,
        "use_hier": True,
        "adaptive": False,
        "continual": "none",
        "use_count_novelty": False,
        "beta_fixed": 0.01,
        "curiosity_schedule": "fixed",
        "icm_representation": "isolated",
        "use_competence_curriculum": True,
        "curriculum_epsilon": 0.1,
    },
    "context_on": {"use_context_input": True},
    "context_off": {"use_context_input": False},
    "full_no_ewc": {
        "use_context_input": False,
        "continual": "none",
    },
    "full_no_hierarchy_skills": {
        "use_context_input": False,
        "use_hier": False,
        "use_diayn": False,
    },
}
LAYOUT_SIGNATURE = (
    DEFAULT_SIZE,
    DEFAULT_N_OBSTACLES,
    V2_MIN_PATH_LEN,
    DEFAULT_MAX_STEPS,
)


def _episode_seeds(seed):
    return [
        int(value)
        for value in np.random.RandomState(seed + 9157).permutation(TRAIN_SEEDS)
    ]


def _new_run(method, seed):
    if method not in RUN_OVERRIDES:
        raise ValueError(f"Unknown ablation arm: {method}")
    _set_seed(seed)
    train_seeds = _episode_seeds(seed)
    env = GridWorldV2(seed=train_seeds[0], split="train")
    stream = _V2EpisodeStream(env, train_seeds)
    preset = (
        "ppo"
        if method in (
            "memory_ppo", "rl2_memory_ppo", "R1", "R2", "R3",
            "H0", "H1_fixed", "H1_annealed",
        )
        else "full"
    )
    config_overrides = {
        "context_dim": 32,
        "n_steps": ROLLOUT_STEPS,
        "epochs": 4,
        "minibatch": 128,
    }
    config_overrides.update(RUN_OVERRIDES[method])
    config = Config.from_preset(
        preset,
        **config_overrides,
    )
    agent = Agent(config, env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=seed)
    return agent, env, stream, train_seeds


def _context(agent, history):
    if not agent.cfg.use_context_input or not history:
        return torch.zeros(agent.cfg.context_dim)
    pairs = agent.T(agent._context_pairs(history)).unsqueeze(0)
    with torch.no_grad():
        return agent.env_context(pairs)[0].detach()


@torch.no_grad()
def _evaluate_layout(agent, layout_seed, split="train", episodes=10):
    """Evaluate one explicit layout without policy or memory parameter updates."""
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state().clone()
    agent_rng = agent.rng.get_state()
    r0_history = deque(agent.r0_history)
    rl2_history = deque(agent.rl2_history)
    previous_action = agent.previous_action
    previous_reward = agent.previous_reward
    previous_status = agent.previous_status
    successes, returns = [], []
    try:
        env = GridWorldV2(seed=layout_seed, split=split)
        if agent.cfg.use_r0_backbone:
            agent.r0_history.clear()
        if agent.cfg.use_rl2_memory:
            agent.rl2_history.clear()
            agent.previous_action = 0
            agent.previous_reward = 0.0
            agent.previous_status = 0.0
        for _ in range(episodes):
            obs = env.reset()
            episode_return = 0.0
            while True:
                if agent.cfg.use_r0_backbone:
                    memory_sequence = agent._r0_window(
                        agent.r0_history, obs
                    )
                elif agent.cfg.use_rl2_memory:
                    memory_sequence = agent._rl2_window(obs)
                else:
                    memory_sequence = None
                h = agent._encode_observations(
                    agent.T(obs), memory_sequence
                )
                if agent.cfg.use_hier:
                    high_logits, _ = agent.high(h)
                    skill = int(Categorical(logits=high_logits).sample().item())
                else:
                    skill = 0
                logits, _ = agent.ac(h, agent.zoh(skill))
                action = int(Categorical(logits=logits).sample().item())
                next_obs, reward, done, info = env.step(action)
                episode_return += reward
                if agent.cfg.use_r0_backbone:
                    agent.r0_history.append(
                        np.asarray(obs, dtype=np.float32).copy()
                    )
                obs = next_obs
                if done:
                    successes.append(float(info["success"]))
                    returns.append(float(episode_return))
                    break
        return {
            "layout_seed": layout_seed,
            "success": float(np.mean(successes)),
            "return": float(np.mean(returns)),
            "episodes": len(successes),
        }
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
        agent.rng.set_state(agent_rng)
        agent.r0_history = r0_history
        agent.rl2_history = rl2_history
        agent.previous_action = previous_action
        agent.previous_reward = previous_reward
        agent.previous_status = previous_status


@torch.no_grad()
def _evaluate(agent, episodes_per_layout=2, validation_seeds=VALIDATION_SEEDS):
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state().clone()
    agent_rng = agent.rng.get_state()
    rl2_history = deque(agent.rl2_history)
    r0_history = deque(agent.r0_history)
    previous_action = agent.previous_action
    previous_reward = agent.previous_reward
    previous_status = agent.previous_status
    successes, returns, entropies = [], [], []
    per_layout_success = {}
    try:
        for seed in validation_seeds:
            env = GridWorldV2(seed=seed, split="validation")
            layout_successes = []
            if agent.cfg.use_rl2_memory:
                agent.rl2_history.clear()
                agent.previous_action = 0
                agent.previous_reward = 0.0
                agent.previous_status = 0.0
            if agent.cfg.use_r0_backbone:
                agent.r0_history.clear()
            for _ in range(episodes_per_layout):
                obs = env.reset()
                history = []
                memory_history = deque(maxlen=15)
                if agent.cfg.use_rl2_memory:
                    agent.rl2_history.clear()
                    agent.previous_action = 0
                    agent.previous_reward = 0.0
                    agent.previous_status = 0.0
                if agent.cfg.use_r0_backbone:
                    agent.r0_history.clear()
                z = 0
                option_steps = 0
                need_skill = True
                episode_return = 0.0
                while True:
                    context = _context(agent, history)
                    if agent.cfg.use_rl2_memory:
                        memory_sequence = agent._rl2_window(obs)
                    elif agent.cfg.use_r0_backbone:
                        memory_sequence = agent._r0_window(
                            agent.r0_history, obs
                        )
                    else:
                        memory_sequence = agent._memory_window(
                            memory_history, obs
                        )
                    h = agent._encode_observations(
                        agent.T(obs), memory_sequence
                    )
                    state = torch.cat([h, context])
                    if need_skill:
                        if agent.cfg.use_hier:
                            high_logits, _ = agent.high(state)
                            z = int(Categorical(logits=high_logits).sample().item())
                        option_steps = 0
                        need_skill = False
                    logits, _ = agent.ac(state, agent.zoh(z))
                    distribution = Categorical(logits=logits)
                    action = int(distribution.sample().item())
                    entropies.append(float(distribution.entropy().item()))
                    next_obs, reward, done, info = env.step(action)
                    episode_return += reward
                    if agent.cfg.use_rl2_memory:
                        feature = np.zeros(
                            (agent.obs_dim + agent.nA + 2,), dtype=np.float32
                        )
                        feature[:agent.obs_dim] = np.asarray(
                            obs, dtype=np.float32
                        )
                        feature[
                            agent.obs_dim + agent.previous_action
                        ] = 1.0
                        feature[agent.obs_dim + agent.nA] = (
                            agent.previous_reward
                        )
                        feature[agent.obs_dim + agent.nA + 1] = (
                            agent.previous_status
                        )
                        agent.rl2_history.append(feature)
                        agent.previous_action = int(action)
                        agent.previous_reward = float(reward)
                        agent.previous_status = float(
                            done or bool(info.get("truncated", False))
                        )
                    elif agent.cfg.use_r0_backbone:
                        agent.r0_history.append(
                            np.asarray(obs, dtype=np.float32).copy()
                        )
                    else:
                        memory_history.append(
                            np.asarray(obs, dtype=np.float32).copy()
                        )
                    history.append((np.asarray(obs, dtype=np.float32).copy(), action))
                    history = history[-16:]
                    option_steps += 1
                    obs = next_obs
                    if done:
                        successes.append(float(info["success"]))
                        returns.append(float(episode_return))
                        break
                    if agent.cfg.use_hier and option_steps >= agent.cfg.option_len:
                        need_skill = True
            per_layout_success[str(seed)] = float(np.mean(layout_successes))
        expected = len(validation_seeds) * episodes_per_layout
        if len(successes) != expected:
            raise RuntimeError(
                f"Expected {expected} VALIDATION episodes, got {len(successes)}"
            )
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
        agent.rng.set_state(agent_rng)
        agent.rl2_history = rl2_history
        agent.r0_history = r0_history
        agent.previous_action = previous_action
        agent.previous_reward = previous_reward
        agent.previous_status = previous_status
    return {
        "validation_success": float(np.mean(successes)),
        "validation_return": float(np.mean(returns)),
        "validation_entropy": float(np.mean(entropies)),
        "validation_episodes": len(successes),
        "validation_per_layout_success": json.dumps(per_layout_success),
    }


def _checkpoint_payload(method, seed, budget, checkpoint_every, agent, env,
                        stream, train_seeds, row):
    return {
        "schema": CHECKPOINT_SCHEMA,
        "method": method,
        "seed": seed,
        "budget": budget,
        "checkpoint_every": checkpoint_every,
        "layout_signature": LAYOUT_SIGNATURE,
        "steps": agent.total_steps,
        "agent": agent,
        "environment": env,
        "train_seeds": train_seeds,
        "stream_index": stream._index,
        "stream_has_reset": stream._has_reset,
        "checkpoint_row": row,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available() else None
        ),
        "runtime_state": agent.runtime_state_dict(),
        "optimizer_states": {
            "low": agent.opt.state_dict(),
            "context": (
                agent.opt_context.state_dict()
                if agent.opt_context is not None else None
            ),
            "high": (
                agent.opt_high.state_dict()
                if agent.opt_high is not None else None
            ),
            "controller": (
                agent.opt_ctrl.state_dict()
                if agent.opt_ctrl is not None else None
            ),
        },
    }


def _save_checkpoint(path, payload):
    temporary_path = str(path) + ".tmp"
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def _load_checkpoint(path, method, seed, budget, checkpoint_every):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    expected = {
        "schema": CHECKPOINT_SCHEMA,
        "method": method,
        "seed": seed,
        "budget": budget,
        "checkpoint_every": checkpoint_every,
        "layout_signature": LAYOUT_SIGNATURE,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                f"Checkpoint {path} has incompatible {key}: "
                f"{payload.get(key)!r} != {value!r}"
            )
    if payload["steps"] != payload["agent"].total_steps:
        raise ValueError(f"Checkpoint {path} has inconsistent step counters")
    if payload["train_seeds"] != _episode_seeds(seed):
        raise ValueError(f"Checkpoint {path} has a different TRAIN seed stream")

    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    torch.set_rng_state(payload["torch_rng"])
    if payload.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    env = payload["environment"]
    stream = _V2EpisodeStream(env, payload["train_seeds"])
    stream._index = payload["stream_index"]
    stream._has_reset = payload["stream_has_reset"]
    agent = payload["agent"]
    runtime = payload.get("runtime_state")
    if runtime is not None:
        agent.total_steps = int(runtime["total_steps"])
        agent.beta = float(runtime["beta"])
        agent.int_std = runtime["int_std"]
        agent.count_std = runtime["count_std"]
        agent.icm_ema = runtime["icm_ema"]
        agent.memory_history = deque(runtime["memory_history"], maxlen=15)
        agent.r0_history = deque(
            runtime.get("r0_history", []),
            maxlen=max(0, agent.cfg.memory_window - 1),
        )
        agent.rl2_history = deque(
            runtime["rl2_history"], maxlen=max(0, agent.cfg.memory_window - 1)
        )
        agent.previous_action = int(runtime["previous_action"])
        agent.previous_reward = float(runtime["previous_reward"])
        agent.previous_status = float(runtime["previous_status"])
        agent.skill_competence = {
            int(k): dict(v) for k, v in runtime["skill_competence"].items()
        }
        agent._episode_skill_history = list(
            runtime["episode_skill_history"]
        )
        agent.last_stats = dict(runtime.get("last_stats", {}))
        agent.ewc = runtime["ewc"]
        agent.replay = runtime["replay"]
    optimizer_states = payload.get("optimizer_states")
    if optimizer_states is not None:
        if optimizer_states["low"] is not None:
            agent.opt.load_state_dict(optimizer_states["low"])
        if (
            optimizer_states["context"] is not None
            and agent.opt_context is not None
        ):
            agent.opt_context.load_state_dict(optimizer_states["context"])
        if optimizer_states["high"] is not None and agent.opt_high is not None:
            agent.opt_high.load_state_dict(optimizer_states["high"])
        if (
            optimizer_states["controller"] is not None
            and agent.opt_ctrl is not None
        ):
            agent.opt_ctrl.load_state_dict(optimizer_states["controller"])
    return agent, env, stream, payload["train_seeds"], payload


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _trim_csv(path, maximum_step):
    rows = _read_csv(path)
    rows = [row for row in rows if int(row["steps"]) <= maximum_step]
    if rows:
        _write_csv(path, rows)
    elif os.path.exists(path):
        os.remove(path)
    return rows


def _append_checkpoint_if_missing(path, row):
    if row is None:
        return
    rows = _read_csv(path)
    if not any(int(existing["steps"]) == int(row["steps"]) for existing in rows):
        _append_csv(path, row)


def _checkpoint_row(agent, method, seed, train_seconds, eval_seconds):
    recent = list(agent.episode_history)[-100:]
    if not recent:
        raise RuntimeError(f"No completed training episodes at step {agent.total_steps}")
    started = time.perf_counter()
    validation = _evaluate(agent)
    eval_seconds += time.perf_counter() - started
    last_stats = getattr(agent, "last_stats", {})
    return {
        "method": method,
        "seed": seed,
        "steps": agent.total_steps,
        "final_100_train_success": float(np.mean([episode[0] for episode in recent])),
        "final_100_train_return": float(
            np.mean([episode[1] for episode in recent])
        ),
        "train_seconds_since_start": train_seconds,
        "validation_seconds_since_start": eval_seconds,
        "raw_icm_prediction_error": last_stats.get(
            "raw_icm_prediction_error", 0.0
        ),
        "normalized_intrinsic_reward": last_stats.get(
            "normalized_icm_reward", 0.0
        ),
        "beta": last_stats.get("beta", agent.beta),
        "beta_scaled_intrinsic_reward": last_stats.get(
            "beta_scaled_icm_reward", 0.0
        ),
        "intrinsic_extrinsic_ratio": last_stats.get(
            "intrinsic_extrinsic_ratio", 0.0
        ),
        "mean_abs_external_reward": last_stats.get(
            "mean_abs_external_reward", 0.0
        ),
        "mean_abs_beta_scaled_icm": last_stats.get(
            "mean_abs_beta_scaled_icm", 0.0
        ),
        "diayn_reward": last_stats.get("diayn_reward", 0.0),
        "total_training_reward": last_stats.get(
            "total_training_reward", 0.0
        ),
        "low_ppo_approx_kl": last_stats.get("low_ppo_approx_kl", 0.0),
        "high_ppo_approx_kl": last_stats.get("high_ppo_approx_kl", 0.0),
        "policy_entropy": last_stats.get("low_policy_entropy", 0.0),
        "ppo_policy_loss": last_stats.get("ppo_policy_loss", 0.0),
        "ppo_value_loss": last_stats.get("ppo_value_loss", 0.0),
        "clip_fraction": last_stats.get("clip_fraction", 0.0),
        "explained_variance": last_stats.get("explained_variance", 0.0),
        "discriminator_loss": last_stats.get(
            "discriminator_loss", 0.0
        ),
        "external_reward": last_stats.get("mean_external_reward", 0.0),
        "episode_length": last_stats.get("episode_length", 0.0),
        "icm_representation": last_stats.get(
            "icm_representation", "off"
        ),
        "skill_counts": json.dumps(
            last_stats.get("skill_counts", {}), sort_keys=True
        ),
        "skill_competence": json.dumps(
            last_stats.get("skill_competence", {}), sort_keys=True
        ),
        "skill_progress": json.dumps(
            last_stats.get("skill_progress", {}), sort_keys=True
        ),
        **validation,
    }


def _train_one(method, seed, out_dir, budget=BUDGET,
               checkpoint_every=CHECKPOINT_EVERY):
    run_dir = Path(out_dir) / f"{method}_seed{seed:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.pt"
    temporary_checkpoint = Path(str(checkpoint_path) + ".tmp")
    rollout_path = run_dir / "rollouts.csv"
    checkpoint_log_path = run_dir / "checkpoints.csv"

    if checkpoint_path.exists():
        if temporary_checkpoint.exists():
            temporary_checkpoint.unlink()
        agent, env, stream, train_seeds, payload = _load_checkpoint(
            checkpoint_path, method, seed, budget, checkpoint_every
        )
        train_seconds = payload["checkpoint_row"]["train_seconds_since_start"]
        eval_seconds = payload["checkpoint_row"]["validation_seconds_since_start"]
        _trim_csv(rollout_path, payload["steps"])
        _trim_csv(checkpoint_log_path, payload["steps"])
        _append_checkpoint_if_missing(
            checkpoint_log_path, payload["checkpoint_row"]
        )
        print(f"[resume {method} seed={seed}] step={payload['steps']}", flush=True)
    else:
        if temporary_checkpoint.exists():
            temporary_checkpoint.unlink()
        if any(run_dir.iterdir()):
            raise FileExistsError(
                f"Run files exist without a resumable checkpoint in {run_dir}"
            )
        agent, env, stream, train_seeds = _new_run(method, seed)
        payload = None
        train_seconds = 0.0
        eval_seconds = 0.0
        print(f"[start {method} seed={seed}] step=0", flush=True)

    if agent.total_steps >= budget:
        return _trim_csv(checkpoint_log_path, budget)

    while agent.total_steps < budget:
        target_step = min(
            ((agent.total_steps // checkpoint_every) + 1) * checkpoint_every,
            budget,
        )
        while agent.total_steps < target_step:
            agent.cfg.n_steps = min(
                ROLLOUT_STEPS, target_step - agent.total_steps
            )
            stream.used_this_rollout = []
            started = time.perf_counter()
            batch, high_rollout, stats = agent.collect(
                stream.policy_env,
                stop_at_limit=(
                    target_step == budget
                    and budget - agent.total_steps <= ROLLOUT_STEPS
                ),
            )
            stats = agent.update(batch, high_rollout, stats)
            train_seconds += time.perf_counter() - started
            used_layouts = sorted(set(stream.used_this_rollout))
            _append_csv(rollout_path, {
                "method": method,
                "seed": seed,
                "steps": agent.total_steps,
                "rollout_steps": len(batch["obs"]),
                "layout_count": len(used_layouts),
                "layouts_used": ",".join(map(str, used_layouts)),
                "successes": stats["successes"],
                "episodes_completed": stats["completed_episodes"],
                "success_rate": (
                    stats["successes"] / stats["completed_episodes"]
                    if stats["completed_episodes"] else ""
                ),
                "advantage_std_pre_norm": stats["advantage_std_pre_norm"],
                "entropy": stats["action_entropy"],
                "mean_beta": stats["beta"],
                "context_loss": stats["context_loss"],
                "external_reward": stats.get("mean_external_reward", 0.0),
                "raw_icm_prediction_error": stats.get(
                    "raw_icm_prediction_error", 0.0
                ),
                "normalized_intrinsic_reward": stats.get(
                    "normalized_icm_reward", 0.0
                ),
                "beta_scaled_intrinsic_reward": stats.get(
                    "beta_scaled_icm_reward", 0.0
                ),
                "intrinsic_extrinsic_ratio": stats.get(
                    "intrinsic_extrinsic_ratio", 0.0
                ),
                "diayn_reward": stats.get("diayn_reward", 0.0),
                "total_training_reward": stats.get(
                    "total_training_reward", 0.0
                ),
                "low_ppo_approx_kl": stats.get("low_ppo_approx_kl", 0.0),
                "high_ppo_approx_kl": stats.get("high_ppo_approx_kl", 0.0),
                "icm_representation": stats.get(
                    "icm_representation", "off"
                ),
                "skill_counts": json.dumps(
                    stats.get("skill_counts", {}),
                    sort_keys=True,
                ),
                "skill_competence": json.dumps(
                    stats.get("skill_competence", {}),
                    sort_keys=True,
                ),
                "skill_progress": json.dumps(
                    stats.get("skill_progress", {}),
                    sort_keys=True,
                ),
            })

        row = _checkpoint_row(
            agent, method, seed, train_seconds, eval_seconds
        )
        eval_seconds = row["validation_seconds_since_start"]
        _append_csv(checkpoint_log_path, row)
        _save_checkpoint(
            checkpoint_path,
            _checkpoint_payload(
                method, seed, budget, checkpoint_every, agent, env, stream,
                train_seeds, row,
            ),
        )
        print(
            f"[checkpoint {method} seed={seed}] step={agent.total_steps} "
            f"train100={row['final_100_train_success']:.3f} "
            f"validation={row['validation_success']:.3f}",
            flush=True,
        )
    return _trim_csv(checkpoint_log_path, budget)


def _summarize(out_dir):
    per_seed = []
    for seed in SEEDS:
        pair = {}
        for method in METHODS:
            path = Path(out_dir) / f"{method}_seed{seed:02d}" / "checkpoints.csv"
            rows = [
                row for row in _read_csv(path)
                if int(row["steps"]) == BUDGET
            ]
            if len(rows) != 1:
                raise RuntimeError(f"Expected final checkpoint in {path}")
            pair[method] = float(rows[0]["validation_success"])
        per_seed.append({
            "seed": seed,
            "context_on_validation_success": pair["context_on"],
            "context_off_validation_success": pair["context_off"],
            "paired_difference_on_minus_off": (
                pair["context_on"] - pair["context_off"]
            ),
        })
    _write_csv(Path(out_dir) / "per_seed_validation.csv", per_seed)

    summary = []
    for method, field in (
        ("context_on", "context_on_validation_success"),
        ("context_off", "context_off_validation_success"),
    ):
        values = [row[field] for row in per_seed]
        summary.append({
            "method": method,
            "n": len(values),
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "sample_sd": statistics.stdev(values),
        })
    differences = [row["paired_difference_on_minus_off"] for row in per_seed]
    mean_difference = statistics.mean(differences)
    margin = (
        float(t.ppf(0.975, df=len(differences) - 1))
        * statistics.stdev(differences)
        / np.sqrt(len(differences))
    )
    contrast = {
        "contrast": "context_on - context_off",
        "n_paired_seeds": len(differences),
        "mean_difference": mean_difference,
        "median_difference": statistics.median(differences),
        "sample_sd_difference": statistics.stdev(differences),
        "confidence_level": 0.95,
        "ci_low": mean_difference - margin,
        "ci_high": mean_difference + margin,
        "interval_method": "paired Student t interval across seed-level differences",
    }
    _write_csv(Path(out_dir) / "summary.csv", summary)
    _write_csv(Path(out_dir) / "paired_difference_95ci.csv", [contrast])
    return per_seed, summary, contrast


def run(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for method in METHODS:
        for seed in SEEDS:
            _train_one(method, seed, out_dir)
    return _summarize(out_dir)


def timing_test():
    budget = 5_000
    checkpoint_every = budget
    timings = {}
    with tempfile.TemporaryDirectory(prefix="full-context-v2-timing-") as out_dir:
        for method in METHODS:
            started = time.perf_counter()
            _train_one(
                method, 0, out_dir, budget=budget,
                checkpoint_every=checkpoint_every,
            )
            wall_seconds = time.perf_counter() - started
            final_row = _read_csv(
                Path(out_dir) / f"{method}_seed00" / "checkpoints.csv"
            )[-1]
            timings[method] = {
                "wall_seconds": wall_seconds,
                "training_seconds": float(final_row["train_seconds_since_start"]),
                "evaluation_seconds": float(
                    final_row["validation_seconds_since_start"]
                ),
            }

    # The short run includes one training segment and one 100-episode
    # validation pass per arm. Estimate 3M training steps and 30 evaluations
    # for each arm (three seeds, ten checkpoints).
    total_seconds = sum(
        (3 * BUDGET)
        * timings[method]["training_seconds"] / budget
        + 30 * timings[method]["evaluation_seconds"]
        for method in METHODS
    )
    print(
        f"Timing test: {budget:,} TRAIN steps plus 100 VALIDATION episodes "
        f"per arm. Context on: {timings['context_on']['wall_seconds']:.1f}s "
        f"(training {timings['context_on']['training_seconds']:.1f}s, "
        f"validation {timings['context_on']['evaluation_seconds']:.1f}s); "
        f"context off: {timings['context_off']['wall_seconds']:.1f}s "
        f"(training {timings['context_off']['training_seconds']:.1f}s, "
        f"validation {timings['context_off']['evaluation_seconds']:.1f}s)."
    )
    print(
        "Estimated total for six 1M-step runs and 60 checkpoint validations: "
        f"{total_seconds / 3600:.2f} hours "
        f"({total_seconds / 60:.1f} minutes), based on this short timing test."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default="diagnostics/full_context_ablation_v2"
    )
    parser.add_argument("--timing-test", action="store_true")
    args = parser.parse_args()
    if args.timing_test:
        timing_test()
        return
    per_seed, summaries, contrast = run(args.out)
    for row in per_seed:
        print(
            f"seed={row['seed']} context_on="
            f"{row['context_on_validation_success']:.3f} context_off="
            f"{row['context_off_validation_success']:.3f} "
            f"diff={row['paired_difference_on_minus_off']:.3f}"
        )
    for row in summaries:
        print(
            f"{row['method']}: mean={row['mean']:.4f} "
            f"median={row['median']:.4f} sample_sd={row['sample_sd']:.4f}"
        )
    print(
        f"context-on minus context-off={contrast['mean_difference']:.4f} "
        f"95% CI [{contrast['ci_low']:.4f}, {contrast['ci_high']:.4f}]"
    )


if __name__ == "__main__":
    main()
