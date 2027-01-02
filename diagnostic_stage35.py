"""Stage 3.5 diagnostics; does not access the TEST split or tune the benchmark."""
import argparse
import csv
import json
import os
import statistics
import time
import traceback
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from agent import Agent, Config, gae
from env import (
    DEFAULT_MAX_STEPS,
    DEFAULT_MIN_PATH_LEN,
    DEFAULT_N_OBSTACLES,
    DEFAULT_SIZE,
    GridWorld,
    TRAIN_SEEDS,
    VALIDATION_SEEDS,
    make_layout,
    shortest_path_len,
    unannounced_layout_stream,
)
from models import RecurrentActorCritic


BUDGET = 200_000
SWITCH_AT = 100_000
EVAL_EVERY = 10_000
ROLLOUT_STEPS = 500
VALIDATION_EPISODES = 100
PLAIN_SEEDS = tuple(range(10))
PILOT_SEEDS = (0, 1, 2)
METHODS = ("plain_ppo", "context_ppo", "recurrent_ppo", "full")
CHECKPOINT_FIELDS = (
    "method", "seed", "step", "nominal_step", "phase", "layout_seed",
    "train_success_100", "train_return_100", "train_entropy_100",
    "train_episode_count", "validation_success", "validation_return",
    "validation_entropy", "validation_episodes", "validation_steps",
    "detector_fire_count", "detector_z", "wall_seconds",
)


def _set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


def _layout_pair(seed):
    return (
        TRAIN_SEEDS[seed % len(TRAIN_SEEDS)],
        TRAIN_SEEDS[(seed + 100) % len(TRAIN_SEEDS)],
    )


def _make_agent(method, seed, env):
    if method == "recurrent_ppo":
        return RecurrentPPO(env.obs_dim, env.N_ACTIONS, seed)
    if method == "plain_ppo":
        preset, context_dim = "ppo", 0
    elif method == "context_ppo":
        preset, context_dim = "ppo", 32
    elif method == "full":
        preset, context_dim = "full", 32
    else:
        raise ValueError(f"Unknown diagnostic method {method!r}")
    cfg = Config.from_preset(
        preset,
        context_dim=context_dim,
        h_dim=64,
        n_steps=ROLLOUT_STEPS,
        epochs=4,
        minibatch=128,
        n_skills=6,
        option_len=10,
    )
    return Agent(cfg, env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS, seed=seed)


class RecurrentPPO:
    """PPO over 16-step windows of raw observations (no skills or context bits)."""
    def __init__(self, obs_dim, n_actions, seed):
        self.obs_dim = obs_dim
        self.model = RecurrentActorCritic(obs_dim, hidden_dim=64, n_actions=n_actions)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=5e-4)
        self.rng = np.random.RandomState(seed)
        self.gamma, self.lam, self.clip = 0.99, 0.95, 0.2
        self.ent_coef, self.epochs, self.minibatch = 0.01, 4, 128
        self.history = deque(maxlen=16)
        self.episode_history = deque(maxlen=100)
        self.episode_entropy = []
        self.obs = None
        self.episode_return = 0.0
        self.total_steps = 0
        self.last_policy_loss = 0.0
        self.last_value_loss = 0.0
        self.last_approx_kl = 0.0
        self.last_episode_length = 0.0
        self.last_clip_fraction = 0.0
        self.last_explained_variance = 0.0

    def _window(self, history, obs):
        sequence = np.zeros((16, self.obs_dim), dtype=np.float32)
        values = list(history) + [np.asarray(obs, dtype=np.float32)]
        values = values[-16:]
        sequence[-len(values):] = values
        return sequence

    def start_episode(self, obs):
        self.obs = obs
        self.history.clear()
        self.episode_return = 0.0
        self.episode_entropy.clear()

    def collect(self, env, n_steps):
        if self.obs is None:
            self.start_episode(env.reset())
        sequences, actions, logps, values = [], [], [], []
        rewards, terminated, episode_end, bootstrap_values, entropies = [], [], [], [], []
        completed = 0
        successes = 0
        episode_lengths = []
        episode_length = 0
        while len(actions) < n_steps:
            sequence = self._window(self.history, self.obs)
            with torch.no_grad():
                logits, value = self.model(torch.as_tensor(sequence).unsqueeze(0))
                distribution = Categorical(logits=logits)
                action = distribution.sample()
                entropy = float(distribution.entropy().item())
                logp = float(distribution.log_prob(action).item())
            next_obs, reward, done, info = env.step(int(action.item()))
            sequences.append(sequence)
            actions.append(int(action.item()))
            logps.append(logp)
            values.append(float(value.item()))
            rewards.append(float(reward))
            truncated = bool(info.get("truncated", False))
            terminated.append(float(done and not truncated))
            episode_end.append(float(done))
            entropies.append(entropy)
            self.episode_entropy.append(entropy)
            self.episode_return += reward
            episode_length += 1
            self.total_steps += 1
            self.history.append(np.asarray(self.obs, dtype=np.float32).copy())
            bootstrap_value = None
            if truncated:
                next_sequence = self._window(self.history, next_obs)
                with torch.no_grad():
                    _, next_value = self.model(
                        torch.as_tensor(next_sequence).unsqueeze(0)
                    )
                bootstrap_value = float(next_value.item())
            bootstrap_values.append(bootstrap_value)
            if done:
                success = float(info["success"])
                episode_lengths.append(episode_length)
                episode_length = 0
                self.episode_history.append((
                    success,
                    float(self.episode_return),
                    float(np.mean(self.episode_entropy)),
                ))
                successes += int(success)
                completed += 1
                self.start_episode(env.reset())
            else:
                self.obs = next_obs
        with torch.no_grad():
            final_sequence = self._window(self.history, self.obs)
            _, last_value = self.model(torch.as_tensor(final_sequence).unsqueeze(0))
        advantages, returns = gae(
            np.asarray(rewards, np.float32),
            np.asarray(values, np.float32),
            np.asarray(terminated, np.float32),
            float(last_value.item()),
            self.gamma,
            self.lam,
            bootstrap_values=bootstrap_values,
            episode_end=np.asarray(episode_end, np.float32),
        )
        return_advantage_std = float(advantages.std())
        return {
            "sequences": np.asarray(sequences, np.float32),
            "actions": np.asarray(actions, np.int64),
            "logps": np.asarray(logps, np.float32),
            "advantages": advantages,
            "returns": returns,
            "advantage_std_pre_norm": return_advantage_std,
            "entropies": np.asarray(entropies, np.float32),
            "completed": completed,
            "completed_episodes": completed,
            "successes": successes,
            "rewards": np.asarray(rewards, np.float32),
            "episode_length": (
                float(np.mean(episode_lengths))
                if episode_lengths else float(episode_length)
            ),
        }

    def update(self, batch):
        states = torch.as_tensor(batch["sequences"])
        actions = torch.as_tensor(batch["actions"], dtype=torch.long)
        old_logps = torch.as_tensor(batch["logps"])
        advantages = torch.as_tensor(batch["advantages"])
        returns = torch.as_tensor(batch["returns"])
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        indices = np.arange(len(actions))
        policy_losses, value_losses, kl_values = [], [], []
        clip_fractions = []
        for _ in range(self.epochs):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), self.minibatch):
                idx = torch.as_tensor(indices[start:start + self.minibatch])
                logits, values = self.model(states[idx])
                distribution = Categorical(logits=logits)
                ratio = (distribution.log_prob(actions[idx]) - old_logps[idx]).exp()
                clip_fractions.append(float(
                    ((ratio.detach() - 1.0).abs() > self.clip).float().mean()
                ))
                kl_values.append(float(
                    (old_logps[idx] - distribution.log_prob(actions[idx])).mean().detach()
                ))
                policy_loss_value = -torch.min(
                    ratio * advantages[idx],
                    ratio.clamp(1 - self.clip, 1 + self.clip) * advantages[idx],
                ).mean()
                value_loss_value = F.mse_loss(values, returns[idx])
                policy_losses.append(float(policy_loss_value.detach()))
                value_losses.append(float(value_loss_value.detach()))
                policy_loss = -torch.min(
                    ratio * advantages[idx],
                    ratio.clamp(1 - self.clip, 1 + self.clip) * advantages[idx],
                ).mean()
                loss = (
                    policy_loss
                    + 0.5 * F.mse_loss(values, returns[idx])
                    - self.ent_coef * distribution.entropy().mean()
                )
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()
        self.last_policy_loss = (
            float(np.mean(policy_losses)) if policy_losses else 0.0
        )
        self.last_value_loss = (
            float(np.mean(value_losses)) if value_losses else 0.0
        )
        self.last_approx_kl = (
            float(np.mean(kl_values)) if kl_values else 0.0
        )
        self.last_clip_fraction = (
            float(np.mean(clip_fractions)) if clip_fractions else 0.0
        )
        with torch.no_grad():
            _, predicted_values = self.model(states)
            predicted = predicted_values.detach().cpu().numpy()
            target = returns.detach().cpu().numpy()
            variance = float(np.var(target))
            self.last_explained_variance = (
                1.0 - float(np.var(target - predicted)) / variance
                if variance > 1e-12 else 0.0
            )
        return float(np.mean(batch["entropies"]))


def _layout_cadence_stream(base_env, seeds, cadence):
    if cadence not in {"rollout", "episode"}:
        raise ValueError(f"Unknown layout cadence: {cadence!r}")
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("At least one TRAIN layout seed is required")
    state = {
        "index": 0,
        "has_reset": False,
        "used_layouts": [],
    }

    def advance():
        state["index"] = (state["index"] + 1) % len(seeds)
        base_env.set_layout(seeds[state["index"]])

    class EnvironmentView:
        def reset(self):
            if cadence == "episode" and state["has_reset"]:
                advance()
            state["has_reset"] = True
            return base_env.reset()

        def step(self, action):
            current_seed = seeds[state["index"]]
            if not state["used_layouts"] or state["used_layouts"][-1] != current_seed:
                state["used_layouts"].append(current_seed)
            return base_env.step(action)

    def begin_rollout():
        state["used_layouts"] = []
        if cadence == "rollout" and state["has_reset"]:
            advance()
            return base_env.reset()
        return None

    return EnvironmentView(), state, begin_rollout


def _evaluation_metrics(method_agent, method, episodes=VALIDATION_EPISODES):
    torch_state = torch.get_rng_state().clone()
    numpy_state = np.random.get_state()
    if method == "recurrent_ppo":
        successes, returns, entropies, steps = [], [], [], 0
        try:
            for layout_seed in VALIDATION_SEEDS:
                env = GridWorld(seed=layout_seed, split="validation")
                for _ in range(episodes // len(VALIDATION_SEEDS)):
                    history = deque(maxlen=16)
                    obs = env.reset()
                    episode_return = 0.0
                    for _ in range(env.max_steps):
                        sequence = method_agent._window(history, obs)
                        with torch.no_grad():
                            logits, _ = method_agent.model(
                                torch.as_tensor(sequence).unsqueeze(0)
                            )
                            distribution = Categorical(logits=logits)
                            action = distribution.sample()
                            entropies.append(float(distribution.entropy().item()))
                        next_obs, reward, done, info = env.step(int(action.item()))
                        steps += 1
                        episode_return += reward
                        history.append(np.asarray(obs, dtype=np.float32).copy())
                        obs = next_obs
                        if done:
                            successes.append(float(info["success"]))
                            returns.append(float(episode_return))
                            break
        finally:
            torch.set_rng_state(torch_state)
            np.random.set_state(numpy_state)
    else:
        agent = method_agent
        agent_rng_state = agent.rng.get_state()
        context_history = list(agent.context_history)
        successes, returns, entropies, steps = [], [], [], 0
        try:
            for layout_seed in VALIDATION_SEEDS:
                env = GridWorld(seed=layout_seed, split="validation")
                for _ in range(episodes // len(VALIDATION_SEEDS)):
                    agent.reset_context()
                    obs = env.reset()
                    z = 0
                    episode_return = 0.0
                    for t in range(env.max_steps):
                        if agent.cfg.use_hier and t % agent.cfg.option_len == 0:
                            z = agent.select_skill_eval(obs)
                        with torch.no_grad():
                            h = agent.enc(agent.T(obs))
                            state = torch.cat([h, agent.current_context()])
                            logits, _ = agent.ac(state, agent.zoh(z))
                            distribution = Categorical(logits=logits)
                            action = distribution.sample()
                            entropies.append(float(distribution.entropy().item()))
                        next_obs, reward, done, info = env.step(int(action.item()))
                        agent.observe_context_transition(obs, int(action.item()))
                        obs = next_obs
                        steps += 1
                        episode_return += reward
                        if done:
                            successes.append(float(info["success"]))
                            returns.append(float(episode_return))
                            break
        finally:
            agent.rng.set_state(agent_rng_state)
            agent.context_history.clear()
            agent.context_history.extend(context_history)
            torch.set_rng_state(torch_state)
            np.random.set_state(numpy_state)
    if len(successes) != episodes:
        raise RuntimeError(f"Expected {episodes} validation episodes, got {len(successes)}")
    return {
        "validation_success": float(np.mean(successes)),
        "validation_return": float(np.mean(returns)),
        "validation_entropy": float(np.mean(entropies)),
        "validation_episodes": len(successes),
        "validation_steps": steps,
    }


def _recent_training_metrics(method_agent):
    episodes = list(method_agent.episode_history)
    if len(episodes) < 100:
        raise RuntimeError(
            f"Only {len(episodes)} training episodes completed; need at least 100"
        )
    recent = episodes[-100:]
    return {
        "train_success_100": float(np.mean([row[0] for row in recent])),
        "train_return_100": float(np.mean([row[1] for row in recent])),
        "train_entropy_100": float(np.mean([row[2] for row in recent])),
        "train_episode_count": len(recent),
    }


def _append_csv(path, fields, row):
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def _collect_and_update(method_agent, method, env, remaining):
    target = min(ROLLOUT_STEPS, remaining)
    if method == "recurrent_ppo":
        batch = method_agent.collect(env, target)
        entropy = method_agent.update(batch)
        selected_skills = []
    else:
        method_agent.cfg.n_steps = target
        batch, rollout, stats = method_agent.collect(
            env,
            stop_at_limit=(target == remaining),
        )
        stats = method_agent.update(batch, rollout, stats)
        entropy = stats["action_entropy"]
        selected_skills = rollout["z"]
    return batch, entropy, selected_skills


def _run_method(method, seed, budget, out_dir, checkpoint_rows):
    _set_seed(seed)
    train_seeds = _layout_pair(seed)
    base_env = GridWorld(seed=train_seeds[0], split="train")
    env, stream_state = unannounced_layout_stream(
        base_env, train_seeds[1], SWITCH_AT
    )
    method_agent = _make_agent(method, seed, base_env)
    layout_details = {}
    for layout_seed in train_seeds:
        grid, goal = make_layout(layout_seed)
        layout_details[layout_seed] = {
            "goal": goal,
            "shortest_path": shortest_path_len(grid, base_env.start, goal),
        }
    start_time = time.perf_counter()
    next_checkpoint = EVAL_EVERY
    phase, switch_time = 0, None
    skill_action_counts = np.zeros(method_agent.K if method == "full" else 0, dtype=np.int64)
    skill_decision_counts = np.zeros_like(skill_action_counts)
    last_validation = None
    while method_agent.total_steps < budget:
        current_step = method_agent.total_steps
        remaining = budget - current_step
        batch, _, selected_skills = _collect_and_update(
            method_agent, method, env, remaining
        )
        if method == "full":
            skill_action_counts += np.bincount(
                batch["z"], minlength=len(skill_action_counts)
            )
            skill_decision_counts += np.bincount(
                selected_skills, minlength=len(skill_decision_counts)
            )
        step = method_agent.total_steps
        if stream_state["actual_switch_step"] is not None and phase == 0:
            phase = 1
            switch_time = stream_state["actual_switch_step"]

        if step >= next_checkpoint or step == budget:
            training = _recent_training_metrics(method_agent)
            last_validation = _evaluation_metrics(method_agent, method)
            row = {
                "method": method,
                "seed": seed,
                "step": step,
                "nominal_step": next_checkpoint,
                "phase": phase,
                "layout_seed": train_seeds[phase],
                **training,
                **last_validation,
                "detector_fire_count": (
                    len(method_agent.detector.fire_steps)
                    if method != "recurrent_ppo" else 0
                ),
                "detector_z": (
                    method_agent.detector.last_z
                    if method != "recurrent_ppo" else 0.0
                ),
                "wall_seconds": time.perf_counter() - start_time,
            }
            checkpoint_rows.append(row)
            _append_csv(
                os.path.join(out_dir, "checkpoints.csv"),
                CHECKPOINT_FIELDS,
                row,
            )
            print(
                f"[{method} seed={seed}] steps={step} "
                f"train100={training['train_success_100']:.3f} "
                f"valid={last_validation['validation_success']:.3f} "
                f"entropy={training['train_entropy_100']:.3f}",
                flush=True,
            )
            while next_checkpoint <= step:
                next_checkpoint += EVAL_EVERY
    detector_fires = (
        list(method_agent.detector.fire_steps)
        if method != "recurrent_ppo" else []
    )
    if switch_time is None:
        raise RuntimeError("Scheduled switch was not applied within the run")
    post_switch_fires = [step for step in detector_fires if step > switch_time]
    false_alarms = sum(step <= switch_time for step in detector_fires)
    row = {
        "method": method,
        "seed": seed,
        "steps": method_agent.total_steps,
        "train_layout_seed_0": train_seeds[0],
        "train_layout_seed_1": train_seeds[1],
        "train_goal_0": json.dumps(layout_details[train_seeds[0]]["goal"]),
        "train_goal_1": json.dumps(layout_details[train_seeds[1]]["goal"]),
        "train_shortest_path_0": layout_details[train_seeds[0]]["shortest_path"],
        "train_shortest_path_1": layout_details[train_seeds[1]]["shortest_path"],
        "switch_time": switch_time,
        "final_train_success_100": _recent_training_metrics(method_agent)["train_success_100"],
        "final_train_return_100": _recent_training_metrics(method_agent)["train_return_100"],
        "final_train_entropy_100": _recent_training_metrics(method_agent)["train_entropy_100"],
        "final_validation_success": last_validation["validation_success"],
        "final_validation_return": last_validation["validation_return"],
        "final_validation_entropy": last_validation["validation_entropy"],
        "detector_fires": json.dumps(detector_fires),
        "false_alarms_before_switch": false_alarms if method == "full" else "",
        "false_alarms_per_10000_stable_steps": (
            false_alarms / (switch_time / 10000.0) if method == "full" else ""
        ),
        "detected_after_switch": int(bool(post_switch_fires)) if method == "full" else "",
        "detection_delay": (
            post_switch_fires[0] - switch_time if post_switch_fires and method == "full" else ""
        ),
        "skill_usage": json.dumps({
            "low_level_action_steps": skill_action_counts.tolist(),
            "high_level_option_selections": skill_decision_counts.tolist(),
        }),
        "wall_seconds": time.perf_counter() - start_time,
    }
    return row, method_agent, env


def _skill_behavior(agent, seed, action_counts, selection_counts):
    env = GridWorld(seed=VALIDATION_SEEDS[0], split="validation")
    rng = np.random.RandomState(seed + 31337)
    cells = [position for position in env.free_cells() if position != env.goal]
    starts = [cells[i] for i in rng.choice(len(cells), min(40, len(cells)), replace=False)]
    torch_state = torch.get_rng_state().clone()
    agent_rng_state = agent.rng.get_state()
    context_history = list(agent.context_history)
    rows = []
    displacement_by_skill = []
    try:
        for skill in range(agent.K):
            displacements = []
            for start in starts:
                agent.reset_context()
                obs = env.reset(start)
                for _ in range(agent.cfg.option_len):
                    action = agent.act_eval(obs, skill)
                    next_obs, _, done, _ = env.step(action)
                    agent.observe_context_transition(obs, action)
                    obs = next_obs
                    if done:
                        break
                delta = env.pos - np.asarray(start)
                displacements.append(delta.astype(np.float32))
            displacement_by_skill.append(np.asarray(displacements))
            rows.append({
                "skill": skill,
                "n_starts": len(starts),
                "mean_dx": float(np.mean(displacements, axis=0)[0]),
                "mean_dy": float(np.mean(displacements, axis=0)[1]),
                "mean_displacement": float(np.mean(np.linalg.norm(displacements, axis=1))),
            })
    finally:
        agent.rng.set_state(agent_rng_state)
        agent.context_history.clear()
        agent.context_history.extend(context_history)
        torch.set_rng_state(torch_state)
    rows_by_skill = {row["skill"]: row for row in rows}
    for skill, values in enumerate(displacement_by_skill):
        rows_by_skill[skill]["selection_count"] = int(selection_counts[skill])
        rows_by_skill[skill]["action_step_count"] = int(action_counts[skill])
    pairwise = {skill: [] for skill in range(agent.K)}
    for left in range(agent.K):
        for right in range(left + 1, agent.K):
            distance = float(np.linalg.norm(
                displacement_by_skill[left].mean(0) - displacement_by_skill[right].mean(0)
            ))
            pairwise[left].append(distance)
            pairwise[right].append(distance)
    for skill, row in enumerate(rows):
        row["nearest_skill_mean_displacement"] = min(pairwise[skill], default=0.0)
        row["skills_differ"] = int(row["nearest_skill_mean_displacement"] >= 1.0)
    return rows


def _layout_manifest(seeds):
    rows = []
    all_seeds = sorted(set(
        list(seeds)
        + [seed for run_seed in seeds for seed in _layout_pair(run_seed)]
        + list(VALIDATION_SEEDS)
    ))
    for seed in all_seeds:
        split = "validation" if seed in VALIDATION_SEEDS else "train"
        grid, goal = make_layout(seed)
        start = (1, (DEFAULT_SIZE - 1) // 2)
        rows.append({
            "split": split,
            "layout_seed": seed,
            "size": DEFAULT_SIZE,
            "obstacles": DEFAULT_N_OBSTACLES,
            "min_path_len": DEFAULT_MIN_PATH_LEN,
            "max_steps": DEFAULT_MAX_STEPS,
            "goal_x": goal[0],
            "goal_y": goal[1],
            "start_x": start[0],
            "start_y": start[1],
            "shortest_path": shortest_path_len(grid, start, goal),
        })
    return rows


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summaries(per_seed_rows):
    metrics = (
        "final_train_success_100", "final_train_return_100", "final_train_entropy_100",
        "final_validation_success", "final_validation_return", "final_validation_entropy",
        "switch_time", "false_alarms_before_switch",
        "false_alarms_per_10000_stable_steps", "detected_after_switch",
        "detection_delay", "wall_seconds",
    )
    rows = []
    for method in METHODS:
        method_rows = [row for row in per_seed_rows if row["method"] == method]
        for metric in metrics:
            values = []
            for row in method_rows:
                value = row.get(metric, "")
                if value not in ("", None):
                    values.append(float(value))
            if not values:
                continue
            rows.append({
                "method": method,
                "metric": metric,
                "n": len(values),
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
            })
    return rows


def run_full(out_dir, budget=BUDGET):
    os.makedirs(out_dir, exist_ok=True)
    paths = [
        os.path.join(out_dir, name)
        for name in ("checkpoints.csv", "per_seed.csv", "summary.csv", "failures.csv")
    ]
    if any(os.path.exists(path) for path in paths):
        raise FileExistsError(f"Diagnostic outputs already exist in {out_dir}")
    checkpoint_rows, per_seed_rows, failures = [], [], []
    run_plan = [("plain_ppo", seed) for seed in PLAIN_SEEDS]
    run_plan.extend(
        (method, seed)
        for method in ("context_ppo", "recurrent_ppo", "full")
        for seed in PILOT_SEEDS
    )
    for method, seed in run_plan:
        try:
            row, agent, _ = _run_method(method, seed, budget, out_dir, checkpoint_rows)
            per_seed_rows.append(row)
            _append_csv(
                os.path.join(out_dir, "per_seed.csv"),
                list(row),
                row,
            )
            if method == "full":
                usage = json.loads(row["skill_usage"])
                behavior = _skill_behavior(
                    agent,
                    seed,
                    usage["low_level_action_steps"],
                    usage["high_level_option_selections"],
                )
                for skill_row in behavior:
                    skill_row.update(method=method, seed=seed)
                with open(os.path.join(out_dir, "skill_behavior.csv"), "a", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(behavior[0]))
                    if stream.tell() == 0:
                        writer.writeheader()
                    writer.writerows(behavior)
        except Exception as exc:
            failure = {
                "method": method,
                "seed": seed,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            failures.append(failure)
            print(f"[FAILED {method} seed={seed}] {failure['error']}", flush=True)
            _append_csv(
                os.path.join(out_dir, "failures.csv"),
                ["method", "seed", "error", "traceback"],
                failure,
            )
    _write_csv(os.path.join(out_dir, "summary.csv"), _summaries(per_seed_rows))
    _write_csv(
        os.path.join(out_dir, "layout_manifest.csv"),
        _layout_manifest(PLAIN_SEEDS),
    )
    _write_report(out_dir, per_seed_rows, failures, budget)
    print(f"stage35_results={os.path.abspath(out_dir)} completed={len(per_seed_rows)} failures={len(failures)}")


def _write_report(out_dir, rows, failures, budget):
    methods = {
        "plain_ppo": "Raw 52-D observations; no context encoder, ICM, skills, EWC, or replay.",
        "context_ppo": "PPO plus 16-step self-supervised context encoder; no ICM, skills, EWC, or replay.",
        "recurrent_ppo": "GRU over a 16-observation raw-state window; no context bit, ICM, skills, EWC, or replay.",
        "full": "Adaptive hierarchical preset; ICM, DIAYN skills, context encoder, count novelty, EWC.",
    }
    with open(os.path.join(out_dir, "REPORT.md"), "w", encoding="utf-8") as stream:
        stream.write("# Stage 3.5 diagnostic\n\n")
        stream.write(
            f"Budget: {budget:,} training environment steps per run. The 10 plain-PPO "
            f"stability runs also supply the three plain-PPO pilot seeds. Pilot methods use "
            f"seeds {PILOT_SEEDS}, matching the plain-PPO runs. Each run uses the same "
            "seed-specific TRAIN layouts, with one unannounced switch requested at 100,000 "
            "steps and applied at the next natural episode boundary. Validation uses 100 "
            "sampled-action episodes across all 50 VALIDATION layouts at each 10,000-step "
            f"checkpoint. Frozen benchmark parameters remain size={DEFAULT_SIZE}, "
            f"obstacles={DEFAULT_N_OBSTACLES}, minimum_path={DEFAULT_MIN_PATH_LEN}, "
            f"max_steps={DEFAULT_MAX_STEPS}. No TEST layouts are generated or inspected.\n\n"
        )
        manifest = _layout_manifest(PLAIN_SEEDS)
        train_goals = {
            (row["goal_x"], row["goal_y"])
            for row in manifest if row["split"] == "train"
        }
        validation_goals = {
            (row["goal_x"], row["goal_y"])
            for row in manifest if row["split"] == "validation"
        }
        stream.write(
            f"Training goal positions vary across {len(train_goals)} distinct cells "
            f"among {sum(row['split'] == 'train' for row in manifest)} used TRAIN layouts; "
            f"VALIDATION goals use {len(validation_goals)} distinct cells across "
            f"{sum(row['split'] == 'validation' for row in manifest)} layouts. Sparse "
            "episode return equals binary success in this environment.\n\n"
        )
        plain = [row for row in rows if row["method"] == "plain_ppo"]
        if plain:
            final_success = np.asarray(
                [float(row["final_validation_success"]) for row in plain],
                dtype=np.float64,
            )
            path_lengths = np.asarray([
                (float(row["train_shortest_path_0"])
                 + float(row["train_shortest_path_1"])) / 2
                for row in plain
            ])
            path_range = (float(path_lengths.min()), float(path_lengths.max()))
            correlation = (
                float(np.corrcoef(path_lengths, final_success)[0, 1])
                if np.std(path_lengths) > 0 and np.std(final_success) > 0
                else None
            )
            stream.write(
                f"Plain PPO final validation success across {len(plain)} seeds has "
                f"sample SD={statistics.stdev(final_success):.4f}; the seed-specific "
                f"two-layout mean shortest-path range is {path_range[0]:.1f}–"
                f"{path_range[1]:.1f}. Exploratory Pearson r between mean TRAIN path "
                f"length and final validation success: "
                f"{'not defined' if correlation is None else f'{correlation:.3f}'}. "
                "Because initialization/action randomness and TRAIN layouts both vary by "
                "seed, this design cannot causally separate their contributions.\n\n"
            )
        stream.write("## Information access audit\n\n")
        stream.write(
            "All four methods receive the same 52-D observation and sparse reward. No "
            "method receives a layout ID, privileged observation context bit, scenario "
            "label, or external switch flag. Context-enabled methods receive only their "
            "learned latent context from observation/action history. Switch timing is "
            "retained by the runner only for offline scoring. The "
            "adaptive controller's new-position signal is computed from positions observed "
            "by the agent; training no longer reads the environment's complete grid or "
            "global visit map. Policy evaluation uses sampled actions; it restores the "
            "training Torch/NumPy/agent RNG states.\n\n"
        )
        stream.write("## Methods\n\n")
        for method, description in methods.items():
            stream.write(f"- **{method}:** {description}\n")
        stream.write("\n## Per-seed results\n\n")
        stream.write("| Method | Seed | Final train success (last 100) | Final validation success | Validation return | Train entropy | Switch step | Detector fires | Detection delay | False alarms / 10k |\n")
        stream.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            stream.write(
                f"| {row['method']} | {row['seed']} | "
                f"{row['final_train_success_100']:.3f} | "
                f"{row['final_validation_success']:.3f} | "
                f"{row['final_validation_return']:.3f} | "
                f"{row['final_train_entropy_100']:.3f} | "
                f"{row['switch_time']} | {row['detector_fires']} | "
                f"{row['detection_delay']} | "
                f"{('N/A' if row['false_alarms_per_10000_stable_steps'] == '' else format(float(row['false_alarms_per_10000_stable_steps']), '.3f'))} |\n"
            )
        stream.write("\n## Across-seed summary\n\n")
        stream.write("| Method | Metric | n | Mean | Median | Sample SD |\n|---|---|---:|---:|---:|---:|\n")
        for summary in _summaries(rows):
            stream.write(
                f"| {summary['method']} | {summary['metric']} | {summary['n']} | "
                f"{summary['mean']:.4f} | {summary['median']:.4f} | "
                f"{summary['sample_std']:.4f} |\n"
            )
        stream.write(
            "\nSkill counts distinguish low-level action steps from high-level option selections. "
            "`skill_behavior.csv` compares mean displacements from the same held-out starts; "
            "skills are marked behaviorally distinguishable when their nearest peer differs "
            "by at least one cell in mean displacement. These are exploratory measures.\n\n"
            "`summary.csv` reports n, mean, median and sample standard deviation for each numeric metric.\n"
        )
        stream.write(
            "\n## Deviations and limitations\n\n"
            "- The three plain-PPO pilot runs reuse seeds 0–2 from the ten-seed stability set; they are not rerun.\n"
            "- The four pilot methods use 200,000 total steps each; full-model skill discovery is learned within this budget, with no separate pretraining allocation.\n"
            "- The diagnostic uses one requested switch at 100,000 steps, applied at the next natural episode boundary. The actual transition step is logged and used only for offline detector scoring; this is not Stage 4's five-phase stream.\n"
            "- An initial run attempt was stopped after source audit found that its collector API received a switch-specific rollout-stop flag. Its partial checkpoints are excluded; the final runner changes layouts behind ordinary environment resets and sends no switch-specific argument to any learner.\n"
            "- Evaluation uses sampled actions. Sparse returns are identical to binary success here, so they are not independent performance evidence.\n"
            "- The pilot has three seeds per non-plain method and is descriptive, not a significance test. All failures and tracebacks are in `failures.csv` when present.\n"
        )
        stream.write(f"\nFailures recorded: {len(failures)}. See `failures.csv` for tracebacks.\n")


def _run_short(method, seed, steps):
    _set_seed(seed)
    train_seed = _layout_pair(seed)[0]
    env = GridWorld(seed=train_seed, split="train")
    agent = _make_agent(method, seed, env)
    started = time.perf_counter()
    while agent.total_steps < steps:
        _collect_and_update(agent, method, env, steps - agent.total_steps)
    train_seconds = time.perf_counter() - started
    evaluation_started = time.perf_counter()
    evaluation = _evaluation_metrics(agent, method)
    evaluation_seconds = time.perf_counter() - evaluation_started
    return {
        "method": method,
        "timing_steps": agent.total_steps,
        "training_seconds": train_seconds,
        "training_steps_per_second": agent.total_steps / train_seconds,
        "validation_episodes": evaluation["validation_episodes"],
        "validation_seconds": evaluation_seconds,
        "validation_episodes_per_second": evaluation["validation_episodes"] / evaluation_seconds,
    }


def run_timing(out_dir, timing_steps=5000, budget=BUDGET):
    if timing_steps < ROLLOUT_STEPS:
        raise ValueError(f"timing_steps must be at least {ROLLOUT_STEPS}")
    os.makedirs(out_dir, exist_ok=True)
    runs_per_method = {
        "plain_ppo": len(PLAIN_SEEDS),
        "context_ppo": len(PILOT_SEEDS),
        "recurrent_ppo": len(PILOT_SEEDS),
        "full": len(PILOT_SEEDS),
    }
    rows = [_run_short(method, 0, timing_steps) for method in METHODS]
    estimated_training = sum(
        row["training_seconds"] * budget / row["timing_steps"] * runs_per_method[row["method"]]
        for row in rows
    )
    estimated_evaluation = sum(
        row["validation_seconds"] * (budget // EVAL_EVERY)
        * runs_per_method[row["method"]]
        for row in rows
    )
    result = {
        "timing_rows": rows,
        "runs_per_method": runs_per_method,
        "budget_per_run": budget,
        "validation_evaluations_per_run": budget // EVAL_EVERY,
        "estimated_training_seconds": estimated_training,
        "estimated_validation_seconds": estimated_evaluation,
        "estimated_total_seconds": estimated_training + estimated_evaluation,
        "estimated_total_hours": (estimated_training + estimated_evaluation) / 3600.0,
        "assumptions": (
            "Linear extrapolation from 5,000 training steps and one 100-episode "
            "validation pass per method; excludes small final skill-behaviour probes."
        ),
    }
    with open(os.path.join(out_dir, "timing_estimate.json"), "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    for row in rows:
        print(
            f"timing {row['method']}: {row['training_steps_per_second']:.1f} train steps/s, "
            f"{row['validation_episodes_per_second']:.1f} validation episodes/s"
        )
    print(
        f"estimated_total_hours={result['estimated_total_hours']:.2f} "
        f"training_hours={estimated_training / 3600.0:.2f} "
        f"validation_hours={estimated_evaluation / 3600.0:.2f}"
    )


def run_layout_cadence(out_dir, budget=BUDGET, seeds=PILOT_SEEDS):
    if budget <= 0:
        raise ValueError("budget must be positive")
    os.makedirs(out_dir, exist_ok=True)
    output_names = ("rollouts.csv", "per_seed.csv", "summary.csv", "REPORT.md")
    if any(os.path.exists(os.path.join(out_dir, name)) for name in output_names):
        raise FileExistsError(f"Layout-cadence outputs already exist in {out_dir}")

    rollout_rows, per_seed_rows = [], []
    for cadence in ("rollout", "episode"):
        for seed in seeds:
            _set_seed(seed)
            layout_order = np.random.RandomState(seed + 3701).permutation(TRAIN_SEEDS)
            base_env = GridWorld(seed=int(layout_order[0]), split="train")
            env, stream_state, begin_rollout = _layout_cadence_stream(
                base_env, layout_order, cadence
            )
            agent = _make_agent("plain_ppo", seed, base_env)
            aggregate_successes = 0
            aggregate_episodes = 0
            started = time.perf_counter()
            rollout_index = 0
            while agent.total_steps < budget:
                restart_obs = begin_rollout()
                if restart_obs is not None:
                    agent.start_episode(restart_obs)
                remaining = budget - agent.total_steps
                target = min(ROLLOUT_STEPS, remaining)
                finish_episode = remaining > ROLLOUT_STEPS + DEFAULT_MAX_STEPS
                agent.cfg.n_steps = target
                batch, rollout, stats = agent.collect(
                    env,
                    stop_at_limit=not finish_episode,
                    stop_at_episode_end=finish_episode,
                )
                stats = agent.update(batch, rollout, stats)
                aggregate_successes += stats["successes"]
                aggregate_episodes += stats["completed_episodes"]
                layouts = [
                    int(layout)
                    for layout in dict.fromkeys(stream_state["used_layouts"])
                ]
                row = {
                    "cadence": cadence,
                    "seed": seed,
                    "rollout": rollout_index,
                    "environment_steps": len(batch["obs"]),
                    "total_steps": agent.total_steps,
                    "layout_count": len(layouts),
                    "layouts_used": json.dumps(layouts),
                    "successes": stats["successes"],
                    "episodes_completed": stats["completed_episodes"],
                    "success_rate": stats["succ"],
                    "advantage_std_pre_norm": stats["advantage_std_pre_norm"],
                    "entropy": stats["action_entropy"],
                }
                rollout_rows.append(row)
                _append_csv(
                    os.path.join(out_dir, "rollouts.csv"),
                    list(row),
                    row,
                )
                rollout_index += 1
            final_validation = _evaluation_metrics(
                agent, "plain_ppo", episodes=VALIDATION_EPISODES
            )
            recent = list(agent.episode_history)
            row = {
                "cadence": cadence,
                "seed": seed,
                "steps": agent.total_steps,
                "training_episodes": aggregate_episodes,
                "training_successes": aggregate_successes,
                "training_success_rate": (
                    aggregate_successes / aggregate_episodes
                    if aggregate_episodes else float("nan")
                ),
                "final_100_train_success": float(np.mean(
                    [episode[0] for episode in recent[-100:]]
                )) if recent else float("nan"),
                "mean_advantage_std_pre_norm": float(np.mean([
                    item["advantage_std_pre_norm"] for item in rollout_rows
                    if item["cadence"] == cadence and item["seed"] == seed
                ])),
                "mean_rollout_entropy": float(np.mean([
                    item["entropy"] for item in rollout_rows
                    if item["cadence"] == cadence and item["seed"] == seed
                ])),
                "validation_success": final_validation["validation_success"],
                "validation_return": final_validation["validation_return"],
                "wall_seconds": time.perf_counter() - started,
            }
            per_seed_rows.append(row)
            _append_csv(
                os.path.join(out_dir, "per_seed.csv"),
                list(row),
                row,
            )
            print(
                f"[layout cadence={cadence} seed={seed}] "
                f"train={row['training_success_rate']:.3f} "
                f"validation={row['validation_success']:.3f} "
                f"steps={agent.total_steps}",
                flush=True,
            )

    summary_rows = []
    metrics = (
        "training_success_rate", "final_100_train_success",
        "mean_advantage_std_pre_norm", "mean_rollout_entropy",
        "validation_success", "validation_return", "wall_seconds",
    )
    for cadence in ("rollout", "episode"):
        for metric in metrics:
            values = [float(row[metric]) for row in per_seed_rows
                      if row["cadence"] == cadence]
            summary_rows.append({
                "cadence": cadence,
                "metric": metric,
                "n": len(values),
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
            })
    _write_csv(os.path.join(out_dir, "summary.csv"), summary_rows)
    _write_layout_cadence_report(
        os.path.join(out_dir, "REPORT.md"), budget, per_seed_rows,
        summary_rows, rollout_rows,
    )
    print(
        f"layout_cadence_results={os.path.abspath(out_dir)} "
        f"runs={len(per_seed_rows)} rollouts={len(rollout_rows)}",
        flush=True,
    )


def _write_layout_cadence_report(path, budget, per_seed_rows, summary_rows,
                                 rollout_rows):
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("# TRAIN layout-cadence diagnostic\n\n")
        stream.write(
            f"Plain PPO, {budget:,} training environment steps per run, same three "
            f"seeds ({', '.join(map(str, PILOT_SEEDS))}) under both schedules. "
            "The rollout schedule keeps one TRAIN layout fixed for a rollout and "
            "changes it between rollouts; the episode schedule draws a new TRAIN "
            "layout after every episode. Both use the frozen benchmark parameters "
            f"({DEFAULT_SIZE}x{DEFAULT_SIZE}, {DEFAULT_N_OBSTACLES} obstacles, "
            f"minimum path {DEFAULT_MIN_PATH_LEN}, max steps {DEFAULT_MAX_STEPS}). "
            "Validation is reported separately over all 50 VALIDATION layouts. "
            "No TEST layouts are generated or inspected.\n\n"
        )
        stream.write(
            "Per-rollout logging records completed-episode successes, pre-normalization "
            "advantage standard deviation, and sampled-action entropy. The policy "
            "receives only reset/step access and raw observations; layout identifiers "
            "are retained only by the external diagnostic logger.\n\n"
        )
        stream.write("## Per-seed results\n\n")
        stream.write(
            "| Cadence | Seed | Train success | Last-100 train success | "
            "Validation success | Mean pre-norm advantage SD | Mean entropy | Steps |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|\n"
        )
        for row in per_seed_rows:
            stream.write(
                f"| {row['cadence']} | {row['seed']} | "
                f"{row['training_success_rate']:.3f} | "
                f"{row['final_100_train_success']:.3f} | "
                f"{row['validation_success']:.3f} | "
                f"{row['mean_advantage_std_pre_norm']:.4f} | "
                f"{row['mean_rollout_entropy']:.4f} | {row['steps']} |\n"
            )
        stream.write("\n## Across-seed summary\n\n")
        stream.write(
            "| Cadence | Metric | n | Mean | Median | Sample SD |\n"
            "|---|---|---:|---:|---:|---:|\n"
        )
        for row in summary_rows:
            stream.write(
                f"| {row['cadence']} | {row['metric']} | {row['n']} | "
                f"{row['mean']:.4f} | {row['median']:.4f} | "
                f"{row['sample_std']:.4f} |\n"
            )
        violations = [
            row for row in rollout_rows
            if row["cadence"] == "rollout" and row["layout_count"] != 1
        ]
        stream.write(
            f"\nRollouts logged: {len(rollout_rows)}. One-layout-per-rollout "
            f"violations: {len(violations)}. Per-rollout data are in `rollouts.csv`.\n"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="diagnostics/stage3_5")
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--timing-steps", type=int, default=5000)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--layout-cadence", action="store_true")
    args = parser.parse_args()
    if args.timing_only:
        run_timing(args.out, args.timing_steps, args.budget)
    elif args.layout_cadence:
        run_layout_cadence(args.out, args.budget)
    else:
        run_full(args.out, args.budget)


if __name__ == "__main__":
    main()
