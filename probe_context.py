"""Measure how much layout identity is linearly decodable from learned context."""
import argparse
import json
import os

import numpy as np
import torch

from agent import Agent, Config
from context_analysis import linear_probe_accuracy
from env import GridWorld, VALIDATION_SEEDS


def collect_contexts(agent, seeds, episodes=5):
    train_contexts, train_labels = [], []
    test_contexts, test_labels = [], []
    for seed in seeds:
        env = GridWorld(seed=seed, split="validation")
        for episode in range(episodes):
            agent.reset_context()
            obs = env.reset()
            z = 0
            contexts = []
            for step in range(env.max_steps):
                contexts.append(agent.current_context().numpy().copy())
                if agent.cfg.use_hier and step % agent.cfg.option_len == 0:
                    z = agent.select_skill_eval(obs)
                action = agent.act_eval(obs, z)
                next_obs, _, done, _ = env.step(action)
                agent.observe_context_transition(obs, action)
                obs = next_obs
                if done:
                    break
            if episode == episodes - 1:
                test_contexts.extend(contexts)
                test_labels.extend([seed] * len(contexts))
            else:
                train_contexts.extend(contexts)
                train_labels.extend([seed] * len(contexts))
    return (
        np.asarray(train_contexts, dtype=np.float32),
        np.asarray(train_labels),
        np.asarray(test_contexts, dtype=np.float32),
        np.asarray(test_labels),
    )


def main(run, layouts=50, episodes=5):
    with open(os.path.join(run, "config.json"), encoding="utf-8") as stream:
        cfg = Config(**json.load(stream))
    env = GridWorld()
    agent = Agent(cfg, env.obs_dim, env.N_ACTIONS, env.N_SCENARIOS)
    state = torch.load(os.path.join(run, "model.pt"), map_location="cpu")
    if "env_context" not in state:
        raise ValueError("Checkpoint has no trained environment-context encoder")
    agent.load_state_dict(state)
    data = collect_contexts(agent, VALIDATION_SEEDS[:layouts], episodes)
    result = linear_probe_accuracy(*data)
    print(
        f"linear_probe_accuracy={result['accuracy']:.4f} "
        f"chance_level={result['chance_level']:.4f} "
        f"distinct_layouts={result['n_layouts']} "
        f"balanced_samples_per_layout="
        f"{result['train_samples_per_layout']}/{result['test_samples_per_layout']} "
        f"split=validation train_episodes={episodes - 1} test_episodes=1"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--layouts", type=int, default=50)
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()
    main(args.run, args.layouts, args.episodes)
