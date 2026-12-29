import unittest
from collections import Counter

from benchmark_v2 import _V2EpisodeStream
from benchmark_v2_followup import ScriptedExplorer
from env import (
    GridWorld,
    GridWorldV2,
    TRAIN_SEEDS,
    VALIDATION_SEEDS,
    V2_DIRECTIONS,
    make_layout,
    make_layout_v2,
    shortest_path_len,
)


class BenchmarkV2Tests(unittest.TestCase):
    def test_v1_layout_generation_remains_fixed_and_deterministic(self):
        first_grid, first_goal = make_layout(17)
        second_grid, second_goal = make_layout(17)
        env = GridWorld(seed=17, split="train")

        self.assertEqual(env.start, (1, 5))
        self.assertEqual(first_goal, second_goal)
        self.assertTrue((first_grid == second_grid).all())

    def test_v2_training_directions_are_balanced_and_paths_are_valid(self):
        directions = Counter()
        starts = set()
        for seed in TRAIN_SEEDS:
            grid, start, goal, direction = make_layout_v2(seed)
            directions[direction] += 1
            starts.add(start)
            self.assertGreaterEqual(shortest_path_len(grid, start, goal), 6)

        self.assertEqual(set(directions), set(V2_DIRECTIONS))
        self.assertEqual(set(directions.values()), {25})
        self.assertGreater(len(starts), 80)

    def test_v2_stream_changes_layout_on_episode_reset_without_exposing_ids(self):
        base = GridWorldV2(max_steps=1, seed=0, split="train")
        stream = _V2EpisodeStream(base, (0, 1))
        policy_env = stream.policy_env

        policy_env.reset()
        policy_env.step(0)
        policy_env.reset()

        self.assertEqual(base.layout_seed, 1)
        self.assertFalse(hasattr(policy_env, "layout_seed"))
        self.assertFalse(hasattr(policy_env, "seeds"))
        self.assertFalse(hasattr(policy_env, "base_env"))

    def test_v2_validation_generation_uses_only_declared_validation_seeds(self):
        for seed in VALIDATION_SEEDS:
            env = GridWorldV2(seed=seed, split="validation")
            self.assertEqual(env.obs_dim, 52)
            self.assertIn(env.start, env.free_cells())
            self.assertIn(env.goal, env.free_cells())

    def test_scripted_explorer_uses_only_observation_and_returns_valid_action(self):
        env = GridWorldV2(seed=VALIDATION_SEEDS[0], split="validation")
        observation = env.reset()
        explorer = ScriptedExplorer(seed=5)

        action = explorer.act(observation)

        self.assertIn(action, range(env.N_ACTIONS))
        self.assertFalse(hasattr(explorer, "goal"))
        self.assertFalse(hasattr(explorer, "env"))


if __name__ == "__main__":
    unittest.main()
