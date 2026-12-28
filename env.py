"""2D grid world with procedural, reproducible layouts and partial observations."""
from collections import deque

import numpy as np


DEFAULT_SIZE = 12
DEFAULT_N_OBSTACLES = 15
DEFAULT_MIN_PATH_LEN = 14
DEFAULT_MAX_STEPS = 70

TRAIN_SEEDS = tuple(range(0, 200))
VALIDATION_SEEDS = tuple(range(1000, 1050))
TEST_SEEDS = tuple(range(5000, 5100))
LAYOUT_SEEDS = {
    "train": TRAIN_SEEDS,
    "validation": VALIDATION_SEEDS,
    "test": TEST_SEEDS,
}


def seeds_for_split(split):
    try:
        return LAYOUT_SEEDS[split]
    except KeyError as exc:
        raise ValueError(f"Unknown layout split: {split!r}") from exc


def shortest_path_len(grid, start, goal):
    """Return the shortest free-cell path length, or None when unreachable."""
    queue = deque([(start, 0)])
    seen = {start}
    height, width = grid.shape
    moves = ((0, -1), (0, 1), (-1, 0), (1, 0))
    while queue:
        (x, y), distance = queue.popleft()
        if (x, y) == goal:
            return distance
        for dx, dy in moves:
            nx, ny = x + dx, y + dy
            if (0 <= nx < width and 0 <= ny < height and grid[ny, nx] == 0
                    and (nx, ny) not in seen):
                seen.add((nx, ny))
                queue.append(((nx, ny), distance + 1))
    return None


def make_layout(seed, size=DEFAULT_SIZE, n_obstacles=DEFAULT_N_OBSTACLES,
                min_path_len=DEFAULT_MIN_PATH_LEN):
    """Build one seeded layout with a reachable, randomly placed hidden goal."""
    if size < 3:
        raise ValueError("size must be at least 3")
    if not 0 <= n_obstacles <= size * size - 2:
        raise ValueError("n_obstacles must leave the start and goal cells free")
    if not 0 <= min_path_len <= size * size - n_obstacles - 1:
        raise ValueError("min_path_len must fit within the number of free cells")

    start = (1, (size - 1) // 2)
    rng = np.random.RandomState(seed)
    cells = np.arange(size * size)
    start_index = start[1] * size + start[0]
    goal_candidates = cells[cells != start_index]

    for _ in range(10000):
        goal_index = int(rng.choice(goal_candidates))
        goal = (goal_index % size, goal_index // size)
        obstacle_candidates = cells[(cells != start_index) & (cells != goal_index)]
        obstacle_indices = rng.choice(obstacle_candidates, n_obstacles, replace=False)
        grid = np.zeros((size, size), dtype=np.int8)
        grid.flat[obstacle_indices] = 1
        distance = shortest_path_len(grid, start, goal)
        if distance is not None and distance >= min_path_len:
            return grid, goal
    raise RuntimeError(
        f"Could not generate a reachable layout for seed={seed}, size={size}, "
        f"n_obstacles={n_obstacles}, min_path_len={min_path_len}"
    )


def unannounced_layout_stream(env, next_seed, switch_after):
    """Switch at the first natural reset after a step threshold, without a signal."""
    state = {
        "steps": 0,
        "pending": False,
        "actual_switch_step": None,
    }

    class EnvironmentView:
        def reset(self, start=None):
            if state["pending"]:
                env.set_layout(next_seed)
                state["actual_switch_step"] = state["steps"]
                state["pending"] = False
            return env.reset(start)

        def step(self, action):
            result = env.step(action)
            state["steps"] += 1
            if (
                state["actual_switch_step"] is None
                and state["steps"] >= switch_after
                and result[2]
            ):
                state["pending"] = True
            return result

    return EnvironmentView(), state


class GridWorld:
    MOVES = np.array([[0, -1], [0, 1], [-1, 0], [1, 0]])  # up, down, left, right
    N_ACTIONS = 4
    N_SCENARIOS = 4
    SCENARIO_NAMES = ["familiar", "unexplored", "new_obstacles", "blocked"]

    def __init__(self, size=DEFAULT_SIZE, n_obstacles=DEFAULT_N_OBSTACLES,
                 min_path_len=DEFAULT_MIN_PATH_LEN, max_steps=DEFAULT_MAX_STEPS,
                 view=2, seed=0, split="train"):
        self.size, self.n_obstacles = size, n_obstacles
        self.min_path_len, self.max_steps, self.view = min_path_len, max_steps, view
        self.split = split
        if seed not in seeds_for_split(split):
            raise ValueError(f"Layout seed {seed} is not in the {split} split")
        self.start = (1, (size - 1) // 2)
        self.layout_seed = None
        self._grid = None
        self._goal = None
        self.changed_mask = np.zeros((size, size), dtype=bool)
        self.global_visits = {}
        self.obs_dim = 2 + 2 * (2 * view + 1) ** 2
        self.pos = np.array(self.start)
        self.t = 0
        self.visit = np.zeros((size, size))
        self.set_layout(seed)

    @property
    def grid(self):
        return self._grid

    @property
    def goal(self):
        return self._goal

    def free_cells(self):
        ys, xs = np.where(self.grid == 0)
        return [(int(x), int(y)) for x, y in zip(xs, ys)]

    def set_layout(self, seed):
        """Select another layout from this environment's declared split."""
        if seed not in seeds_for_split(self.split):
            raise ValueError(f"Layout seed {seed} is not in the {self.split} split")
        old = self.grid.copy() if self._grid is not None else np.zeros((self.size, self.size), dtype=np.int8)
        self.layout_seed = seed
        self._grid, self._goal = make_layout(
            seed, self.size, self.n_obstacles, self.min_path_len
        )
        self.changed_mask = (self.grid == 1) & (old == 0)
        self.global_visits.setdefault(seed, np.zeros((self.size, self.size)))

    def reset(self, start=None):
        self.pos = np.array(start if start is not None else self.start)
        self.t = 0
        self.visit = np.zeros((self.size, self.size))
        self._count()
        return self._obs()

    def _count(self):
        x, y = self.pos
        self.visit[y, x] += 1
        self.global_visits[self.layout_seed][y, x] += 1

    def step(self, action):
        nx, ny = self.pos + self.MOVES[action]
        if 0 <= nx < self.size and 0 <= ny < self.size and self.grid[ny, nx] == 0:
            self.pos = np.array([nx, ny])
        self.t += 1
        self._count()
        success = tuple(self.pos) == self.goal
        truncated = self.t >= self.max_steps and not success
        done = success or truncated
        return self._obs(), (1.0 if success else 0.0), done, {
            "success": success,
            "truncated": truncated,
        }

    def _patch(self, arr, pad_val):
        v = self.view
        padded = np.pad(arr, v, constant_values=pad_val)
        x, y = self.pos
        return padded[y:y + 2 * v + 1, x:x + 2 * v + 1]

    def _obs(self):
        pos = self.pos / (self.size - 1)
        obstacles = self._patch(self.grid, 1).flatten()
        visits = np.minimum(self._patch(self.visit, 0), 5).flatten() / 5.0
        return np.concatenate([pos, obstacles, visits]).astype(np.float32)

    def scenario(self):
        x, y = self.pos
        visits = self.global_visits[self.layout_seed][y, x]
        new_obstacles = self._patch(self.changed_mask.astype(int), 0).sum() > 0 and visits < 30
        blocked = 0
        for dx, dy in self.MOVES:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < self.size and 0 <= ny < self.size) or self.grid[ny, nx] == 1:
                blocked += 1
        if new_obstacles:
            return 2
        if blocked >= 3:
            return 3
        if visits < 3:
            return 1
        return 0
