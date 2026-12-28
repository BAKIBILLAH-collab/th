"""2D grid world with a sparse goal, partial (local) observations and a
mid-training layout change (the "environmental change" in the architecture).

Observation (obs_dim = 3 + 2*(2*view+1)^2 = 53 for view=2):
    [ agent x,y (normalised) | layout context | 5x5 local obstacle patch | 5x5 local episode-visit patch ]

Scenario labels (used to train the scenario classifier that SHAP explains):
    0 familiar | 1 unexplored | 2 new_obstacles | 3 blocked/dead-end
"""
import numpy as np
from collections import deque


class GridWorld:
    MOVES = np.array([[0, -1], [0, 1], [-1, 0], [1, 0]])  # up, down, left, right
    N_ACTIONS = 4
    N_SCENARIOS = 4
    SCENARIO_NAMES = ["familiar", "unexplored", "new_obstacles", "blocked"]

    def __init__(self, size=12, n_obstacles=22, max_steps=100, view=2, layout=0):
        self.size, self.n_obstacles, self.max_steps, self.view = size, n_obstacles, max_steps, view
        self.start = (1, (size - 1) // 2)
        self.layouts = [self._make_layout(i) for i in range(2)]
        self.layout_id = layout
        self.changed_mask = np.zeros((size, size), bool)
        self.global_visits = {i: np.zeros((size, size)) for i in range(2)}
        self.obs_dim = 3 + 2 * (2 * view + 1) ** 2
        self.pos = np.array(self.start)
        self.t = 0
        self.visit = np.zeros((size, size))

    # ------------------------------------------------------------------ layouts
    def _reachable(self, grid, goal):
        q, seen = deque([self.start]), {self.start}
        while q:
            x, y = q.popleft()
            if (x, y) == goal:
                return True
            for dx, dy in self.MOVES:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.size and 0 <= ny < self.size and grid[ny, nx] == 0 and (nx, ny) not in seen:
                    seen.add((nx, ny)); q.append((nx, ny))
        return False

    def _make_layout(self, i):
        rng = np.random.RandomState(1234 + i)
        goal = (self.size - 2, self.size - 2) if i == 0 else (self.size - 2, 1)
        while True:
            grid = np.zeros((self.size, self.size), int)
            grid.flat[rng.choice(self.size ** 2, self.n_obstacles, replace=False)] = 1
            grid[self.start[1], self.start[0]] = 0
            grid[goal[1], goal[0]] = 0
            if self._reachable(grid, goal):
                return grid, goal

    @property
    def grid(self):
        return self.layouts[self.layout_id][0]

    @property
    def goal(self):
        return self.layouts[self.layout_id][1]

    def free_cells(self):
        ys, xs = np.where(self.grid == 0)
        return [(int(x), int(y)) for x, y in zip(xs, ys)]

    def set_layout(self, i):
        """Environmental change: swap to layout i and remember which obstacles are new."""
        old = self.grid.copy()
        self.layout_id = i
        self.changed_mask = (self.grid == 1) & (old == 0)

    # ---------------------------------------------------------------- dynamics
    def reset(self, start=None):
        self.pos = np.array(start if start is not None else self.start)
        self.t = 0
        self.visit = np.zeros((self.size, self.size))
        self._count()
        return self._obs()

    def _count(self):
        x, y = self.pos
        self.visit[y, x] += 1
        self.global_visits[self.layout_id][y, x] += 1

    def step(self, a):
        nx, ny = self.pos + self.MOVES[a]
        if 0 <= nx < self.size and 0 <= ny < self.size and self.grid[ny, nx] == 0:
            self.pos = np.array([nx, ny])
        self.t += 1
        self._count()
        success = tuple(self.pos) == self.goal
        done = success or self.t >= self.max_steps
        x, y = self.pos
        info = dict(success=success, scenario=self.scenario(), pos=tuple(self.pos),
                    visit_count=float(self.global_visits[self.layout_id][y, x]),
                    episode_visit_count=float(self.visit[y, x]))
        return self._obs(), (1.0 if success else 0.0), done, info

    # ------------------------------------------------------------ observations
    def _patch(self, arr, pad_val):
        v = self.view
        p = np.pad(arr, v, constant_values=pad_val)
        x, y = self.pos
        return p[y:y + 2 * v + 1, x:x + 2 * v + 1]

    def _obs(self):
        pos = self.pos / (self.size - 1)
        context = np.array([self.layout_id], dtype=np.float32)
        obst = self._patch(self.grid, 1).flatten()
        vis = np.minimum(self._patch(self.visit, 0), 5).flatten() / 5.0
        return np.concatenate([pos, context, obst, vis]).astype(np.float32)

    def scenario(self):
        x, y = self.pos
        g = self.global_visits[self.layout_id][y, x]
        new_obs = self._patch(self.changed_mask.astype(int), 0).sum() > 0 and g < 30
        n_blocked = 0
        for dx, dy in self.MOVES:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < self.size and 0 <= ny < self.size) or self.grid[ny, nx] == 1:
                n_blocked += 1
        if new_obs:
            return 2
        if n_blocked >= 3:
            return 3
        if g < 3:
            return 1
        return 0
