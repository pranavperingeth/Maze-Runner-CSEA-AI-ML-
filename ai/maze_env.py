"""Maze environment following the Gymnasium API.

Cells:  '#' wall   'X' pit   'S' start   'G' goal   '.' free
Actions: 0 = up, 1 = down, 2 = left, 3 = right
State:   a single integer  row * cols + col
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

DEFAULT_LAYOUT = [
    "S..#....",
    ".#.#.##.",
    ".#...#X.",
    ".####.#.",
    "...X..#G",
]

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]       # (d_row, d_col) per action
ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]


class MazeEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, layout=None, max_steps=100,
                 r_goal=100.0, r_step=-1.0, r_wall=-10.0, r_pit=-50.0,
                 render_mode=None):
        super().__init__()
        layout = layout or DEFAULT_LAYOUT
        self.grid = np.array([list(row) for row in layout])
        self.rows, self.cols = self.grid.shape
        self.start = tuple(int(v) for v in np.argwhere(self.grid == "S")[0])
        self.max_steps = max_steps
        self.r_goal, self.r_step = r_goal, r_step
        self.r_wall, self.r_pit = r_wall, r_pit
        self.render_mode = render_mode

        # Gymnasium requires these two declarations
        self.observation_space = spaces.Discrete(self.rows * self.cols)
        self.action_space = spaces.Discrete(4)

        self.pos = self.start
        self.steps = 0

    # (row, col) -> single state number used to index the Q-table
    def _state(self):
        return self.pos[0] * self.cols + self.pos[1]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)          # seeds Gymnasium's own RNG
        self.pos = self.start
        self.steps = 0
        return self._state(), {"pos": self.pos}

    def step(self, action):
        self.steps += 1
        r, c = self.pos
        dr, dc = MOVES[action]
        nr, nc = r + dr, c + dc           # where we WOULD land

        inside = 0 <= nr < self.rows and 0 <= nc < self.cols
        terminated, success = False, False

        if not inside or self.grid[nr, nc] == "#":
            reward = self.r_wall          # blocked: stay in place
        else:
            self.pos = (nr, nc)
            cell = self.grid[nr, nc]
            if cell == "G":
                reward, terminated, success = self.r_goal, True, True
            elif cell == "X":
                reward, terminated = self.r_pit, True
            else:
                reward = self.r_step

        truncated = (not terminated) and self.steps >= self.max_steps
        info = {"pos": self.pos, "success": success}
        return self._state(), reward, terminated, truncated, info

    def render(self):
        """Text drawing of the maze with the agent shown as 'A'."""
        view = self.grid.copy()
        view[self.pos] = "A"
        return "\n".join("".join(row) for row in view)

    def shortest_path_length(self):
        """BFS length of the best path (walls and pits blocked)."""
        from collections import deque
        dist = {self.start: 0}
        q = deque([self.start])
        while q:
            r, c = q.popleft()
            if self.grid[r, c] == "G":
                return dist[(r, c)]
            for dr, dc in MOVES:
                nr, nc = r + dr, c + dc
                if (0 <= nr < self.rows and 0 <= nc < self.cols
                        and self.grid[nr, nc] not in "#X" and (nr, nc) not in dist):
                    dist[(nr, nc)] = dist[(r, c)] + 1
                    q.append((nr, nc))
        return -1
