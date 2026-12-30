"""Modular tabular Q-learning: one Q-table per stat, actions chosen on the summed Q."""

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
Location = tuple[int, int]


class TabularModularQ:

    def __init__(
        self,
        n_stats: int = 2,
        grid_size: int = 5,
        n_actions: int = 5,
        n_bins: int = 20,
        enc_min: float = -1.0,
        enc_max: float = 3.0,
        lr: float = 0.1,
        gamma: float = 0.99,
        seed: int | None = None,
    ) -> None:
        self.n_stats = n_stats
        self.grid_size = grid_size
        self.n_actions = n_actions
        self.n_bins = n_bins
        self.enc_min = enc_min
        self.enc_max = enc_max
        self.lr = lr
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

        self.dims = (grid_size, grid_size) + (n_bins,) * n_stats
        n_states = int(np.prod(self.dims))
        self.Q = np.zeros((n_stats, n_states, n_actions))

    def encode(self, location: Location, stats: FloatArray) -> int:
        """Turn (location, binned stats) into one row index of the Q-table."""
        scaled = (stats - self.enc_min) / (self.enc_max - self.enc_min)
        bins = np.clip((scaled * self.n_bins).astype(int), 0, self.n_bins - 1)
        return int(np.ravel_multi_index((*location, *bins), self.dims))

    def select_action(self, location: Location, stats: FloatArray, epsilon: float = 0.0) -> int:
        """Epsilon-greedy on the sum of all modules' Q-values. epsilon=0 is greedy."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        q_total = self.Q[:, self.encode(location, stats)].sum(axis=0)
        best = np.flatnonzero(q_total == q_total.max())
        return int(self.rng.choice(best))

    def update(
        self,
        location: Location,
        stats: FloatArray,
        action: int,
        rewards: FloatArray,
        next_location: Location,
        next_stats: FloatArray,
        dead: bool,
    ) -> FloatArray:
        """One Q-learning step per module. Returns the TD errors."""
        state = self.encode(location, stats)
        next_state = self.encode(next_location, next_stats)

        # No bootstrapping from a terminal (dead) state
        future = 0.0 if dead else self.gamma * self.Q[:, next_state].max(axis=1)
        td_errors = rewards + future - self.Q[:, state, action]
        self.Q[:, state, action] += self.lr * td_errors
        return td_errors