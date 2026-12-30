import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


class RewardFunction:

    def __init__(
        self,
        n_stats: int,
        set_point: float = 0.0,
        storable: BoolArray | None = None,
        storable_reward: float = 0.04,
    ) -> None:

        self.n_stats = n_stats
        self.set_point = set_point
        self.storable_reward = storable_reward

        if storable is None:
            storable = np.zeros(n_stats, dtype=bool)


        self.storable = np.asarray(storable, dtype=bool)
        if self.storable.shape != (n_stats,):
            raise ValueError("storable must have one entry per stat.")

    def compute(
        self,
        drive_prev: FloatArray,
        drive_curr: FloatArray,
        new_stats: FloatArray, 
        dead_per_stat: BoolArray,
    ) -> FloatArray:

        # Homeostatic reward
        rewards = drive_prev - drive_curr

        # Additional reward for storing resources
        for i in range(self.n_stats):
            if self.storable[i] and new_stats[i] > self.set_point:
                rewards[i] += self.storable_reward

        # Penalty for fatal physiological states
        for i in range(self.n_stats):
            if dead_per_stat[i]:
                rewards[i] -= drive_curr[i]

        return rewards