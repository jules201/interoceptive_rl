
import numpy as np
import numpy.typing as npt


FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


class Organism:

    def __init__(
        self,
        n_stats: int = 2,
        set_point: float = 0.0,
        stat_decrease_per_step: FloatArray | None = None,
        stat_replenish_per_resource: FloatArray | None = None,
        stats_min: float = -1.0,
        stats_max: float = 3.0,
        seed: int | None = None,
    ) -> None:

        if n_stats < 1:
            raise ValueError("n_stats must be at least 1.")

        if stats_min >= stats_max:
            raise ValueError("h_min must be smaller than h_max.")

        self.n_stats = n_stats
        self.set_point = set_point

        # Create default arrays based on n_stats
        if stat_decrease_per_step is None:
            stat_decrease_per_step = np.full(n_stats, 0.02)

        if stat_replenish_per_resource is None:
            stat_replenish_per_resource = np.full(n_stats, 0.4)

        # Validate and store arrays
        self.stat_decrease_per_step = self._validate_array(
            stat_decrease_per_step,
            "stat_decrease_per_step"
        )

        self.stat_replenish_per_resource = self._validate_array(
            stat_replenish_per_resource,
            "stat_replenish_per_resource"
        )

        self.stats_min = stats_min
        self.stats_max = stats_max

        self.rng = np.random.default_rng(seed)

        self.stats: FloatArray = np.zeros(n_stats, dtype=np.float64)
        self.dead: bool = False


    def _validate_array(
        self,
        values: FloatArray,
        name: str
    ) -> FloatArray:

        """Validate that an array contains one value per stat."""

        values = np.asarray(values, dtype=np.float64)

        if values.shape != (self.n_stats,):
            raise ValueError(
                f"{name} must have shape ({self.n_stats},), "
                f"but got {values.shape}."
            )

        return values.copy()


    def reset(self) -> FloatArray:

        """Initialize internal stats around the set point."""

        self.stats = self.rng.uniform(
            self.set_point - 0.4,
            self.set_point + 0.4,
            size=self.n_stats
        )

        self.dead = False

        return self.stats.copy()


    def update(
        self,
        on_resource: BoolArray
    ) -> tuple[FloatArray, bool, BoolArray]:

        """
        Update internal stats.

        Stats decrease each time step and increase when
        the organism collects the corresponding resource.
        """

        on_resource = np.asarray(on_resource, dtype=np.bool_)

        if on_resource.shape != (self.n_stats,):
            raise ValueError(
                f"on_resource must have shape ({self.n_stats},), "
                f"but got {on_resource.shape}."
            )

        stats_prev = self.stats.copy()

        stats_new = (
            stats_prev
            - self.stat_decrease_per_step
            + on_resource * self.stat_replenish_per_resource
        )

        dead_per_stat = (
            (stats_new <= self.stats_min) |
            (stats_new >= self.stats_max)
        )

        self.dead = bool(dead_per_stat.any())

        self.stats = stats_new

        return stats_prev, self.dead, dead_per_stat
