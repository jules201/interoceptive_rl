
import numpy as np
import numpy.typing as npt


FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


class Drive:

    def __init__(
        self,
        n_stats: int = 2,
        set_point: float = 0.0,
        m: int = 2,
        n: int = 4,
    ) -> None:

        if n_stats < 1:
            raise ValueError("n_stats must be at least 1.")

        if m <= 0 or n <= 0:
            raise ValueError("m and n must be positive.")

        self.n_stats = n_stats
        self.set_point = set_point
        self.m =m
        self.n =n

    def compute(self, stats:FloatArray) -> FloatArray:

        """
        Calculate motivational drive
        distance from current internal state to "set_point" aka optimal internal state
        
        """
        if stats.shape != (self.n_stats,):
            raise ValueError(
                f" stats must have shape ({self.n_stats},),"
                f"but got {stats.shape}."
            )
        drives = np.abs(stats-self.set_point) **self.n

        return drives **(1.0/ self.m)


        