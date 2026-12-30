from collections import deque
from numpy import np 


class ReplayBuffer:

    def __init__(self, capacity: int = 10_000, seed: int = 0) -> None:
        # TODO 1: self.data = a deque that holds at most `capacity` items
        self.data = deque(maxlen=capacity)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.data)

    def push(self, x, action, rewards, next_x, dead) -> None:
        # TODO 2: append one tuple with these five things
        self.data.append((x, action, rewards, next_x, dead))


    def sample(self, batch_size: int):
        idx = self.rng.choice(len(self.data), size=batch_size, replace=False)
        batch = [self.data[i] for i in idx]
        # TODO 3: return five arrays, one per field
        x, actions, rewards, next_x, dead = zip(*batch)
        return (
            np.stack(x),
            np.stack(actions),
            np.stack(rewards),
            np.stack(next_x),
            np.stack(dead)
        )