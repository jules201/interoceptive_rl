import numpy as np

import torch
from torch import nn

def encode(
    location, stats, drives, grid_size=5,
    stats_min=-1.0, stats_max=3.0, set_point=0.0, m=2, n=4,
) -> np.ndarray:
    # 1. one-hot location
    one_hot = np.zeros(grid_size**2)
    row, col = location
    one_hot[row * grid_size + col] = 1.0

    # 2. scale stats to [0, 1]
    scaled_stats = (np.asarray(stats) - stats_min) / (stats_max - stats_min)

    # 3. divide drives by the largest possible drive
    max_distance = max(abs(stats_min - set_point), abs(stats_max - set_point))
    max_drive = max_distance ** (n / m)
    scaled_drives = np.asarray(drives) / max_drive

    # 4. concatenate
    return np.concatenate([one_hot, scaled_stats, scaled_drives]).astype(np.float32)


def build_net(n_inputs: int = 29, n_hidden: int = 128, n_actions: int = 5) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_inputs, n_hidden),
        nn.ReLU(),
        nn.Linear(n_hidden, n_hidden),
        nn.ReLU(),
        nn.Linear(n_hidden, n_actions),
    )


class NNModularQ:

    def __init__(self, n_stats: int = 2, grid_size: int = 5,
                 n_actions: int = 5, seed: int = 0) -> None:
        torch.manual_seed(seed)  # reproducible initial weights
        self.rng = np.random.default_rng(seed)
        self.n_stats = n_stats
        self.n_actions = n_actions

        n_inputs = grid_size**2 + n_stats + n_stats
        self.nets = nn.ModuleList(
            [build_net(n_inputs, n_actions=n_actions) for _ in range(n_stats)]
        )
        self.gamma = 0.99
        self.optimizer = torch.optim.Adam(self.nets.parameters(), lr=1e-4)


    def select_action(self, x: np.ndarray, epsilon: float = 0.0) -> int:
        # x is the output of encode(), shape (29,)
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))

        with torch.no_grad():
            x_data = torch.tensor(x)
            outputs = [net(x_data) for net in self.nets]
            q = torch.stack(outputs)
            q_total= q.sum(dim=0)
            return q_total.argmax().item()

    def update(self, x, actions: int, rewards, next_x, dead: bool) -> float:
        x = torch.as_tensor(x, dtype=torch.float32)                  # (B, 29)
        next_x = torch.as_tensor(next_x, dtype=torch.float32)        # (B, 29)
        actions = torch.as_tensor(actions, dtype=torch.int64)        # (B,)
        rewards = torch.as_tensor(rewards, dtype=torch.float32)      # (B, n_stats)
        dead = torch.as_tensor(dead, dtype=torch.bool)               # (B,)
        rows = torch.arange(len(actions)) 

        
        prediction = torch.stack([net(x)[rows, actions] for net in self.nets], dim =1) 


        with torch.no_grad():
            future = torch.stack([net(next_x).max(dim=1).values for net in self.nets], dim =1)
            target = rewards + self.gamma * future * ~dead.unsqueeze(1) #if dead True ~dead.unsqueeze =0 

        
        loss = ((prediction - target) ** 2).sum(dim=1)
        loss = loss.mean()

        self.optimizer.zero_grad()  # clear the previous step's gradients
        loss.backward()             # compute new gradients
        self.optimizer.step()       # Adam changes the weights
        return loss.item()

