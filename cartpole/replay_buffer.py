"""
replay_buffer.py — Experience Replay Buffer

Stores transitions (s, a, r, s', done) and allows random mini-batch sampling.
Using a deque with maxlen makes it a circular buffer — oldest entries are
automatically discarded when at capacity.

WHY: Breaks temporal correlations between consecutive transitions and allows
each experience to be re-used multiple times for data efficiency.
"""

import random
from collections import deque
from typing import Tuple

import numpy as np
import torch


class ReplayBuffer:
    """
    Fixed-capacity circular replay buffer.

    Args:
        capacity (int): Maximum number of transitions to store.
    """

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store a single transition."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, ...]:
        """
        Sample a random mini-batch and return as tensors on the given device.

        Returns:
            states      : (batch_size, state_dim)
            actions     : (batch_size, 1)
            rewards     : (batch_size, 1)
            next_states : (batch_size, state_dim)
            dones       : (batch_size, 1)  — float: 1.0 if terminal, else 0.0
        """
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(np.array(states), dtype=torch.float32, device=device)
        actions = torch.tensor(actions, dtype=torch.long, device=device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=device)
        dones = torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)
