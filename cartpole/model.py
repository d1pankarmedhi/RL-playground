"""
model.py — DQN Neural Network

The Q-Network maps a state observation to Q-values for each action.
  Input  : state (4 floats for CartPole)
  Output : Q-value per action (2 values for CartPole)

Architecture: Simple 2-hidden-layer MLP with ReLU activations.
"""

import torch
import torch.nn as nn


class DQN(nn.Module):
    """
    Deep Q-Network.

    Args:
        state_dim  (int): Dimensionality of the observation/state space.
        action_dim (int): Number of discrete actions.
        hidden_dim (int): Width of each hidden layer.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: State tensor of shape (batch_size, state_dim)

        Returns:
            Q-values tensor of shape (batch_size, action_dim)
        """
        return self.net(x)
