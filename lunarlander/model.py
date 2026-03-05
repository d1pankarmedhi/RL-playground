"""
model.py — Actor-Critic Network for PPO

A single neural network with a shared body and two heads:
  - Actor head  : outputs logits over discrete actions (softmax → policy π)
  - Critic head : outputs a scalar state-value estimate V(s)

Design choices:
  - Tanh activations (not ReLU) — smoother gradients, bounded outputs,
    standard practice for policy gradient methods.
  - Shared backbone — forces a common representation useful to both
    action selection and value estimation; fewer parameters than two
    separate networks.
  - Orthogonal weight init — widely used in PPO implementations
    (e.g. OpenAI Baselines, Stable-Baselines3) for stable early training.
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical


def _layer_init(layer: nn.Linear, std: float = 2.0**0.5, bias: float = 0.0) -> nn.Linear:
    """Orthogonal init for weights, constant init for biases."""
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCritic(nn.Module):
    """
    Shared-body Actor-Critic network.

    Input  : state vector (8 floats for LunarLander-v3)
    Outputs:
        - action logits  : (batch, action_dim)   — for the actor
        - state value    : (batch, 1)             — for the critic

    Args:
        state_dim  : Dimensionality of the observation space.
        action_dim : Number of discrete actions.
        hidden_dim : Width of the two shared hidden layers.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()

        # Shared feature extractor
        self.shared = nn.Sequential(
            _layer_init(nn.Linear(state_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )

        # Actor head — small std init keeps initial policy near-uniform
        self.actor_head = _layer_init(nn.Linear(hidden_dim, action_dim), std=0.01)

        # Critic head — small std init keeps initial value estimates near zero
        self.critic_head = _layer_init(nn.Linear(hidden_dim, 1), std=1.0)

    # ------------------------------------------------------------------
    # Forward passes
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor):
        """
        Full forward pass.

        Returns:
            logits  : Raw action logits (before softmax). Shape: (batch, action_dim)
            value   : State value estimates. Shape: (batch, 1)
        """
        features = self.shared(x)
        return self.actor_head(features), self.critic_head(features)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        """Return only V(s) — used during rollout collection."""
        features = self.shared(x)
        return self.critic_head(features)

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor = None):
        """
        Sample (or evaluate) an action together with its log-prob, entropy,
        and the value estimate.

        Args:
            x      : State tensor. Shape: (batch, state_dim)
            action : Optional. If provided, evaluate log-prob of this action
                     instead of sampling (used during the PPO update phase).

        Returns:
            action    : Sampled or provided action. Shape: (batch,)
            log_prob  : Log-probability of the action. Shape: (batch,)
            entropy   : Policy entropy (scalar mean).
            value     : V(s). Shape: (batch, 1)
        """
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)

        if action is None:
            action = dist.sample()

        return action, dist.log_prob(action), dist.entropy(), value
