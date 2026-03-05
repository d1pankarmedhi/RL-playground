"""
agent.py — DQN Agent

Encapsulates:
  - ε-greedy action selection
  - Learning step (sample buffer, compute Bellman targets, update online net)
  - Target network hard update

Key design decisions documented inline.
"""

import copy
import random
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from model import DQN
from replay_buffer import ReplayBuffer


class DQNAgent:
    """
    DQN Agent with optional Double DQN support.

    Args:
        state_dim       : Dimensionality of the state space.
        action_dim      : Number of discrete actions.
        hidden_dim      : Hidden layer width for Q-networks.
        lr              : Adam learning rate.
        gamma           : Discount factor (γ).
        epsilon_start   : Initial exploration rate.
        epsilon_end     : Minimum exploration rate.
        epsilon_decay   : Multiplicative decay per step.
        buffer_capacity : Replay buffer size.
        batch_size      : Mini-batch size for each learning step.
        device          : 'cuda' or 'cpu'.
        double_dqn      : If True, use Double DQN target calculation.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_capacity: int = 10_000,
        batch_size: int = 64,
        device: Optional[str] = None,
        double_dqn: bool = False,
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.double_dqn = double_dqn
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Online network — trained every step
        self.policy_net = DQN(state_dim, action_dim, hidden_dim).to(self.device)
        # Target network — frozen copy, periodically synced
        self.target_net = copy.deepcopy(self.policy_net).to(self.device)
        self.target_net.eval()  # never in training mode

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_capacity)

        self.steps_done = 0

    # ------------------------------------------------------------------
    # Action Selection
    # ------------------------------------------------------------------

    def select_action(self, state, evaluate: bool = False) -> int:
        """
        ε-greedy action selection.

        Args:
            state    : Current environment state (numpy array).
            evaluate : If True, always exploit (greedy, no exploration).

        Returns:
            action (int)
        """
        if not evaluate and random.random() < self.epsilon:
            return random.randrange(self.action_dim)  # explore

        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_t)
        return q_values.argmax(dim=1).item()  # exploit

    # ------------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------------

    def store_transition(self, state, action: int, reward: float, next_state, done: bool):
        """Push one transition into the replay buffer."""
        self.buffer.push(state, action, reward, next_state, done)

    # ------------------------------------------------------------------
    # Learning Step
    # ------------------------------------------------------------------

    def learn(self) -> Optional[float]:
        """
        Sample a mini-batch and perform one gradient update.

        Returns:
            loss value (float) or None if buffer not yet large enough.
        """
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.batch_size, self.device
        )

        # --- Current Q-values ---
        # policy_net(states) → shape (batch, action_dim)
        # gather selects Q(s, a) for the action that was actually taken
        q_values = self.policy_net(states).gather(1, actions)  # (batch, 1)

        # --- Target Q-values (Bellman equation) ---
        with torch.no_grad():
            if self.double_dqn:
                # Double DQN: use online net to SELECT action, target net to EVALUATE
                # This decouples selection from evaluation → reduces overestimation
                next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, next_actions)
            else:
                # Vanilla DQN: target net picks max Q over all actions
                next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]

            # (1 - dones) masks out terminal transitions → no future reward after done
            targets = rewards + self.gamma * next_q * (1 - dones)

        # --- Huber Loss (SmoothL1) — more robust than MSE for large TD errors ---
        loss = F.smooth_l1_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.steps_done += 1
        return loss.item()

    # ------------------------------------------------------------------
    # Target Network Update
    # ------------------------------------------------------------------

    def update_target_network(self):
        """Hard update: copy online net weights to target net."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    # ------------------------------------------------------------------
    # Epsilon Decay
    # ------------------------------------------------------------------

    def decay_epsilon(self):
        """Decay epsilon after each episode."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
