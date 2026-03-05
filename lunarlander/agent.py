"""
agent.py — PPO Agent

Implements Proximal Policy Optimization (Schulman et al., 2017).

Key responsibilities:
  1. Rollout collection   — run the current policy for N steps, store
                            (state, action, log_prob, reward, done, value)
  2. GAE computation      — compute Generalized Advantage Estimates after
                            each rollout (λ-weighted TD residuals)
  3. PPO update loop      — K epochs of mini-batch gradient descent with:
                            · Clipped surrogate policy loss
                            · Value function MSE loss
                            · Entropy bonus (prevents premature convergence)

Differences from DQN:
  · On-policy: rollout data is used for K epochs then DISCARDED (no replay buffer)
  · Stochastic policy: we sample actions and store log-probabilities
  · Two loss terms (policy + value) combined in one backward pass
  · No epsilon; exploration comes from the stochastic policy itself
"""

from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model import ActorCritic


class RolloutBuffer:
    """
    Fixed-size buffer that holds one PPO rollout (N steps).

    On-policy: data is collected fresh each iteration, not sampled randomly.
    """

    def __init__(self, n_steps: int, state_dim: int, device: torch.device):
        self.n_steps = n_steps
        self.device = device

        # Pre-allocate tensors for the full rollout
        self.states      = torch.zeros((n_steps, state_dim),  device=device)
        self.actions     = torch.zeros(n_steps,               device=device, dtype=torch.long)
        self.log_probs   = torch.zeros(n_steps,               device=device)
        self.rewards     = torch.zeros(n_steps,               device=device)
        self.dones       = torch.zeros(n_steps,               device=device)
        self.values      = torch.zeros(n_steps,               device=device)

        self.ptr = 0       # write pointer

    def store(self, state, action, log_prob, reward, done, value):
        """Write one transition into the buffer."""
        self.states[self.ptr]    = torch.as_tensor(state,    dtype=torch.float32, device=self.device)
        self.actions[self.ptr]   = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr]   = reward
        self.dones[self.ptr]     = done
        self.values[self.ptr]    = value
        self.ptr += 1

    def is_full(self) -> bool:
        return self.ptr >= self.n_steps

    def reset(self):
        self.ptr = 0


class PPOAgent:
    """
    PPO Agent with clipped surrogate objective and GAE.

    Args:
        state_dim       : Observation space dimensionality.
        action_dim      : Number of discrete actions.
        hidden_dim      : Width of shared Actor-Critic hidden layers.
        lr              : Adam learning rate.
        gamma           : Discount factor γ.
        gae_lambda      : GAE λ (0 = pure TD / low variance, 1 = pure MC / high variance).
        clip_epsilon    : PPO clipping parameter ε (policy ratio stays in [1-ε, 1+ε]).
        value_coef      : Weight for the value loss term (c1 in the paper).
        entropy_coef    : Weight for the entropy bonus (c2 in the paper).
        n_steps         : Steps per rollout before each update.
        n_epochs        : Number of gradient epochs per rollout.
        mini_batch_size : Size of each mini-batch inside the update loop.
        max_grad_norm   : Gradient clipping threshold.
        device          : 'cuda' or 'cpu'.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        n_steps: int = 2048,
        n_epochs: int = 10,
        mini_batch_size: int = 64,
        max_grad_norm: float = 0.5,
        device: Optional[str] = None,
    ):
        self.gamma          = gamma
        self.gae_lambda     = gae_lambda
        self.clip_epsilon   = clip_epsilon
        self.value_coef     = value_coef
        self.entropy_coef   = entropy_coef
        self.n_steps        = n_steps
        self.n_epochs       = n_epochs
        self.mini_batch_size = mini_batch_size
        self.max_grad_norm  = max_grad_norm

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.net = ActorCritic(state_dim, action_dim, hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)

        self.buffer = RolloutBuffer(n_steps, state_dim, self.device)

    # ------------------------------------------------------------------
    # Action Selection (used inside the rollout loop)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def select_action(self, state: np.ndarray):
        """
        Sample an action from the current stochastic policy.

        Returns:
            action    (int)
            log_prob  (float)   — log π(a|s), needed for the PPO ratio later
            value     (float)   — V(s), needed for GAE
        """
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, log_prob, _, value = self.net.get_action_and_value(state_t)
        return action.item(), log_prob.item(), value.squeeze().item()

    @torch.no_grad()
    def evaluate_action(self, state: np.ndarray):
        """Greedy (deterministic) action — argmax of policy logits (for evaluation)."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, _ = self.net(state_t)
        return logits.argmax(dim=-1).item()

    # ------------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------------

    def store_transition(self, state, action, log_prob, reward, done, value):
        """Push one step's data into the rollout buffer."""
        self.buffer.store(state, action, log_prob, reward, done, value)

    # ------------------------------------------------------------------
    # GAE — Generalized Advantage Estimation
    # ------------------------------------------------------------------

    def compute_gae(self, last_value: float) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute advantages using GAE(λ) and returns (advantages + values).

        GAE smooths between high-bias/low-variance (λ=0, pure 1-step TD)
        and low-bias/high-variance (λ=1, pure Monte Carlo).

            δt  = rt + γ · V(st+1) - V(st)          (TD residual)
            At  = δt + (γλ)·At+1                     (recursive)

        Args:
            last_value : V(s_{T+1}) bootstrapped from the network after
                         the rollout ends. 0.0 if the episode terminated.

        Returns:
            advantages : Shape (n_steps,)
            returns    : advantages + values — used as value targets.
        """
        buf = self.buffer
        advantages = torch.zeros(self.n_steps, device=self.device)
        last_gae = 0.0

        for t in reversed(range(self.n_steps)):
            next_value = last_value if t == self.n_steps - 1 else buf.values[t + 1].item()
            next_done  = 0.0 if t == self.n_steps - 1 else buf.dones[t + 1].item()
            # Bootstrap is masked if next step is terminal
            delta = buf.rewards[t] + self.gamma * next_value * (1.0 - buf.dones[t]) - buf.values[t]
            last_gae = delta + self.gamma * self.gae_lambda * (1.0 - buf.dones[t]) * last_gae
            advantages[t] = last_gae

        returns = advantages + buf.values
        return advantages, returns

    # ------------------------------------------------------------------
    # PPO Update
    # ------------------------------------------------------------------

    def update(self, last_value: float) -> dict:
        """
        Run K epochs of PPO gradient updates over the current rollout.

        Args:
            last_value : V(s) for the state after the rollout ended.

        Returns:
            dict with mean policy_loss, value_loss, entropy, approx_kl.
        """
        advantages, returns = self.compute_gae(last_value)

        # Normalize advantages — reduces variance, stabilizes training
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Flatten rollout data for mini-batch indexing
        states_buf   = self.buffer.states     # (n_steps, state_dim)
        actions_buf  = self.buffer.actions    # (n_steps,)
        old_logp_buf = self.buffer.log_probs  # (n_steps,)

        metrics = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": []}

        for _ in range(self.n_epochs):
            # Shuffle indices each epoch
            indices = torch.randperm(self.n_steps, device=self.device)

            for start in range(0, self.n_steps, self.mini_batch_size):
                mb_idx = indices[start : start + self.mini_batch_size]

                mb_states   = states_buf[mb_idx]
                mb_actions  = actions_buf[mb_idx]
                mb_old_logp = old_logp_buf[mb_idx]
                mb_adv      = advantages[mb_idx]
                mb_returns  = returns[mb_idx]

                # Re-evaluate actions under the current (updated) policy
                _, new_logp, entropy, new_value = self.net.get_action_and_value(
                    mb_states, mb_actions
                )
                new_value = new_value.squeeze(1)

                # --- PPO Clipped Surrogate Loss ---
                # ratio = π_new(a|s) / π_old(a|s)  (in log space → exp(log_new - log_old))
                log_ratio = new_logp - mb_old_logp
                ratio = log_ratio.exp()

                # For KL diagnostics (approximate)
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()

                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # --- Value Loss (MSE with optional clipping) ---
                value_loss = nn.functional.mse_loss(new_value, mb_returns)

                # --- Entropy Bonus (negated → minimize → maximize entropy) ---
                entropy_loss = -entropy.mean()

                # --- Combined Loss ---
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                metrics["policy_loss"].append(policy_loss.item())
                metrics["value_loss"].append(value_loss.item())
                metrics["entropy"].append(-entropy_loss.item())
                metrics["approx_kl"].append(approx_kl)

        self.buffer.reset()
        return {k: float(np.mean(v)) for k, v in metrics.items()}
