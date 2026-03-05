# Reinforcement Learning: Building a PPO Agent from Scratch

> **Living Document** — Updated as we build, experiment, and learn together.
> Companion to `DQN-RL-GUIDE.md` — read that first if you haven't already.

---

## Table of Contents

1. [Why Not Just Use DQN Here?](#1-why-not-just-use-dqn-here)
2. [The LunarLander Environment](#2-the-lunarlander-environment)
3. [The Policy Gradient Paradigm](#3-the-policy-gradient-paradigm)
4. [REINFORCE: The Simplest Policy Gradient](#4-reinforce-the-simplest-policy-gradient)
5. [Actor-Critic: Reducing Variance](#5-actor-critic-reducing-variance)
6. [Generalized Advantage Estimation (GAE)](#6-generalized-advantage-estimation-gae)
7. [PPO: The Proximal Policy Optimization Algorithm](#7-ppo-the-proximal-policy-optimization-algorithm)
8. [Code Architecture](#8-code-architecture)
9. [Hyperparameter Guide](#9-hyperparameter-guide)
10. [Training Tips & Common Pitfalls](#10-training-tips--common-pitfalls)
11. [Experiment Log](#11-experiment-log)

---

## 1. Why Not Just Use DQN Here?

DQN works great for CartPole, but it has fundamental limitations:

| Limitation | DQN | PPO |
|-----------|-----|-----|
| Action space | Discrete only | Discrete **and** continuous |
| Policy | Implicit (`argmax Q`) | Explicit stochastic π(a\|s) |
| Exploration | ε-greedy (external hack) | Built-in via stochastic sampling |
| Sample use | Off-policy (replay buffer) | On-policy (fresh rollouts) |
| Stability | Can be brittle (moving target) | More stable with clipping |

LunarLander *is* discrete (4 actions), but it's a great stepping stone: harder exploration, shaped rewards, and it naturally introduces the PPO paradigm before tackling continuous spaces like BipedalWalker or MuJoCo.

---

## 2. The LunarLander Environment

`LunarLander-v3` — land a spacecraft on a pad between two flags.

### Observation Space (State `s`)

An 8-float vector:

| Index | Variable | Description |
|-------|----------|-------------|
| 0 | `x` | Lander horizontal position |
| 1 | `y` | Lander vertical position |
| 2 | `vx` | Horizontal velocity |
| 3 | `vy` | Vertical velocity |
| 4 | `θ` | Lander angle |
| 5 | `ω` | Angular velocity |
| 6 | `leg_L` | Left leg ground contact (0 or 1) |
| 7 | `leg_R` | Right leg ground contact (0 or 1) |

### Action Space (4 discrete actions)

| Action | Meaning |
|--------|---------|
| `0` | Do nothing |
| `1` | Fire left orientation engine |
| `2` | Fire main engine (upward thrust) |
| `3` | Fire right orientation engine |

### Reward Structure

Reward is **shaped** (multiple terms):
- Moving toward landing pad: + reward
- Crashing: **−100**
- Safe landing: **+100** (legs both touching, low velocity)
- Each engine firing: **−0.3** (fuel cost)
- Leg contact: **+10** per leg

**Solved** = mean reward ≥ 200 over 100 consecutive episodes.

This reward shaping is more complex than CartPole's simple `+1/step`, making exploration and credit assignment harder.

---

## 3. The Policy Gradient Paradigm

### The Core Idea

Instead of learning Q(s,a) and deriving a policy implicitly, **directly parameterize the policy** as a neural network `π(a|s; θ)` and optimize `θ` to maximize expected return.

```
J(θ) = E_{τ~π_θ} [G_τ]    where G_τ = Σ γᵗ rₜ (discounted return)
```

### The Policy Gradient Theorem

The gradient of J(θ) is:

```
∇_θ J(θ) = E_{τ~π_θ} [ Σₜ ∇_θ log π(aₜ|sₜ; θ) · Gₜ ]
```

**Intuition**: 
- `∇_θ log π(aₜ|sₜ)` is the direction in parameter space that makes action `aₜ` more probable in state `sₜ`
- Multiplied by `Gₜ` — if the return was good, push the policy in that direction; if bad, push away

This means we can compute gradients **without knowing the environment model** — just run episodes and observe returns.

### From Q-Values to Policy Gradients

| Method | What it learns | How it acts |
|--------|---------------|-------------|
| DQN | `Q(s,a; θ)` — expected value | `argmax_a Q(s,a)` (deterministic) |
| Policy Gradient | `π(a|s; θ)` — action distribution | Sample from π (stochastic) |

---

## 4. REINFORCE: The Simplest Policy Gradient

```
Algorithm REINFORCE:
  For each episode:
    1. Run full episode with π_θ → collect {s, a, r} trajectory
    2. Compute returns: Gₜ = rₜ + γrₜ₊₁ + γ²rₜ₊₂ + ...
    3. For each timestep t:
       ∇_θ J ≈ Gₜ · ∇_θ log π(aₜ|sₜ; θ)
    4. Apply gradient ascent: θ ← θ + α · ∇_θ J
```

### Why REINFORCE Has Problems

**High variance**: `Gₜ` is a Monte Carlo estimate — whole episodes can randomly get high or low returns regardless of individual action quality. This makes learning slow and noisy.

**Data inefficiency**: Each episode is used once, then thrown away.

**Fix**: Replace raw return `Gₜ` with an **advantage** estimate.

---

## 5. Actor-Critic: Reducing Variance

### The Advantage Function

Instead of `Gₜ` (absolute return), use the **advantage**:

```
A(s, a) = Q(s, a) - V(s)
```

**Intuition**: "How much better was this action than average in this state?"
- `A > 0`: action was better than expected → reinforce it
- `A < 0`: action was worse than expected → discourage it

This has much lower variance than raw returns because V(s) acts as a **baseline** that subtracts noise common to all actions.

### The Actor-Critic Architecture

Two functions, one network with two heads:

```
State s
    ↓
Shared MLP
  ↙        ↘
Actor       Critic
π(a|s; θ)   V(s; φ)
(action      (value
distribution)  estimate)
```

- **Actor** (policy head): decides what to do
- **Critic** (value head): evaluates how good the current state is (used to compute advantages)

The shared body learns features useful for both. This is more parameter-efficient than two separate networks.

```python
# In our model.py:
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.actor_head  = nn.Linear(hidden_dim, action_dim)  # logits
        self.critic_head = nn.Linear(hidden_dim, 1)           # V(s)
```

**Why Tanh, not ReLU?** Tanh is bounded `[-1, 1]` and smooth everywhere — better for policy networks where we don't want dead neurons or unbounded activations.

---

## 6. Generalized Advantage Estimation (GAE)

### The Bias-Variance Tradeoff

We need `A(s,a)`. There's a spectrum of estimators:

| Estimator | Formula | Bias | Variance |
|-----------|---------|------|----------|
| 1-step TD | `rt + γV(st+1) - V(st)` | High | Low |
| Monte Carlo | `Gt - V(st)` | Low | High |
| GAE(λ) | Weighted sum | Tunable | Tunable |

### GAE(λ) Formula

GAE smoothly interpolates between 1-step TD (λ=0) and Monte Carlo (λ=1):

```
δₜ = rₜ + γ·V(sₜ₊₁) - V(sₜ)          (TD residual at time t)

Aₜ^GAE(λ) = δₜ + (γλ)·δₜ₊₁ + (γλ)²·δₜ₊₂ + ...

         = Σ_{l=0}^{∞} (γλ)ˡ · δₜ₊ₗ
```

**Recursively** (efficient to compute in one backward pass):

```
Aₜ = δₜ + γλ · Aₜ₊₁
```

Starting from `A_T = δ_T` (end of rollout, bootstrapped with `V(s_T+1)`).

```python
# In our agent.py — compute_gae():
last_gae = 0.0
for t in reversed(range(n_steps)):
    delta    = rewards[t] + gamma * values[t+1] * (1 - dones[t]) - values[t]
    last_gae = delta + gamma * gae_lambda * (1 - dones[t]) * last_gae
    advantages[t] = last_gae
returns = advantages + values  # value targets for the critic
```

**`λ = 0.95`** is the standard choice — slightly biased but much lower variance than pure MC.

---

## 7. PPO: The Proximal Policy Optimization Algorithm

### The Problem with Vanilla Policy Gradients

Standard policy gradient can take steps that are **too large**, sending the policy into a bad region of parameter space. Unlike supervised learning, a bad update can cause catastrophic forgetting that's hard to recover from.

### Trust Region Policy Optimization (TRPO)

TRPO (2015) solved this by constraining the **KL divergence** between old and new policy:

```
maximize  E[ratio · A]
subject to  KL(π_old || π_new) ≤ δ
```

Problem: computing this constraint requires second-order optimization — expensive and complex.

### PPO: The Simple Fix (Clipping)

PPO (2017) achieves a similar effect with a much simpler trick: **clip the probability ratio** to prevent large policy updates.

```
ratio(θ) = π_new(a|s; θ) / π_old(a|s; θ_old)
```

Note: computed in log space for numerical stability:
```python
log_ratio = new_log_prob - old_log_prob
ratio = log_ratio.exp()
```

#### The Clipped Surrogate Objective

```
L_CLIP(θ) = E[ min(
    ratio(θ) · A,
    clip(ratio(θ), 1-ε, 1+ε) · A
) ]
```

**Intuition**: 
- If advantage `A > 0` (good action): we want to increase ratio, but `min` caps it at `1+ε` — prevents over-committing
- If advantage `A < 0` (bad action): we want to decrease ratio, but `min` caps it at `1-ε` — prevents over-penalizing

The `min` ensures the clipped version is always the **pessimistic** bound:

```
        A > 0                  A < 0
ratio   |   clip(ratio, 1-ε, 1+ε)·A   |   clip(ratio, 1-ε, 1+ε)·A
------  |----------------------------- |-----------------------------
< 1-ε  | ratio·A    (use ratio, worse) | clipped (1-ε)·A (worse)
1-ε..1+ε| ratio·A    (unclipped)       | ratio·A (unclipped)
> 1+ε  | clipped (1+ε)·A (worse)      | ratio·A (use ratio, worse)
```

### The Full PPO Loss

```
L(θ) = L_CLIP  −  c₁ · L_VALUE  +  c₂ · entropy
```

Where:
- `L_CLIP`: policy loss (maximize, so we negate it in code)
- `L_VALUE = MSE(V(s), returns)`: critic regression loss
- `entropy`: average entropy of the policy distribution (we maximize this to encourage exploration)
- `c₁ = 0.5` (value coefficient), `c₂ = 0.01` (entropy coefficient)

### PPO Algorithm Pseudocode

```
Initialize: Actor-Critic network π(a|s; θ), V(s; θ)

For each iteration:
  1. COLLECT ROLLOUT:
     Run current policy π_θ for N steps
     Store: (sₜ, aₜ, log π(aₜ|sₜ), rₜ, done_t, V(sₜ))

  2. COMPUTE ADVANTAGES (GAE):
     Aₜ^GAE = Σ (γλ)ˡ δₜ₊ₗ      (backward pass over rollout)
     returns = advantages + values

  3. NORMALIZE ADVANTAGES:
     A ← (A - mean(A)) / (std(A) + ε)   ← IMPORTANT: reduces variance

  4. PPO UPDATE (K epochs, mini-batches):
     For each epoch:
       Shuffle rollout into mini-batches
       For each mini-batch:
         Compute ratio = exp(log π_new - log π_old)
         L_clip  = min(ratio·A, clip(ratio, 1-ε, 1+ε)·A)
         L_value = MSE(V_new, returns)
         L_total = -L_clip + c₁·L_value - c₂·entropy
         Gradient step on L_total
         Clip gradients (max_norm = 0.5)
```

### Key Insight: On-Policy vs. Off-Policy

| | DQN (Off-policy) | PPO (On-policy) |
|-|-----------------|-----------------|
| Data collection | Replay buffer — random old transitions | Fresh rollout each iteration |
| Data reuse | Each transition used many times | Rollout used K epochs, then discarded |
| Policy during collect | ε-greedy (exploration hack) | π_θ itself (stochastic = exploration) |
| Sample efficiency | Higher (reuses data) | Lower (throws away each rollout) |
| Stability | Can be unstable (off-policy target) | More stable (on-policy + clipping) |

---

## 8. Code Architecture

```
e:/dev/AI/RL/
└── lunarlander/
    ├── model.py          ← ActorCritic (shared body, actor+critic heads)
    ├── agent.py          ← PPOAgent (RolloutBuffer, GAE, clipped update)
    ├── train.py          ← Training loop (collect → update → log)
    ├── utils.py          ← plot_rewards(), evaluate_agent()
    ├── gui.py            ← Real-time tkinter GUI
    └── PPO-RL-GUIDE.md   ← This document
```

### Module Responsibilities

| File | Responsibility |
|------|---------------|
| `model.py` | ActorCritic network with orthogonal init |
| `agent.py` | RolloutBuffer, GAE computation, clipped PPO update |
| `train.py` | Outer iteration loop, logging, CLI flags |
| `utils.py` | Plotting, greedy evaluation |
| `gui.py` | Background training thread + live visualization |

### PPO vs. DQN Code Comparison

| Concept | DQN | PPO |
|---------|-----|-----|
| Memory | `ReplayBuffer` (random sample) | `RolloutBuffer` (sequential, reset each iter) |
| Policy output | Q-values → argmax | Logits → Categorical distribution |
| Action selection | `argmax Q(s,a)` + ε-greedy | `Categorical(logits).sample()` |
| Loss | Huber(Q, Bellman target) | Clipped surrogate + MSE(V, returns) + entropy |
| Updates per step | 1 gradient step | K epochs × (n_steps/batch) steps |

---

## 9. Hyperparameter Guide

| Hyperparameter | Our Value | Notes |
|---------------|-----------|-------|
| `lr` | `3e-4` | Adam. Lower than DQN — policy gradients are more sensitive |
| `gamma` | `0.99` | Standard discount factor |
| `gae_lambda` | `0.95` | GAE λ. Higher = more MC, more variance. 0.95 is the standard. |
| `clip_epsilon` | `0.2` | PPO clip range. Larger = bigger allowed updates. 0.1-0.3 typical. |
| `value_coef` | `0.5` | c₁: value loss weight. 0.25-0.5 typical. |
| `entropy_coef` | `0.01` | c₂: entropy bonus. Increase if entropy collapses early. |
| `n_steps` | `2048` | Steps per rollout. Larger = less variance, more compute per iter. |
| `n_epochs` | `10` | PPO epochs per rollout. More epochs = better data use but risk instability. |
| `mini_batch_size` | `64` | Mini-batch size inside each epoch. |
| `max_grad_norm` | `0.5` | Gradient clipping. Critical for PPO stability. |
| `hidden_dim` | `256` | Wider than CartPole DQN — LunarLander has richer state. |
| `num_iterations` | `500` | ~1M total env steps (500 × 2048). Usually enough to solve. |

---

## 10. Training Tips & Common Pitfalls

### ✅ Do This

- **Normalize advantages** — subtract mean, divide by std. Critical for stability.
- **Orthogonal init** — initializes with small action logit std (near-uniform policy at start)
- **Monitor entropy** — it should start high (~1.3 for 4 actions) and gradually decrease. If it collapses early, increase `entropy_coef`.
- **Monitor KL divergence** — if approx KL > 0.02 consistently, reduce n_epochs or clip_epsilon
- **Adam `eps=1e-5`** — slightly higher than default (1e-8) for numerical stability with small gradient magnitudes

### ❌ Common Pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| Forgetting to normalize advantages | Slow or unstable learning | Add `(A - A.mean()) / (A.std() + 1e-8)` |
| Too many PPO epochs (`n_epochs`) | KL divergence explodes, performance collapses | Reduce to 4-10 |
| Entropy collapses → deterministic policy | Agent gets stuck in local optimum | Increase `entropy_coef` |
| Not bootstrapping terminal states correctly | Value targets are wrong at episode boundaries | Use `(1 - done)` mask in delta calculation |
| Learning rate too high | Loss oscillates, reward collapses | Try `1e-4` or use LR annealing |
| `clip_epsilon` too large | Policy changes too fast, instability | Reduce to 0.1 |

### The `done` Mask in GAE (Critical Correctness)

```python
# WRONG — bootstraps through episode boundaries
delta = r + gamma * v_next - v_current

# CORRECT — no future reward after terminal state
delta = r + gamma * v_next * (1 - done) - v_current
```

Without this, the advantage estimate for the last step of an episode will incorrectly include value from the next episode's starting state.

### Advantage Normalization (Why It Matters)

```python
# Without normalization: advantages could be in range [-300, +200]
# The gradient magnitude depends heavily on the scale of advantages
# → unstable or very slow learning

# With normalization: always mean=0, std=1
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
# → consistent gradient magnitudes across all training stages
```

---

## 11. Experiment Log

> Updated as we run experiments.

| Date | Variant | Iterations | Episodes | Best Rolling Mean | Notes |
|------|---------|-----------|---------|------------------|-------|

### Lessons Learned

*(Updated as we experiment)*

---

## References

| Resource | Link | Notes |
|---------|------|-------|
| PPO Paper | [Schulman et al. 2017](https://arxiv.org/abs/1707.06347) | Original PPO paper |
| GAE Paper | [Schulman et al. 2015](https://arxiv.org/abs/1506.02438) | GAE method |
| TRPO Paper | [Schulman et al. 2015](https://arxiv.org/abs/1502.05477) | PPO's predecessor |
| Spinning Up — PPO | [spinningup.openai.com](https://spinningup.openai.com/en/latest/algorithms/ppo.html) | Best PPO reference |
| CleanRL PPO | [github.com/vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py) | Minimal single-file PPO |
| Gymnasium LunarLander | [gymnasium.farama.org](https://gymnasium.farama.org/environments/box2d/lunar_lander/) | Environment docs |

---

*Document started: March 2026. Updated iteratively as we build and experiment.*
