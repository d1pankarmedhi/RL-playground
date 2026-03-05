# Reinforcement Learning: Building a DQN Agent from Scratch

> **Living Document** — Updated as we build, experiment, and learn together.

---

## Table of Contents

1. [What is Reinforcement Learning?](#1-what-is-reinforcement-learning)
2. [The CartPole Environment](#2-the-cartpole-environment)
3. [From Q-Learning to Deep Q-Networks (DQN)](#3-from-q-learning-to-deep-q-networks-dqn)
4. [DQN Algorithm — The Full Picture](#4-dqn-algorithm--the-full-picture)
5. [Key Concepts Deep-Dive](#5-key-concepts-deep-dive)
6. [Code Architecture](#6-code-architecture)
7. [Hyperparameter Guide](#7-hyperparameter-guide)
8. [Training Tips & Common Pitfalls](#8-training-tips--common-pitfalls)
9. [Improving DQN: The Upgrade Path](#9-improving-dqn-the-upgrade-path)
10. [Experiment Log](#10-experiment-log)

---

## 1. What is Reinforcement Learning?

Reinforcement Learning (RL) is a framework where an **agent** learns to make decisions by interacting with an **environment** to maximize cumulative **reward**.

### Core Loop

```
Agent ──── action (aₜ) ────► Environment
  ▲                              │
  │                              │
  └──── state (sₜ₊₁), reward (rₜ) ◄──┘
```

| Term | Definition |
|------|-----------|
| **State** `sₜ` | The agent's observation of the world at time `t` |
| **Action** `aₜ` | What the agent does (from a discrete or continuous action space) |
| **Reward** `rₜ` | A scalar feedback signal from the environment |
| **Policy** `π(a|s)` | A mapping from states to actions (what the agent "decides") |
| **Episode** | One full run of the environment until termination |
| **Return** `Gₜ` | Sum of discounted future rewards: `Gₜ = rₜ + γrₜ₊₁ + γ²rₜ₊₂ + ...` |

### The Goal

Find a policy `π*` that maximizes expected return `E[Gₜ]`.

---

## 2. The CartPole Environment

CartPole (`CartPole-v1`) is the "Hello World" of RL.

### Task
Balance a pole on a moving cart by pushing the cart left or right. The episode ends when:
- The pole tilts > 15°
- The cart moves more than 2.4 units from center
- 500 steps have elapsed

### Observation Space (State `s`)
A vector of 4 floats:
| Index | Variable | Description |
|-------|----------|-------------|
| 0 | `x` | Cart position |
| 1 | `ẋ` | Cart velocity |
| 2 | `θ` | Pole angle (radians) |
| 3 | `θ̇` | Pole angular velocity |

### Action Space
| Action | Meaning |
|--------|---------|
| `0` | Push cart LEFT |
| `1` | Push cart RIGHT |

### Reward
`+1` for every timestep the pole stays upright. **Solved** = average reward ≥ 475 over 100 episodes (for v1).

---

## 3. From Q-Learning to Deep Q-Networks (DQN)

### 3.1 Q-Learning (the foundation)

Q-Learning learns a **Q-function**: `Q(s, a)` — the expected return when taking action `a` in state `s` and then following the optimal policy.

**Bellman Equation** (the target we train towards):
```
Q*(s, a) = E[r + γ · max_{a'} Q*(s', a')]
```

In tabular Q-learning, we store Q-values in a table and update:
```
Q(s, a) ← Q(s, a) + α · [r + γ · max_{a'} Q(s', a') - Q(s, a)]
```
**Problem**: Real environments have continuous/huge state spaces — a table is infeasible.

### 3.2 DQN: Approximate Q with a Neural Network

Replace the Q-table with a neural network `Q(s, a; θ)` parameterized by weights `θ`.

**Network Design for CartPole:**
```
Input: [4 floats] (state)
   ↓
Linear(4 → 128) → ReLU
   ↓
Linear(128 → 128) → ReLU
   ↓
Linear(128 → 2) (one output per action)
Output: [Q(s, left), Q(s, right)]
```

**Key Insight**: The network outputs Q-values for ALL actions simultaneously — we pick `argmax` to act.

### 3.3 Why Naive Training Fails

Two key challenges when using neural nets for Q-learning:

1. **Correlated samples**: Consecutive experiences `(s, a, r, s')` are highly correlated. Training on them in order causes the network to overfit to recent patterns.
2. **Moving target**: The target `r + γ · max Q(s', a')` uses the same network we're updating — this makes the target non-stationary (like chasing your own shadow).

**DQN's two solutions**: Replay Buffer + Target Network.

---

## 4. DQN Algorithm — The Full Picture

```
Initialize:
  - Online network Q(s,a; θ)        ← the network we train
  - Target network Q̂(s,a; θ⁻)      ← frozen copy, updated periodically
  - Replay buffer D  (capacity N)

For each episode:
  s ← env.reset()
  
  For each step t:
    1. SELECT ACTION (ε-greedy):
       with prob ε: a = random action        (explore)
       otherwise:   a = argmax_a Q(s, a; θ)  (exploit)

    2. STEP ENVIRONMENT:
       s', r, done ← env.step(a)

    3. STORE TRANSITION:
       D.push(s, a, r, s', done)

    4. SAMPLE MINI-BATCH:
       (s_i, a_i, r_i, s'_i, done_i) ~ D  [batch_size samples]

    5. COMPUTE TARGETS:
       y_i = r_i + γ · max_{a'} Q̂(s'_i, a'; θ⁻)   if not done_i
       y_i = r_i                                      if done_i

    6. COMPUTE LOSS & UPDATE θ:
       L = (1/N) Σ (y_i - Q(s_i, a_i; θ))²
       θ ← θ - α · ∇_θ L

    7. UPDATE TARGET NETWORK (every C steps):
       θ⁻ ← θ

    8. DECAY ε:
       ε ← max(ε_min, ε · ε_decay)
```

---

## 5. Key Concepts Deep-Dive

### 5.1 Replay Buffer (Experience Replay)

**What**: A fixed-size circular buffer that stores transitions `(s, a, r, s', done)`.

**Why**: 
- Breaks temporal correlations by sampling random mini-batches
- Allows each transition to be reused many times (data efficiency)
- Stabilizes training

**Implementation**:
```python
from collections import deque
import random

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)  # auto-discards oldest

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)
```

**Key Hyperparameters**:
- `capacity`: 10,000–1,000,000 (CartPole: 10,000 works well)
- `batch_size`: 32–256 (CartPole: 64)
- Don't start learning until buffer has ≥ `batch_size` samples

---

### 5.2 Target Network

**What**: A second copy of the Q-network with weights `θ⁻` that are updated less frequently.

**Why**: Without it, the regression target `r + γ max Q(s', a'; θ)` changes every time we update `θ`, creating instability (the network chases a moving target).

**Two update strategies**:

| Strategy | Formula | Description |
|----------|---------|-------------|
| **Hard update** | `θ⁻ ← θ` every `C` steps | Full copy, simple, discrete jumps |
| **Soft update** (Polyak) | `θ⁻ ← τθ + (1-τ)θ⁻` | Smooth exponential moving average |

```python
# Hard update (classic DQN)
target_net.load_state_dict(policy_net.state_dict())

# Soft update (used in DDPG, TD3, SAC)
for param, target_param in zip(policy_net.parameters(), target_net.parameters()):
    target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
```

---

### 5.3 Epsilon-Greedy Exploration

**The Exploration-Exploitation Dilemma**: Should the agent try new things (explore) or use its current best knowledge (exploit)?

**ε-greedy solution**:
```python
if random.random() < epsilon:
    action = env.action_space.sample()          # explore
else:
    action = policy_net(state).argmax().item()  # exploit
```

**Epsilon Decay Schedule**:
```
ε starts at 1.0   (pure exploration)
ε decays each step
ε floors at 0.01  (always keeps 1% exploration)
```

Common decay:
```python
epsilon = max(epsilon_end, epsilon * epsilon_decay)
# e.g., epsilon_decay = 0.995 → halves every ~139 steps
```

---

### 5.4 Loss Function

We minimize the **Temporal Difference (TD) Error** using Mean Squared Error:

```
L(θ) = E[(y - Q(s,a; θ))²]
```

Where:
- `y = r + γ · max_{a'} Q̂(s', a'; θ⁻)` (Bellman target, computed with target net)
- `Q(s,a; θ)` (prediction, computed with online net)

**Tip**: Use `Huber Loss` (SmoothL1) instead of MSE to reduce sensitivity to large TD errors:
```python
loss = F.smooth_l1_loss(q_values, targets)
```

---

### 5.5 Discount Factor γ (Gamma)

`γ ∈ [0, 1]` controls how much the agent values future rewards vs. immediate rewards.

| γ value | Behavior |
|---------|---------|
| 0.0 | Agent is completely myopic (only cares about now) |
| 0.99 | Agent is forward-looking (values far-future rewards) |
| 1.0 | No discounting (can be unstable for infinite horizons) |

**CartPole**: γ = 0.99 works well (episodes are short enough).

---

## 6. Code Architecture

```
e:/dev/AI/RL/
├── cartpole/
│   ├── model.py          # Neural network definition (DQN)
│   ├── replay_buffer.py  # Experience replay buffer
│   ├── agent.py          # DQN Agent (select_action, learn, update_target)
│   ├── train.py          # Main training loop + logging
│   └── utils.py          # Plotting, evaluation helpers
├── requirements.txt
└── README.md
```

### Module Responsibilities

| File | Responsibility |
|------|---------------|
| `model.py` | Defines the Q-network architecture |
| `replay_buffer.py` | Stores and samples transitions |
| `agent.py` | ε-greedy selection, computes loss, updates networks |
| `train.py` | Episode loop, logging, calls agent |
| `utils.py` | `plot_rewards()`, `evaluate_agent()` |

---

## 7. Hyperparameter Guide

| Hyperparameter | CartPole Value | Notes |
|---------------|---------------|-------|
| `LEARNING_RATE` | `1e-3` | Adam optimizer. Try `5e-4` if unstable |
| `GAMMA` | `0.99` | Discount factor |
| `BATCH_SIZE` | `64` | Samples per gradient update |
| `BUFFER_CAPACITY` | `10_000` | Size of replay memory |
| `EPSILON_START` | `1.0` | Initial exploration rate |
| `EPSILON_END` | `0.01` | Minimum exploration rate |
| `EPSILON_DECAY` | `0.995` | Per-step multiplier |
| `TARGET_UPDATE_FREQ` | `10` (episodes) | How often to hard-update target net |
| `HIDDEN_SIZE` | `128` | Width of hidden layers |
| `NUM_EPISODES` | `500` | Training budget |
| `MIN_BUFFER` | `1000` | Don't train until buffer reaches this |

---

## 8. Training Tips & Common Pitfalls

### ✅ Do This

- **Normalize rewards** or clip them to `[-1, 1]` for complex environments
- **Warm up the buffer** — fill with random transitions before training
- **Log episode rewards** and compute a rolling average to track progress
- **Evaluate periodically** without exploration (ε=0) to get a clean signal
- **Gradient clipping** — prevents exploding gradients: `torch.nn.utils.clip_grad_norm_(params, 1.0)`

### ❌ Common Pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| Learning rate too high | Loss explodes, reward collapses | Reduce `lr` by 10x |
| Target update too frequent | Training unstable, oscillates | Increase `TARGET_UPDATE_FREQ` |
| Buffer too small | Agent forgets old experiences | Increase `BUFFER_CAPACITY` |
| Epsilon decays too fast | Agent stops exploring before learning | Slow decay or increase `EPSILON_DECAY` |
| Not masking done states | Error propagates through terminal transitions | Use `(1 - done)` mask in target calc |
| Wrong action indexing | Agent always predicts same action | Use `gather()` correctly in PyTorch |

### The `done` Mask (Critical Correctness)

```python
# WRONG — propagates value through terminal state
target = reward + gamma * next_q_values.max(1)[0]

# CORRECT — stop returns at terminal states
target = reward + gamma * next_q_values.max(1)[0] * (1 - done)
```

---

## 9. Improving DQN: The Upgrade Path

Once CartPole is solved, here's the natural progression to tackle harder tasks:

### 9.1 Double DQN (DDQN) ⭐ (easy win, big improvement)

**Problem with vanilla DQN**: The `max` in the Bellman target causes systematic overestimation of Q-values.

**Fix**: Decouple *action selection* (online net) from *action evaluation* (target net):

```python
# Vanilla DQN target:
y = r + γ · max_{a'} Q̂(s', a'; θ⁻)

# Double DQN target:
a* = argmax_{a'} Q(s', a'; θ)       # select with online net
y  = r + γ · Q̂(s', a*; θ⁻)         # evaluate with target net
```

Just a 2-line code change, often gives +10-20% improvement.

### 9.2 Dueling DQN

**Insight**: Decompose `Q(s, a) = V(s) + A(s, a)` where:
- `V(s)` = Value of being in state `s` (independent of action)
- `A(s, a)` = Advantage of action `a` over average (state-dependent)

Allows the network to learn state value without needing to differentiate between actions — more efficient learning.

### 9.3 Prioritized Experience Replay (PER)

Instead of sampling uniformly, sample transitions proportional to their TD error — transitions where the agent was most "surprised" are replayed more often.

### 9.4 Rainbow DQN

Combines 6 improvements: Double DQN + Dueling + PER + Multi-step returns + Distributional RL + Noisy Nets. State of the art for discrete action spaces.

### 9.5 Policy Gradient Methods (next paradigm)

When moving to continuous actions (robotics, etc.):
- **REINFORCE** → simple but high variance
- **A2C / A3C** → Actor-Critic with multiple workers
- **PPO** (Proximal Policy Optimization) → the workhorse of modern RL

### The Upgrade Roadmap

```
CartPole-v1 (DQN)
       ↓
CartPole-v1 (Double DQN)       ← add 2 lines
       ↓
LunarLander-v2 (Dueling DQN)   ← harder sparse reward
       ↓
Atari (Rainbow DQN)             ← pixel observations
       ↓
MuJoCo / BipedalWalker (PPO)   ← continuous actions
```

---

## 10. Experiment Log

> Updated as we run experiments.

| Date | Variant | Episodes | Greedy Eval | Notes |
|------|---------|----------|-------------|-------|
| 2026-03-05 | Vanilla DQN | 500 | **500/500** ✅ | Training mean ~140 (noisy), greedy eval perfect |

### Lessons Learned

**Run 1 — 2026-03-05 (Vanilla DQN, 500 episodes)**

- The rolling training mean (~255 at ep 500) looked unimpressive, but greedy evaluation scored **500/500** — the agent fully learned the task.
- Noisy reward curve is expected: ε-greedy exploration keeps injecting random actions even when the agent has largely converged.
- **Key insight**: Use periodic greedy evaluation (`evaluate=True`) as the real benchmark, not the training rolling mean.
- Next experiment: run Double DQN and compare convergence speed and training curve smoothness.


---

## References

| Resource | Link | Notes |
|---------|------|-------|
| Original DQN Paper | [Mnih et al. 2015](https://www.nature.com/articles/nature14236) | Human-level control through deep RL |
| Double DQN | [van Hasselt et al. 2015](https://arxiv.org/abs/1509.06461) | Key improvement over vanilla DQN |
| Dueling DQN | [Wang et al. 2015](https://arxiv.org/abs/1511.06581) | Value/Advantage decomposition |
| Rainbow | [Hessel et al. 2017](https://arxiv.org/abs/1710.02298) | All improvements combined |
| OpenAI Gym Docs | [gymnasium.farama.org](https://gymnasium.farama.org/) | CartPole and other envs |
| PyTorch DQN Tutorial | [pytorch.org/tutorials](https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html) | Official tutorial |
| Spinning Up (OpenAI) | [spinningup.openai.com](https://spinningup.openai.com/) | Best RL learning resource |

---

*Document started: March 2026. Updated iteratively as we build and experiment.*
