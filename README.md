# Reinforcement Learning (RL) Playground

A collection of projects and experiments for learning Reinforcement Learning, from fundamentals to advanced agents.

## Projects

### 🕹️ [CartPole DQN](./cartpole)
A Deep Q-Network (DQN) implementation to solve the classic CartPole-v1 environment.
- **Algorithm**: DQN / Double DQN
- **Tech Stack**: Python, PyTorch (CUDA 12.4), Gymnasium, `uv`

### 🚀 [LunarLander PPO](./lunarlander)
A Proximal Policy Optimization (PPO) implementation for landing a spacecraft on the moon.
- **Algorithm**: PPO (Actor-Critic) with GAE (λ=0.95)
- **Tech Stack**: Python, PyTorch (CUDA 12.4), Gymnasium (Box2D), Matplotlib, `uv`

## Documentation

| File | Purpose |
|------|---------|
| [CHANGELOG.md](./CHANGELOG.md) | History of all changes, experiments, and results |
| [DQN-RL-GUIDE.md](./cartpole/DQN-RL-GUIDE.md) | Deep learning guide: DQN theory, walkthrough, and roadmap |
| [PPO-RL-GUIDE.md](./lunarlander/PPO-RL-GUIDE.md) | Deep learning guide: PPO theory, Actor-Critic, and GAE |

## Getting Started

This repository uses [uv](https://github.com/astral-sh/uv) for fast, reliable dependency management.

### Environment Setup

```bash
# Sync all dependencies (from root)
uv sync
```

### Running Projects

Each project can be run via CLI or through its real-time GUI observer:

#### CartPole (DQN)
```bash
# GUI Observer (Recommended)
uv run python cartpole/gui.py

# CLI Training
uv run python cartpole/train.py
```

#### LunarLander (PPO)
```bash
# GUI Observer (Recommended)
uv run python lunarlander/gui.py

# CLI Training
uv run python lunarlander/train.py
```
