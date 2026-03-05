# Reinforcement Learning — DQN on CartPole

A focused, educational DQN implementation for learning RL from the ground up, managed with `uv`.

## Project Structure

```
cartpole/
├── model.py          # Q-Network (2-layer MLP)
├── replay_buffer.py  # Experience replay buffer
├── agent.py          # DQN Agent (selection, learning, target update)
├── train.py          # Main training loop
└── utils.py          # Plot rewards, evaluate agent
```

## Setup

```bash
uv sync
```

## Train

```bash
# Vanilla DQN
uv run cartpole/train.py

# Double DQN (recommended — usually better)
uv run cartpole/train.py --double_dqn

# More episodes
uv run cartpole/train.py --double_dqn --episodes 600

# Render final evaluation
uv run cartpole/train.py --render
```

## Expected Results

CartPole-v1 is considered **solved** when the agent achieves a rolling
average reward ≥ 475 over 10 episodes. This typically happens within
300–400 episodes with the default hyperparameters.

## Key Concepts

See the companion learning document: [`rl_guide.md`](file:///C:/Users/User/.gemini/antigravity/brain/f2182595-b9d5-4e7e-b2f2-a00d2da10941/rl_guide.md)
