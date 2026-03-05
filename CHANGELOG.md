# Changelog

All notable changes to the Reinforcement Learning repository will be documented in this file.

## [2026-03-05] — LunarLander PPO

### Added
- **LunarLander PPO Project** (`lunarlander/`): Full from-scratch PPO implementation.
  - `model.py`: Shared Actor-Critic MLP — Tanh activations, orthogonal weight init.
  - `agent.py`: PPO Agent with `RolloutBuffer`, GAE(λ) advantage estimation, and clipped surrogate update loop.
  - `train.py`: Iteration-based training loop (collect rollout → PPO update) with logging and greedy eval.
  - `utils.py`: `plot_rewards()` and `evaluate_agent()` helpers, consistent API with `cartpole/utils.py`.
  - `gui.py`: Real-time tkinter GUI — geometric lander canvas, reward/policy-loss/entropy charts, Start/Pause/Stop controls.
  - `PPO-RL-GUIDE.md`: Comprehensive learning guide covering Policy Gradients → REINFORCE → Actor-Critic → GAE → PPO clipping.

### Changed
- Root `pyproject.toml`: Added `gymnasium[box2d]` and `swig` dependencies for LunarLander physics (Box2D).
- `AGENT.md`: Updated repo structure, added PPO key decisions table, updated upgrade path.

---

## [2026-03-05] — CartPole DQN

### Added
- **CartPole DQN Project** (`cartpole/`): Full implementation of a Deep Q-Network agent.
  - `model.py`: 2-layer MLP Q-Network.
  - `replay_buffer.py`: Experience replay buffer using a circular deque.
  - `agent.py`: DQN Agent with ε-greedy, Bellman target computation, Huber loss, gradient clipping, and Double DQN support.
  - `train.py`: Training loop with logging, periodic greedy evaluation, and auto-saving of training curve.
  - `utils.py`: `plot_rewards()` with rolling mean and `evaluate_agent()` helpers.
- **RL Training GUI Observer** (`cartpole/gui.py`): Real-time training visualization tool.
  - Interactive controls: Start / Pause / Resume / Stop.
  - Live CartPole rendering: Custom geometric canvas renderer.
  - Embedded metrics: Real-time reward, epsilon, and loss charts (via Matplotlib).
  - Configurable: Toggle Double DQN and adjust episode count from the UI.
- **Learning Guide** (`cartpole/DQN-RL-GUIDE.md`): Comprehensive document covering RL theory, algorithm walkthrough, hyperparameter guide, pitfalls, and upgrade roadmap.
- **Repository housekeeping**: `README.md` (root), `CHANGELOG.md`, `AGENT.md`.

### Configured
- `uv` for dependency management with `pyproject.toml`.
- PyTorch CUDA 12.4 (`cu124`) index for Windows `win_amd64` platform.

### Fixed
- `uv sync` platform mismatch: initial `cu121` index had no Windows wheels. Switched to `cu124`.

### Results: CartPole-v1 First Training Run (500 episodes, Vanilla DQN)
- **Greedy evaluation at episode 500**: Mean = **500.0 / 500.0** ✅ (perfect score)
- Final 100-episode rolling mean: ~140 (noisy due to ε-greedy exploration)
- `training_curve.png` saved at `cartpole/training_curve.png`
- **Key lesson**: Training rolling mean is noisy; greedy evaluation is the real performance signal.
