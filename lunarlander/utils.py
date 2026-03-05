"""
utils.py — Plotting and evaluation helpers for LunarLander PPO.

Mirrors cartpole/utils.py API so the same patterns apply across projects.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # headless-safe backend (no display needed for saving)


def plot_rewards(
    rewards: list[float],
    window: int = 100,
    title: str = "PPO — LunarLander-v3",
    save_path: str = "training_curve.png",
) -> None:
    """
    Plot episode rewards with a rolling mean overlay and save to disk.

    Args:
        rewards   : List of per-episode rewards.
        window    : Rolling mean window size.
        title     : Plot title.
        save_path : Where to save the PNG.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    episodes = np.arange(1, len(rewards) + 1)
    ax.plot(episodes, rewards, alpha=0.3, color="steelblue", label="Episode reward")

    if len(rewards) >= window:
        rolling = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(
            np.arange(window, len(rewards) + 1),
            rolling,
            color="steelblue",
            linewidth=2.0,
            label=f"Rolling mean ({window} eps)",
        )
        ax.axhline(200, color="green", linestyle="--", alpha=0.6, label="Solved threshold (200)")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"Training curve saved → {save_path}")


def evaluate_agent(env, agent, n_episodes: int = 10) -> float:
    """
    Evaluate the agent greedily (deterministic argmax policy) for n_episodes.

    Args:
        env        : A Gymnasium environment instance.
        agent      : PPOAgent — uses agent.evaluate_action() (greedy).
        n_episodes : Number of evaluation episodes.

    Returns:
        mean_reward : Mean episode reward over n_episodes.
    """
    rewards = []
    for ep in range(n_episodes):
        state, _ = env.reset(seed=1000 + ep)
        total = 0.0
        done = False
        while not done:
            action = agent.evaluate_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
        rewards.append(total)
        print(f"  Eval ep {ep + 1:2d}: {total:7.1f}")

    mean_r = float(np.mean(rewards))
    print(f"  → Mean reward over {n_episodes} eps: {mean_r:.1f}")
    return mean_r
