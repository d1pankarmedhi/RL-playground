"""
utils.py — Plotting and Evaluation Utilities

Helpers for:
  - Plotting training reward curves with a rolling average
  - Evaluating a trained agent deterministically (ε=0)
"""

from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_rewards(
    episode_rewards: List[float],
    window: int = 10,
    title: str = "DQN Training — CartPole-v1",
    save_path: str = None,
) -> None:
    """
    Plot raw episode rewards and a rolling average.

    Args:
        episode_rewards : List of total reward per episode.
        window          : Window size for the rolling mean.
        title           : Plot title.
        save_path       : If given, saves figure to this path.
    """
    episodes = np.arange(1, len(episode_rewards) + 1)
    rewards = np.array(episode_rewards)

    rolling_mean = np.convolve(rewards, np.ones(window) / window, mode="valid")
    rolling_x = np.arange(window, len(rewards) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(episodes, rewards, alpha=0.3, color="steelblue", label="Episode Reward")
    plt.plot(rolling_x, rolling_mean, color="steelblue", linewidth=2, label=f"{window}-ep Rolling Mean")
    plt.axhline(y=475, color="green", linestyle="--", linewidth=1, label="Solved Threshold (475)")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[utils] Plot saved → {save_path}")
    plt.show()


def evaluate_agent(env, agent, n_episodes: int = 10, render: bool = False) -> float:
    """
    Evaluate the agent greedily (ε=0) over n_episodes.

    Args:
        env        : Gymnasium environment.
        agent      : DQNAgent instance.
        n_episodes : Number of evaluation episodes.
        render     : If True, render the environment.

    Returns:
        mean_reward (float)
    """
    total_rewards = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        ep_reward = 0.0
        done = False

        while not done:
            if render:
                env.render()
            action = agent.select_action(state, evaluate=True)  # greedy
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward

        total_rewards.append(ep_reward)

    mean_reward = float(np.mean(total_rewards))
    print(
        f"[Eval] {n_episodes} episodes | "
        f"Mean: {mean_reward:.1f} | "
        f"Min: {min(total_rewards):.1f} | "
        f"Max: {max(total_rewards):.1f}"
    )
    return mean_reward
