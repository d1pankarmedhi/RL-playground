"""
train.py — DQN Training Loop for CartPole-v1

Run this file to train the agent:
    python train.py

Optional flags:
    --double_dqn   : Use Double DQN (recommended improvement)
    --episodes N   : Number of training episodes (default: 500)
    --render       : Render the final evaluation

Example:
    python train.py --double_dqn --episodes 600
"""

import argparse
import os
import sys

import gymnasium as gym
import numpy as np
import torch

# Allow imports from this directory
sys.path.insert(0, os.path.dirname(__file__))

from agent import DQNAgent
from utils import evaluate_agent, plot_rewards

# -----------------------------------------------------------------------
# Hyperparameters — edit these to experiment!
# -----------------------------------------------------------------------
CONFIG = {
    "env_name": "CartPole-v1",
    "num_episodes": 500,
    "hidden_dim": 128,
    "lr": 1e-3,
    "gamma": 0.99,
    "epsilon_start": 1.0,
    "epsilon_end": 0.01,
    "epsilon_decay": 0.995,
    "buffer_capacity": 10_000,
    "batch_size": 64,
    "target_update_freq": 10,    # episodes between hard target net updates
    "min_buffer_size": 1_000,    # don't train until buffer reaches this
    "eval_freq": 50,             # evaluate every N episodes
    "eval_episodes": 10,
    "solve_threshold": 475.0,    # CartPole-v1 "solved" criterion
    "seed": 42,
}


def main(double_dqn: bool = False, num_episodes: int = None, render_eval: bool = False):
    cfg = CONFIG.copy()
    if num_episodes:
        cfg["num_episodes"] = num_episodes

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    env = gym.make(cfg["env_name"])
    state_dim = env.observation_space.shape[0]   # 4 for CartPole
    action_dim = env.action_space.n              # 2 for CartPole

    device = "cuda" if torch.cuda.is_available() else "cpu"
    variant = "Double DQN" if double_dqn else "DQN"
    print(f"\n{'='*55}")
    print(f"  Training {variant} on {cfg['env_name']}")
    print(f"  Device : {device}")
    print(f"  state_dim={state_dim}  action_dim={action_dim}")
    print(f"{'='*55}\n")

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=cfg["hidden_dim"],
        lr=cfg["lr"],
        gamma=cfg["gamma"],
        epsilon_start=cfg["epsilon_start"],
        epsilon_end=cfg["epsilon_end"],
        epsilon_decay=cfg["epsilon_decay"],
        buffer_capacity=cfg["buffer_capacity"],
        batch_size=cfg["batch_size"],
        device=device,
        double_dqn=double_dqn,
    )

    # ------------------------------------------------------------------
    # Training Loop
    # ------------------------------------------------------------------
    episode_rewards = []
    losses = []
    solved_episode = None

    for episode in range(1, cfg["num_episodes"] + 1):
        state, _ = env.reset(seed=cfg["seed"] + episode)
        ep_reward = 0.0
        ep_losses = []
        done = False

        while not done:
            # 1. Select action (ε-greedy)
            action = agent.select_action(state)

            # 2. Step environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # 3. Store transition
            agent.store_transition(state, action, reward, next_state, done)
            state = next_state
            ep_reward += reward

            # 4. Learn (only when buffer is warm enough)
            if len(agent.buffer) >= cfg["min_buffer_size"]:
                loss = agent.learn()
                if loss is not None:
                    ep_losses.append(loss)

        # End of episode
        episode_rewards.append(ep_reward)
        if ep_losses:
            losses.append(np.mean(ep_losses))

        # Decay epsilon
        agent.decay_epsilon()

        # Hard update target network every N episodes
        if episode % cfg["target_update_freq"] == 0:
            agent.update_target_network()

        # Logging
        rolling_mean = np.mean(episode_rewards[-10:])
        print(
            f"Ep {episode:4d} | "
            f"Reward: {ep_reward:6.1f} | "
            f"Rolling(10): {rolling_mean:6.1f} | "
            f"ε: {agent.epsilon:.3f} | "
            f"Buffer: {len(agent.buffer):5d}"
        )

        # Check solved
        if rolling_mean >= cfg["solve_threshold"] and solved_episode is None:
            solved_episode = episode
            print(f"\n🎉  SOLVED at episode {episode} (rolling mean ≥ {cfg['solve_threshold']})\n")

        # Periodic evaluation (greedy, no exploration)
        if episode % cfg["eval_freq"] == 0:
            print(f"\n--- Greedy Evaluation at Episode {episode} ---")
            eval_env = gym.make(cfg["env_name"])
            evaluate_agent(eval_env, agent, n_episodes=cfg["eval_episodes"])
            eval_env.close()
            print()

    env.close()

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------
    final_mean = np.mean(episode_rewards[-100:])
    print(f"\n{'='*55}")
    print(f"  Training complete")
    print(f"  Final 100-ep mean reward : {final_mean:.1f}")
    if solved_episode:
        print(f"  Solved at episode        : {solved_episode}")
    else:
        print("  Did not reach solved threshold. Try more episodes!")
    print(f"{'='*55}\n")

    # Plot training curve
    plot_rewards(
        episode_rewards,
        window=10,
        title=f"{variant} — CartPole-v1",
        save_path=os.path.join(os.path.dirname(__file__), "training_curve.png"),
    )

    # Final evaluation with rendering (if requested)
    if render_eval:
        render_env = gym.make(cfg["env_name"], render_mode="human")
        print("\n--- Final Greedy Evaluation (rendered) ---")
        evaluate_agent(render_env, agent, n_episodes=5, render=False)
        render_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN on CartPole-v1")
    parser.add_argument("--double_dqn", action="store_true", help="Use Double DQN")
    parser.add_argument("--episodes", type=int, default=None, help="Number of training episodes")
    parser.add_argument("--render", action="store_true", help="Render final evaluation")
    args = parser.parse_args()

    main(double_dqn=args.double_dqn, num_episodes=args.episodes, render_eval=args.render)
