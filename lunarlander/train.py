"""
train.py — PPO Training Loop for LunarLander-v3

Run this file to train the PPO agent:
    python train.py

Optional flags:
    --iterations N : Number of PPO iterations (default: 500)
    --render       : Render a greedy evaluation run after training

Example:
    python train.py --iterations 600 --render

PPO training rhythm (different from DQN):
  Each "iteration" = collect N_STEPS steps → run K update epochs → repeat.
  No replay buffer. On-policy: old data is discarded after each update.
"""

import argparse
import os
import sys

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from agent import PPOAgent
from utils import evaluate_agent, plot_rewards

# -----------------------------------------------------------------------
# Hyperparameters — edit these to experiment!
# -----------------------------------------------------------------------
CONFIG = {
    "env_name":       "LunarLander-v3",
    "num_iterations": 500,      # PPO iterations (each = n_steps env steps + update)
    "hidden_dim":     256,
    "lr":             3e-4,
    "gamma":          0.99,
    "gae_lambda":     0.95,     # GAE λ: 0=pure TD, 1=pure MC
    "clip_epsilon":   0.2,      # PPO clipping range [1-ε, 1+ε]
    "value_coef":     0.5,      # c1: weight for value loss
    "entropy_coef":   0.01,     # c2: weight for entropy bonus
    "n_steps":        2048,     # Steps per rollout before each update
    "n_epochs":       10,       # Gradient epochs per rollout
    "mini_batch_size": 64,      # Mini-batch size inside each epoch
    "max_grad_norm":  0.5,      # Gradient clipping
    "eval_freq":      50,       # Evaluate every N iterations
    "eval_episodes":  10,
    "solve_threshold": 200.0,   # LunarLander-v3 "solved" criterion
    "seed":           42,
}


def main(num_iterations: int = None, render_eval: bool = False):
    cfg = CONFIG.copy()
    if num_iterations:
        cfg["num_iterations"] = num_iterations

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    env = gym.make(cfg["env_name"])
    state_dim  = env.observation_space.shape[0]   # 8 for LunarLander
    action_dim = env.action_space.n               # 4 for LunarLander

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n{'='*60}")
    print(f"  Training PPO on {cfg['env_name']}")
    print(f"  Device     : {device}")
    print(f"  state_dim  : {state_dim}   action_dim : {action_dim}")
    print(f"  n_steps    : {cfg['n_steps']}   n_epochs   : {cfg['n_epochs']}")
    print(f"  clip_ε     : {cfg['clip_epsilon']}    gae_λ      : {cfg['gae_lambda']}")
    print(f"{'='*60}\n")

    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=cfg["hidden_dim"],
        lr=cfg["lr"],
        gamma=cfg["gamma"],
        gae_lambda=cfg["gae_lambda"],
        clip_epsilon=cfg["clip_epsilon"],
        value_coef=cfg["value_coef"],
        entropy_coef=cfg["entropy_coef"],
        n_steps=cfg["n_steps"],
        n_epochs=cfg["n_epochs"],
        mini_batch_size=cfg["mini_batch_size"],
        max_grad_norm=cfg["max_grad_norm"],
        device=device,
    )

    # ------------------------------------------------------------------
    # Training Loop  (each iteration = one rollout + one PPO update)
    # ------------------------------------------------------------------
    episode_rewards = []   # reward per completed episode (for plotting)
    all_metrics     = []   # PPO loss metrics per iteration
    solved_iter     = None

    state, _ = env.reset(seed=cfg["seed"])
    ep_reward = 0.0
    global_step = 0

    for iteration in range(1, cfg["num_iterations"] + 1):

        # ---- Collect rollout (n_steps environment steps) ----
        for step in range(cfg["n_steps"]):
            action, log_prob, value = agent.select_action(state)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store_transition(state, action, log_prob, reward, done, value)
            state = next_state
            ep_reward += reward
            global_step += 1

            if done:
                episode_rewards.append(ep_reward)
                ep_reward = 0.0
                state, _ = env.reset()

        # Bootstrap value for the last state in the rollout
        _, _, last_value = agent.select_action(state)

        # ---- PPO Update ----
        metrics = agent.update(last_value)
        all_metrics.append(metrics)

        # ---- Logging ----
        rolling_mean = np.mean(episode_rewards[-100:]) if episode_rewards else float("nan")
        print(
            f"Iter {iteration:4d} | "
            f"Steps: {global_step:7d} | "
            f"Episodes: {len(episode_rewards):4d} | "
            f"Rolling(100): {rolling_mean:7.1f} | "
            f"π-loss: {metrics['policy_loss']:7.4f} | "
            f"V-loss: {metrics['value_loss']:7.4f} | "
            f"Entropy: {metrics['entropy']:.4f}"
        )

        # Check solved
        if rolling_mean >= cfg["solve_threshold"] and solved_iter is None:
            solved_iter = iteration
            print(f"\n🎉  SOLVED at iteration {iteration} "
                  f"(rolling mean ≥ {cfg['solve_threshold']})\n")

        # Periodic greedy evaluation
        if iteration % cfg["eval_freq"] == 0:
            print(f"\n--- Greedy Evaluation at Iteration {iteration} ---")
            eval_env = gym.make(cfg["env_name"])
            evaluate_agent(eval_env, agent, n_episodes=cfg["eval_episodes"])
            eval_env.close()
            print()

    env.close()

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------
    final_mean = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else float("nan")
    print(f"\n{'='*60}")
    print(f"  Training complete")
    print(f"  Total episodes : {len(episode_rewards)}")
    print(f"  Final 100-ep mean reward : {final_mean:.1f}")
    if solved_iter:
        print(f"  Solved at iteration : {solved_iter}")
    else:
        print("  Did not reach solved threshold. Try more iterations!")
    print(f"{'='*60}\n")

    plot_rewards(
        episode_rewards,
        window=100,
        title="PPO — LunarLander-v3",
        save_path=os.path.join(os.path.dirname(__file__), "training_curve.png"),
    )

    if render_eval:
        render_env = gym.make(cfg["env_name"], render_mode="human")
        print("\n--- Final Greedy Evaluation (rendered) ---")
        evaluate_agent(render_env, agent, n_episodes=5)
        render_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO on LunarLander-v3")
    parser.add_argument("--iterations", type=int, default=None,
                        help="Number of PPO iterations (default: 500)")
    parser.add_argument("--render", action="store_true",
                        help="Render a greedy eval after training")
    args = parser.parse_args()

    main(num_iterations=args.iterations, render_eval=args.render)
