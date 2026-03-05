"""
gui.py — RL Training GUI Observer for CartPole-v1

A real-time GUI for observing a DQN agent training on CartPole-v1.
Features:
  - Background training thread with pause/resume/stop controls.
  - Live CartPole visualization (geometric rendering on tkinter Canvas).
  - Dynamic metrics charts (Reward, Epsilon, Loss) embedded with Matplotlib.
  - Stats HUD showing real-time training progress.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import queue
import time
import numpy as np
import gymnasium as gym
import torch
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Local imports
from agent import DQNAgent
from train import CONFIG

class RLGui:
    def __init__(self, root):
        self.root = root
        self.root.title("DQN Observer — CartPole-v1")
        self.root.geometry("1100x750")
        
        # Training state
        self.train_thread = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.msg_queue = queue.Queue()
        
        # data for charts
        self.history_episodes = []
        self.history_rewards = []
        self.history_rolling = []
        self.history_epsilons = []
        self.history_losses = []
        
        self.setup_ui()
        self.root.after(50, self.poll_queue)
        
    def setup_ui(self):
        # --- Top Control Bar ---
        ctrl_frame = ttk.LabelFrame(self.root, text="Controls")
        ctrl_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)
        
        self.btn_start = ttk.Button(ctrl_frame, text="Start Training", command=self.start_training)
        self.btn_start.pack(side=tk.LEFT, padx=5, pady=5)
        
        self.btn_pause = ttk.Button(ctrl_frame, text="Pause", command=self.toggle_pause, state=tk.DISABLED)
        self.btn_pause.pack(side=tk.LEFT, padx=5, pady=5)
        
        self.btn_stop = ttk.Button(ctrl_frame, text="Stop", command=self.stop_training, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=5, pady=5)
        
        ttk.Separator(ctrl_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=5)
        
        self.double_dqn_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctrl_frame, text="Double DQN", variable=self.double_dqn_var).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(ctrl_frame, text="Episodes:").pack(side=tk.LEFT, padx=5)
        self.episodes_var = tk.IntVar(value=500)
        self.episodes_spin = ttk.Spinbox(ctrl_frame, from_=10, to=5000, increment=50, textvariable=self.episodes_var, width=6)
        self.episodes_spin.pack(side=tk.LEFT, padx=5)

        self.lbl_status = ttk.Label(ctrl_frame, text="Status: Ready", foreground="blue")
        self.lbl_status.pack(side=tk.RIGHT, padx=10)
        
        # --- Main Content Area ---
        main_frame = ttk.Frame(self.root)
        main_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Left Panel: CartPole Canvas
        left_panel = ttk.LabelFrame(main_frame, text="Live Environment")
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=5)
        
        self.canvas = tk.Canvas(left_panel, width=400, height=300, bg="white", highlightthickness=1, highlightbackground="#ccc")
        self.canvas.pack(padx=10, pady=10)
        
        # Stats HUD in left panel
        hud_frame = ttk.Frame(left_panel)
        hud_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.stats = {
            "Episode": tk.StringVar(value="0"),
            "Reward": tk.StringVar(value="0.0"),
            "Rolling(100)": tk.StringVar(value="0.0"),
            "Epsilon": tk.StringVar(value="1.000"),
            "Buffer": tk.StringVar(value="0"),
            "Target Net": tk.StringVar(value="Syncing..."),
            "Device": tk.StringVar(value="CPU")
        }
        
        for i, (label, var) in enumerate(self.stats.items()):
            row = i // 2
            col = (i % 2) * 2
            ttk.Label(hud_frame, text=f"{label}:", font=("Arial", 9, "bold")).grid(row=row, column=col, sticky=tk.W, padx=2, pady=2)
            ttk.Label(hud_frame, textvariable=var, font=("Arial", 9)).grid(row=row, column=col+1, sticky=tk.W, padx=2, pady=2)

        # Right Panel: Metrics Charts
        right_panel = ttk.LabelFrame(main_frame, text="Training Metrics")
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        
        self.fig = Figure(figsize=(6, 8), dpi=100)
        self.fig.subplots_adjust(hspace=0.4, left=0.15, right=0.95, top=0.95, bottom=0.08)
        
        # 3 Subplots: Rewards, Epsilon, Loss
        self.ax_reward = self.fig.add_subplot(3, 1, 1)
        self.ax_reward.set_title("Rewards")
        self.ax_reward.grid(True, alpha=0.3)
        
        self.ax_epsilon = self.fig.add_subplot(3, 1, 2)
        self.ax_epsilon.set_title("Epsilon Decay")
        self.ax_epsilon.grid(True, alpha=0.3)
        
        self.ax_loss = self.fig.add_subplot(3, 1, 3)
        self.ax_loss.set_title("Training Loss (Avg per Ep)")
        self.ax_loss.grid(True, alpha=0.3)
        
        self.chart_canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.chart_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def start_training(self):
        self.btn_start.configure(state=tk.DISABLED)
        self.btn_pause.configure(state=tk.NORMAL, text="Pause")
        self.btn_stop.configure(state=tk.NORMAL)
        self.episodes_spin.configure(state=tk.DISABLED)
        
        self.stop_event.clear()
        self.pause_event.clear()
        
        # Reset data
        self.history_episodes = []
        self.history_rewards = []
        self.history_rolling = []
        self.history_epsilons = []
        self.history_losses = []
        
        self.lbl_status.configure(text="Status: Training...", foreground="green")
        
        # Start thread
        self.train_thread = threading.Thread(target=self.training_loop, daemon=True)
        self.train_thread.start()
        
    def toggle_pause(self):
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.btn_pause.configure(text="Pause")
            self.lbl_status.configure(text="Status: Training...", foreground="green")
        else:
            self.pause_event.set()
            self.btn_pause.configure(text="Resume")
            self.lbl_status.configure(text="Status: Paused", foreground="orange")
            
    def stop_training(self):
        self.stop_event.set()
        self.pause_event.clear()  # Ensure it doesn't hang on pause
        self.lbl_status.configure(text="Status: Stopping...", foreground="red")
        
    def poll_queue(self):
        """Drains the message queue and updates UI."""
        while not self.msg_queue.empty():
            msg_type, data = self.msg_queue.get()
            
            if msg_type == "state":
                self.draw_cartpole(data)
            elif msg_type == "ep_end":
                self.update_metrics(data)
            elif msg_type == "status":
                self.lbl_status.configure(text=f"Status: {data}")
            elif msg_type == "device":
                self.stats["Device"].set(data)
            elif msg_type == "finished":
                self.on_training_finished()
        
        self.root.after(50, self.poll_queue)
        
    def draw_cartpole(self, state):
        """Geometric render of CartPole on Canvas."""
        # state: [x, x_dot, theta, theta_dot]
        cart_x = state[0]
        theta = state[2]
        
        w, h = 400, 300
        cx, cy = w / 2, h * 0.7  # Ground level
        
        # Scales
        world_width = 4.8  # Gym uses 2.4 as limit, so 4.8 total
        scale = w / world_width
        
        # Coordinates
        screen_x = cx + cart_x * scale
        pole_len = 100
        pole_x = screen_x + pole_len * np.sin(theta)
        pole_y = cy - pole_len * np.cos(theta)
        
        self.canvas.delete("all")
        
        # Ground
        self.canvas.create_line(0, cy, w, cy, fill="black", width=2)
        # Cart
        self.canvas.create_rectangle(screen_x-30, cy-15, screen_x+30, cy+15, fill="steelblue", outline="black")
        # Pole
        self.canvas.create_line(screen_x, cy, pole_x, pole_y, fill="brown", width=6)
        # Joint
        self.canvas.create_oval(screen_x-5, cy-5, screen_x+5, cy+5, fill="red")
        
    def update_metrics(self, data):
        # data: {'ep': ep, 'reward': r, 'eps': e, 'buffer': b, 'rolling': m, 'loss': l}
        self.stats["Episode"].set(str(data['ep']))
        self.stats["Reward"].set(f"{data['reward']:.1f}")
        self.stats["Epsilon"].set(f"{data['eps']:.3f}")
        self.stats["Buffer"].set(str(data['buffer']))
        self.stats["Rolling(100)"].set(f"{data['rolling']:.1f}")
        
        self.history_episodes.append(data['ep'])
        self.history_rewards.append(data['reward'])
        self.history_rolling.append(data['rolling'])
        self.history_epsilons.append(data['eps'])
        self.history_losses.append(data['loss'] if data['loss'] else 0)
        
        # Update charts
        self.ax_reward.clear()
        self.ax_reward.plot(self.history_episodes, self.history_rewards, alpha=0.3, color='steelblue')
        self.ax_reward.plot(self.history_episodes, self.history_rolling, color='steelblue', label="Rolling(100)")
        self.ax_reward.set_ylabel("Reward")
        self.ax_reward.legend(loc='upper left', fontsize='small')
        
        self.ax_epsilon.clear()
        self.ax_epsilon.plot(self.history_episodes, self.history_epsilons, color='green')
        self.ax_epsilon.set_ylabel("Epsilon")
        
        self.ax_loss.clear()
        self.ax_loss.plot(self.history_episodes, self.history_losses, color='red')
        self.ax_loss.set_ylabel("Loss")
        self.ax_loss.set_xlabel("Episode")
        
        self.chart_canvas.draw_idle()
        
    def on_training_finished(self):
        self.lbl_status.configure(text="Status: Finished", foreground="blue")
        self.btn_start.configure(state=tk.NORMAL)
        self.btn_pause.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.DISABLED)
        self.episodes_spin.configure(state=tk.NORMAL)
        messagebox.showinfo("Training Complete", "The DQN agent has finished training.")

    # --- Training Thread Logic ---
    def training_loop(self):
        cfg = CONFIG.copy()
        cfg["num_episodes"] = self.episodes_var.get()
        double_dqn = self.double_dqn_var.get()
        
        env = gym.make("CartPole-v1")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.msg_queue.put(("device", device.upper()))
        
        agent = DQNAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            device=device,
            double_dqn=double_dqn,
            # use default hidden_dim and lr from train.py if not specified
            hidden_dim=cfg["hidden_dim"],
            lr=cfg["lr"]
        )
        
        episode_rewards = []
        
        for ep in range(1, cfg["num_episodes"] + 1):
            if self.stop_event.is_set(): break
            
            state, _ = env.reset(seed=cfg["seed"] + ep)
            ep_reward = 0
            ep_losses = []
            done = False
            
            while not done:
                if self.stop_event.is_set(): break
                while self.pause_event.is_set():
                    time.sleep(0.1)
                    if self.stop_event.is_set(): break
                
                # Update GUI with current state for rendering
                self.msg_queue.put(("state", state))
                
                action = agent.select_action(state)
                next_state, reward, term, trunc, _ = env.step(action)
                done = term or trunc
                
                agent.store_transition(state, action, reward, next_state, done)
                state = next_state
                ep_reward += reward
                
                if len(agent.buffer) >= cfg["min_buffer_size"]:
                    loss = agent.learn()
                    if loss: ep_losses.append(loss)
                
                # Small sleep so GUI can keep up with animation
                # In a real training run we might remove this or make it configurable
                time.sleep(0.01)
                
            if self.stop_event.is_set(): break
            
            agent.decay_epsilon()
            if ep % cfg["target_update_freq"] == 0:
                agent.update_target_network()
                
            episode_rewards.append(ep_reward)
            rolling_mean = np.mean(episode_rewards[-100:])
            
            # Send episode stats to GUI
            self.msg_queue.put(("ep_end", {
                'ep': ep,
                'reward': ep_reward,
                'eps': agent.epsilon,
                'buffer': len(agent.buffer),
                'rolling': rolling_mean,
                'loss': np.mean(ep_losses) if ep_losses else 0
            }))
            
        env.close()
        self.msg_queue.put(("finished", None))


if __name__ == "__main__":
    root = tk.Tk()
    app = RLGui(root)
    root.mainloop()
