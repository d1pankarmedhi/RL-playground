"""
gui.py — Real-Time PPO Training GUI for LunarLander-v3

Mirrors the structure of cartpole/gui.py:
  - Background training thread communicates via queue.Queue
  - Main thread polls the queue every 50ms and updates the UI

GUI layout:
  Left  : Geometric live canvas of the LunarLander + Stats HUD
  Right : Three real-time matplotlib charts (Reward, Loss, Entropy)
"""

import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import gymnasium as gym
import numpy as np
import torch
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from agent import PPOAgent
from train import CONFIG


# ---------------------------------------------------------------------------
# Lander geometry constants (matches LunarLander-v3 rendering approximately)
# ---------------------------------------------------------------------------
LANDER_POLY = [(-14, +17), (-17, 0), (-17, -10), (17, -10), (17, 0), (14, +17)]
LEG_L_POLY  = [(-20, -10), (-30, -28), (-20, -28)]
LEG_R_POLY  = [( 20, -10), ( 30, -28), ( 20, -28)]


def _world_to_canvas(x: float, y: float, cx: float, cy: float, scale: float):
    """Convert lander world-space coords to canvas pixel coords."""
    return cx + x * scale, cy - y * scale


def _rotate_poly(poly, angle: float):
    """Rotate a list of (x,y) points around origin by angle (radians)."""
    ca, sa = np.cos(angle), np.sin(angle)
    return [(x * ca - y * sa, x * sa + y * ca) for x, y in poly]


def _flat_poly(poly, cx, cy):
    """Translate a rotated polygon to canvas coords, returned as flat list."""
    pts = []
    for px, py in poly:
        pts += [cx + px, cy - py]
    return pts


class PPOGui:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("PPO Observer — LunarLander-v3")
        self.root.geometry("1150x760")

        # Threading
        self.train_thread = None
        self.stop_event   = threading.Event()
        self.pause_event  = threading.Event()
        self.msg_queue    = queue.Queue()

        # History for charts
        self.hist_ep       = []
        self.hist_reward   = []
        self.hist_rolling  = []
        self.hist_ploss    = []
        self.hist_vloss    = []
        self.hist_entropy  = []

        self._build_ui()
        self.root.after(50, self._poll_queue)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        # ---- Control bar ----
        ctrl = ttk.LabelFrame(self.root, text="Controls")
        ctrl.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        self.btn_start = ttk.Button(ctrl, text="Start Training", command=self._start)
        self.btn_start.pack(side=tk.LEFT, padx=5, pady=5)

        self.btn_pause = ttk.Button(ctrl, text="Pause", command=self._toggle_pause,
                                    state=tk.DISABLED)
        self.btn_pause.pack(side=tk.LEFT, padx=5, pady=5)

        self.btn_stop = ttk.Button(ctrl, text="Stop", command=self._stop,
                                   state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=5, pady=5)

        ttk.Separator(ctrl, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=5)

        ttk.Label(ctrl, text="Iterations:").pack(side=tk.LEFT, padx=5)
        self.iters_var = tk.IntVar(value=500)
        ttk.Spinbox(ctrl, from_=10, to=5000, increment=50,
                    textvariable=self.iters_var, width=6).pack(side=tk.LEFT, padx=5)

        self.lbl_status = ttk.Label(ctrl, text="Status: Ready", foreground="blue")
        self.lbl_status.pack(side=tk.RIGHT, padx=10)

        # ---- Main area ----
        main = ttk.Frame(self.root)
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Left panel
        left = ttk.LabelFrame(main, text="Live Environment")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=5)

        self.canvas = tk.Canvas(left, width=400, height=300, bg="#0a0a1a",
                                highlightthickness=1, highlightbackground="#444")
        self.canvas.pack(padx=10, pady=10)

        # HUD
        hud = ttk.Frame(left)
        hud.pack(fill=tk.X, padx=10, pady=5)
        self.stats = {
            "Iteration":    tk.StringVar(value="0"),
            "Episodes":     tk.StringVar(value="0"),
            "Reward":       tk.StringVar(value="0.0"),
            "Rolling(100)": tk.StringVar(value="—"),
            "Policy Loss":  tk.StringVar(value="—"),
            "Value Loss":   tk.StringVar(value="—"),
            "Entropy":      tk.StringVar(value="—"),
            "Device":       tk.StringVar(value="CPU"),
        }
        for i, (lbl, var) in enumerate(self.stats.items()):
            r, c = divmod(i, 2)
            ttk.Label(hud, text=f"{lbl}:", font=("Arial", 9, "bold")).grid(
                row=r, column=c * 2, sticky=tk.W, padx=3, pady=2)
            ttk.Label(hud, textvariable=var, font=("Arial", 9)).grid(
                row=r, column=c * 2 + 1, sticky=tk.W, padx=3, pady=2)

        # Right panel — charts
        right = ttk.LabelFrame(main, text="Training Metrics")
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

        self.fig = Figure(figsize=(6, 8), dpi=100)
        self.fig.subplots_adjust(hspace=0.45, left=0.15, right=0.95, top=0.95, bottom=0.07)

        self.ax_reward  = self.fig.add_subplot(3, 1, 1)
        self.ax_loss    = self.fig.add_subplot(3, 1, 2)
        self.ax_entropy = self.fig.add_subplot(3, 1, 3)

        for ax, title in [
            (self.ax_reward,  "Reward"),
            (self.ax_loss,    "Policy & Value Loss"),
            (self.ax_entropy, "Policy Entropy"),
        ]:
            ax.set_title(title, fontsize=9)
            ax.grid(True, alpha=0.3)

        self.chart_canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.chart_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    # Button Handlers
    # ------------------------------------------------------------------

    def _start(self):
        self.btn_start.configure(state=tk.DISABLED)
        self.btn_pause.configure(state=tk.NORMAL, text="Pause")
        self.btn_stop.configure(state=tk.NORMAL)
        self.stop_event.clear()
        self.pause_event.clear()
        # Reset history
        for lst in (self.hist_ep, self.hist_reward, self.hist_rolling,
                    self.hist_ploss, self.hist_vloss, self.hist_entropy):
            lst.clear()
        self.lbl_status.configure(text="Status: Training...", foreground="green")
        self.train_thread = threading.Thread(target=self._training_loop, daemon=True)
        self.train_thread.start()

    def _toggle_pause(self):
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.btn_pause.configure(text="Pause")
            self.lbl_status.configure(text="Status: Training...", foreground="green")
        else:
            self.pause_event.set()
            self.btn_pause.configure(text="Resume")
            self.lbl_status.configure(text="Status: Paused", foreground="orange")

    def _stop(self):
        self.stop_event.set()
        self.pause_event.clear()
        self.lbl_status.configure(text="Status: Stopping...", foreground="red")

    # ------------------------------------------------------------------
    # Queue polling & UI updates
    # ------------------------------------------------------------------

    def _poll_queue(self):
        while not self.msg_queue.empty():
            msg_type, data = self.msg_queue.get()
            if msg_type == "state":
                self._draw_lander(data)
            elif msg_type == "iter_end":
                self._update_metrics(data)
            elif msg_type == "device":
                self.stats["Device"].set(data)
            elif msg_type == "finished":
                self._on_finished()
        self.root.after(50, self._poll_queue)

    def _draw_lander(self, obs):
        """
        Geometric render of the LunarLander using the 8-float observation:
          [x, y, vx, vy, angle, ang_vel, leg_left_contact, leg_right_contact]
        """
        c = self.canvas
        c.delete("all")
        W, H = 400, 300

        # Ground + landing pad
        ground_y = H - 40
        c.create_rectangle(0, ground_y, W, H, fill="#1a2a1a", outline="")
        pad_w = 40
        cx_pad = W // 2
        c.create_rectangle(cx_pad - pad_w, ground_y - 4,
                            cx_pad + pad_w, ground_y, fill="#ffff44", outline="")
        c.create_line(0, ground_y, W, ground_y, fill="#446644", width=2)

        # Stars (static decorations)
        rng = np.random.default_rng(0)
        for sx, sy in zip(rng.integers(0, W, 40), rng.integers(0, ground_y - 20, 40)):
            c.create_oval(sx, sy, sx + 1, sy + 1, fill="white", outline="")

        # Lander position
        lx, ly = float(obs[0]), float(obs[1])
        angle  = float(obs[4])
        leg_l  = bool(obs[6] > 0.5)
        leg_r  = bool(obs[7] > 0.5)

        scale = 50.0          # world-units → pixels
        cx = W / 2 + lx * scale
        cy = ground_y - ly * scale

        # Clip to canvas bounds (so it doesn't render way off screen)
        cx = max(20, min(W - 20, cx))
        cy = max(20, min(ground_y - 5, cy))

        # Helper: rotated polygon → canvas flat coords
        def _poly(template, color, contact=False):
            rotated = _rotate_poly(template, angle)  # angle is CCW naturally
            pts = _flat_poly(rotated, cx, cy)
            c.create_polygon(pts, fill=color,
                             outline="#00ff00" if contact else color)

        # Legs (contact highlights green)
        leg_l_col = "#00cc00" if leg_l else "#886644"
        leg_r_col = "#00cc00" if leg_r else "#886644"
        _poly(LEG_L_POLY, leg_l_col, contact=leg_l)
        _poly(LEG_R_POLY, leg_r_col, contact=leg_r)

        # Body
        _poly(LANDER_POLY, "#aaaacc")

        # Engine flame (when moving down fast enough)
        vy = float(obs[3])
        if vy < -0.1:
            flame_h = min(30, int(-vy * 40))
            flame_pts = _rotate_poly([(0, -10), (-6, -10 - flame_h), (6, -10 - flame_h)], angle)
            fps = _flat_poly(flame_pts, cx, cy)
            c.create_polygon(fps, fill="#ff8800", outline="")

    def _update_metrics(self, d):
        # Update HUD
        self.stats["Iteration"].set(str(d["iter"]))
        self.stats["Episodes"].set(str(d["episodes"]))
        self.stats["Reward"].set(f"{d['ep_reward']:.1f}")
        self.stats["Rolling(100)"].set(f"{d['rolling']:.1f}" if d["rolling"] is not None else "—")
        self.stats["Policy Loss"].set(f"{d['ploss']:.4f}")
        self.stats["Value Loss"].set(f"{d['vloss']:.4f}")
        self.stats["Entropy"].set(f"{d['entropy']:.4f}")

        self.hist_ep.append(d["ep_num"])
        self.hist_reward.append(d["ep_reward"])
        self.hist_rolling.append(d["rolling"] or 0)
        self.hist_ploss.append(d["ploss"])
        self.hist_vloss.append(d["vloss"])
        self.hist_entropy.append(d["entropy"])

        eps = self.hist_ep

        # Reward chart
        self.ax_reward.clear()
        self.ax_reward.plot(eps, self.hist_reward, alpha=0.25, color="steelblue")
        self.ax_reward.plot(eps, self.hist_rolling, color="steelblue", linewidth=1.5,
                            label="Rolling(100)")
        self.ax_reward.axhline(200, color="lime", linestyle="--", alpha=0.5, linewidth=1)
        self.ax_reward.set_ylabel("Reward", fontsize=8)
        self.ax_reward.set_title("Reward", fontsize=9)
        self.ax_reward.legend(loc="upper left", fontsize=7)
        self.ax_reward.grid(True, alpha=0.3)

        # Loss chart (dual axis)
        self.ax_loss.clear()
        self.ax_loss.plot(self.hist_ploss, color="tomato",    label="Policy", linewidth=1.2)
        ax2 = None
        if len(self.hist_vloss) > 1:
            ax2 = self.ax_loss.twinx()
            ax2.plot(self.hist_vloss, color="cornflowerblue", label="Value",
                     linewidth=1.2, linestyle="--")
            ax2.set_ylabel("Value Loss", fontsize=7, color="cornflowerblue")
            ax2.tick_params(axis="y", labelsize=7)
        self.ax_loss.set_ylabel("Policy Loss", fontsize=7, color="tomato")
        self.ax_loss.set_title("Policy & Value Loss", fontsize=9)
        self.ax_loss.tick_params(axis="y", labelsize=7)
        self.ax_loss.grid(True, alpha=0.3)

        # Entropy chart
        self.ax_entropy.clear()
        self.ax_entropy.plot(self.hist_entropy, color="mediumpurple", linewidth=1.2)
        self.ax_entropy.set_ylabel("Entropy", fontsize=8)
        self.ax_entropy.set_xlabel("Update iteration", fontsize=8)
        self.ax_entropy.set_title("Policy Entropy", fontsize=9)
        self.ax_entropy.grid(True, alpha=0.3)

        self.chart_canvas.draw_idle()

    def _on_finished(self):
        self.lbl_status.configure(text="Status: Finished", foreground="blue")
        self.btn_start.configure(state=tk.NORMAL)
        self.btn_pause.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.DISABLED)
        messagebox.showinfo("Training Complete", "PPO training finished!")

    # ------------------------------------------------------------------
    # Training Thread
    # ------------------------------------------------------------------

    def _training_loop(self):
        cfg = CONFIG.copy()
        cfg["num_iterations"] = self.iters_var.get()

        env    = gym.make(cfg["env_name"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.msg_queue.put(("device", device.upper()))

        agent = PPOAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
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

        episode_rewards = []
        state, _ = env.reset(seed=cfg["seed"])
        ep_reward = 0.0
        ep_num    = 0
        # Track last completed episode reward for display
        last_ep_reward = 0.0

        for iteration in range(1, cfg["num_iterations"] + 1):
            if self.stop_event.is_set():
                break

            # Collect rollout
            for step in range(cfg["n_steps"]):
                if self.stop_event.is_set():
                    break
                while self.pause_event.is_set():
                    time.sleep(0.05)
                    if self.stop_event.is_set():
                        break

                # Send current state to GUI for rendering
                self.msg_queue.put(("state", state))

                action, log_prob, value = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                agent.store_transition(state, action, log_prob, reward, done, value)
                state = next_state
                ep_reward += reward

                if done:
                    ep_num += 1
                    episode_rewards.append(ep_reward)
                    last_ep_reward = ep_reward
                    ep_reward = 0.0
                    state, _ = env.reset()

                # Small sleep so the canvas animation is visible
                time.sleep(0.005)

            if self.stop_event.is_set():
                break

            _, _, last_value = agent.select_action(state)
            metrics = agent.update(last_value)

            rolling = float(np.mean(episode_rewards[-100:])) if episode_rewards else None

            self.msg_queue.put(("iter_end", {
                "iter":      iteration,
                "episodes":  ep_num,
                "ep_num":    ep_num,
                "ep_reward": last_ep_reward,
                "rolling":   rolling,
                "ploss":     metrics["policy_loss"],
                "vloss":     metrics["value_loss"],
                "entropy":   metrics["entropy"],
            }))

        env.close()
        self.msg_queue.put(("finished", None))


if __name__ == "__main__":
    root = tk.Tk()
    app = PPOGui(root)
    root.mainloop()
