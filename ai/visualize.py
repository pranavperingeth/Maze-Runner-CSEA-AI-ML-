"""Plots and animations (Matplotlib only)."""
import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from q_learning import moving_average

# cell code -> colour
_CODES = {".": 0, "#": 1, "S": 2, "G": 3, "X": 4}
_CMAP = ListedColormap(["white", "#444444", "#4c8bf5", "#3cb371", "#e55353"])
_ARROWS = ["↑", "↓", "←", "→"]


def _grid_image(env):
    return np.vectorize(_CODES.get)(env.grid)


def draw_maze(ax, env, path=None, title=""):
    """Draw the maze; optionally overlay the agent's path."""
    ax.imshow(_grid_image(env), cmap=_CMAP, vmin=0, vmax=4)
    ax.set_xticks(np.arange(-0.5, env.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.rows, 1), minor=True)
    ax.grid(which="minor", color="lightgray", linewidth=0.8)
    ax.set_xticks([]); ax.set_yticks([])
    for (r, c), ch in np.ndenumerate(env.grid):
        if ch in "SGX":
            ax.text(c, r, ch, ha="center", va="center", color="white", fontweight="bold")
    if path:
        ys, xs = zip(*path)
        ax.plot(xs, ys, "-o", color="orange", markersize=4, linewidth=2, alpha=0.9)
    ax.set_title(title, fontsize=10)


def draw_policy(ax, env, Q, title="Learned policy"):
    draw_maze(ax, env, title=title)
    for r in range(env.rows):
        for c in range(env.cols):
            if env.grid[r, c] in ".S":
                q = Q[r * env.cols + c]
                if q.max() != q.min():          # skip cells never learned
                    ax.text(c, r, _ARROWS[int(np.argmax(q))], ha="center",
                            va="center", fontsize=16)


def plot_before_after(env, before, after, rate_before, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    draw_maze(ax[0], env, before["path"],
              f"BEFORE: random agent ({rate_before*100:.1f}% reach goal)\n"
              f"{'success' if before['success'] else 'FAILED'}, {before['steps']} steps")
    draw_maze(ax[1], env, after["path"],
              f"AFTER: trained greedy agent\n"
              f"{'success' if after['success'] else 'FAILED'}, {after['steps']} steps")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close(fig)


def plot_learning_curves(log, path, window=100):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, key, title in zip(ax, ["reward", "steps", "success"],
                             ["Reward per episode", "Steps per episode", "Success rate"]):
        a.plot(log[key], alpha=0.2, label="raw")
        a.plot(moving_average(log[key], window), label=f"{window}-episode average")
        a.set_title(title); a.set_xlabel("episode"); a.legend()
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close(fig)


def plot_policy(env, Q, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    draw_policy(ax, env, Q)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close(fig)


def plot_comparison(logs, title, path, window=100):
    """logs: dict name -> training log. Compares success rate and steps."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for name, log in logs.items():
        ax[0].plot(moving_average(log["success"], window), label=name)
        ax[1].plot(moving_average(log["steps"], window), label=name)
    ax[0].set_title(f"Success rate - {title}")
    ax[1].set_title(f"Steps per episode - {title}")
    for a in ax:
        a.set_xlabel("episode"); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close(fig)


def animate_path(env, path, filename, title=""):
    """Save a GIF of the agent walking along `path`."""
    fig, ax = plt.subplots(figsize=(6, 4))

    def update(i):
        ax.clear()
        draw_maze(ax, env, path[: i + 1], f"{title} (step {i})")
        r, c = path[i]
        ax.plot(c, r, "s", color="gold", markersize=14, markeredgecolor="black")

    anim = FuncAnimation(fig, update, frames=len(path), interval=250)
    anim.save(filename, writer=PillowWriter(fps=4))
    plt.close(fig)
