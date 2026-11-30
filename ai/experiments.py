"""Hyperparameter and reward-structure experiments (5 seeds each)."""
import csv
import os
from dataclasses import replace

import numpy as np

from maze_env import MazeEnv
from q_learning import Hyper, train, rollout, episodes_to_90
from visualize import plot_comparison

SEEDS = 5
BASE_H = Hyper()
BASE_R = dict(r_goal=100.0, r_step=-1.0, r_wall=-10.0, r_pit=-50.0)

# group -> {experiment name: (hyperparameters, reward settings)}
GROUPS = {
    "alpha": {f"alpha={a}": (replace(BASE_H, alpha=a), BASE_R) for a in (0.01, 0.1, 0.5)},
    "gamma": {f"gamma={g}": (replace(BASE_H, gamma=g), BASE_R) for g in (0.5, 0.8, 0.95, 0.99)},
    "eps_decay": {f"eps_decay={d}": (replace(BASE_H, eps_decay=d), BASE_R)
                  for d in (0.9, 0.995, 0.999)},
    "rewards": {
        "baseline":           (BASE_H, BASE_R),
        "no step penalty":    (BASE_H, {**BASE_R, "r_step": 0.0}),
        "big step penalty":   (BASE_H, {**BASE_R, "r_step": -5.0}),
        "no wall penalty":    (BASE_H, {**BASE_R, "r_wall": 0.0}),
        "small goal reward":  (BASE_H, {**BASE_R, "r_goal": 10.0}),
        "deadly pit (-200)":  (BASE_H, {**BASE_R, "r_pit": -200.0}),
    },
}


def run_one(h, rewards):
    """Train SEEDS times; return averaged metrics and the seed-0 log."""
    train_succ, greedy_ok, greedy_steps, to90 = [], [], [], []
    first_log = None
    for seed in range(SEEDS):
        env = MazeEnv(**rewards)
        Q, log = train(env, h, seed=seed)
        train_succ.append(log["success"][-100:].mean())
        ro = rollout(env, Q, eps=0.0, seed=seed)
        greedy_ok.append(int(ro["success"]))
        if ro["success"]:
            greedy_steps.append(ro["steps"])
        t = episodes_to_90(log["success"])
        if t > 0:
            to90.append(t)
        if seed == 0:
            first_log = log
    mean = lambda x: float(np.mean(x)) if len(x) else -1.0
    return {
        "train_success_last100": mean(train_succ),
        "greedy_success": mean(greedy_ok),
        "greedy_steps": mean(greedy_steps),
        "episodes_to_90": mean(to90),
    }, first_log


def run_all(out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    optimal = MazeEnv().shortest_path_length()
    rows = []
    print(f"\n=== Experiments ({SEEDS} seeds each, optimal path = {optimal} steps) ===")
    print(f"{'group':10s} {'name':20s} {'train_succ':>10s} {'greedy_ok':>10s} "
          f"{'greedy_steps':>12s} {'eps_to_90':>10s}")
    for group, exps in GROUPS.items():
        logs = {}
        for name, (h, rewards) in exps.items():
            metrics, log = run_one(h, rewards)
            logs[name] = log
            rows.append({"group": group, "name": name, **metrics})
            print(f"{group:10s} {name:20s} {metrics['train_success_last100']:10.2f} "
                  f"{metrics['greedy_success']:10.2f} {metrics['greedy_steps']:12.1f} "
                  f"{metrics['episodes_to_90']:10.0f}")
        plot_comparison(logs, group, os.path.join(out_dir, f"experiments_{group}.png"))
    with open(os.path.join(out_dir, "experiments_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n(-1 = never succeeded / never reached 90%)")
    print(f"Saved plots and summary in {out_dir}/")


if __name__ == "__main__":
    run_all()
