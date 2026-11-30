"""Maze Runner: train a Q-learning agent and produce all outputs.

Usage:
    python main.py                      # train, plots, GIFs, experiments
    python main.py --skip-experiments   # faster: only the main run
    python main.py --episodes 5000
"""
import argparse
import os

from maze_env import MazeEnv
from q_learning import Hyper, train, rollout, random_agent_success_rate
from visualize import (plot_before_after, plot_learning_curves, plot_policy,
                       animate_path)
import experiments

OUT = "outputs"


def print_path_text(env, ro, title):
    view = env.grid.copy()
    for r, c in ro["path"]:
        if view[r, c] == ".":
            view[r, c] = "*"
    print(f"\n=== {title} ===")
    print(f"{'REACHED GOAL' if ro['success'] else 'FAILED'} | "
          f"steps: {ro['steps']} | total reward: {ro['reward']:.0f}")
    for row in view:
        print("  " + "".join(row))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--skip-experiments", action="store_true")
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)

    env = MazeEnv()
    h = Hyper(episodes=args.episodes)
    optimal = env.shortest_path_length()
    print(f"Maze {env.rows}x{env.cols}, optimal path = {optimal} steps")

    # 1) BEFORE training: random agent (measured over 1000 episodes)
    rate, example = random_agent_success_rate(env, n=1000)
    if example is None:
        example = rollout(env, __import__("numpy").zeros((env.observation_space.n, 4)), eps=1.0)
    print(f"Random agent reached the goal in {rate*100:.1f}% of 1000 episodes")
    print_path_text(env, example, "BEFORE training (random agent, typical run)")

    # 2) Train
    Q, log = train(env, h, seed=0)
    print(f"\nTrained {h.episodes} episodes. "
          f"Success rate (last 100): {log['success'][-100:].mean():.2f}")

    # 3) AFTER training: greedy agent
    after = rollout(env, Q, eps=0.0)
    print_path_text(env, after, "AFTER training (greedy agent)")

    # 4) Figures and animations
    plot_before_after(env, example, after, rate, f"{OUT}/before_after.png")
    plot_learning_curves(log, f"{OUT}/learning_curves.png")
    plot_policy(env, Q, f"{OUT}/policy.png")
    animate_path(env, example["path"], f"{OUT}/before_training.gif", "Before training")
    animate_path(env, after["path"], f"{OUT}/after_training.gif", "After training")
    print(f"\nSaved figures and GIFs in {OUT}/")

    # 5) Experiments
    if not args.skip_experiments:
        experiments.run_all(OUT)


if __name__ == "__main__":
    main()
