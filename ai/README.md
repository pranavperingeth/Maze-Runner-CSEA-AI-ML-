# Maze Runner: Q-Learning agent

An agent learns to cross a grid maze (walls, pits, one goal) by trial and error,
using tabular Q-learning with epsilon-greedy exploration. The same project is
implemented twice:

```
maze-runner/
├── cpp/       C++17 implementation (core algorithm, ASCII demo, experiments -> CSV)
│   ├── maze_qlearning.cpp
│   └── plot_results.py        (plots the CSVs the C++ program writes)
└── python/    Python implementation (Gymnasium env, plots, GIF animations, experiments)
    ├── maze_env.py            maze environment (Gymnasium API)
    ├── q_learning.py          Q-learning, epsilon-greedy, evaluation helpers
    ├── visualize.py           maze/path/policy plots, learning curves, GIFs
    ├── experiments.py         hyperparameter + reward-structure experiments
    ├── main.py                runs everything
    └── requirements.txt
```

## The maze

```
S..#....      S = start   G = goal   # = wall   X = pit (episode ends)
.#.#.##.
.#...#X.      Shortest possible path: 15 steps
.####.#.
...X..#G
```

* **State:** the agent's cell, as one integer `row * cols + col`.
* **Actions:** up, down, left, right. Moving into a wall or off the grid keeps the agent in place.
* **Rewards (defaults):** goal +100, each step -1, wall bump -10, pit -50.
* **Episode ends:** goal reached, pit entered, or 100 steps (truncated).

## Run the C++ version

```bash
cd cpp
g++ -O2 -std=c++17 maze_qlearning.cpp -o maze
./maze                       # demo + experiments, writes results/*.csv
pip install matplotlib pandas
python3 plot_results.py      # learning_curves.png, experiments_*.png
```

## Run the Python version

```bash
cd python
pip install -r requirements.txt
python main.py                       # everything
python main.py --skip-experiments    # quicker
```

Outputs land in `python/outputs/`: `before_after.png`, `learning_curves.png`,
`policy.png`, `before_training.gif`, `after_training.gif`, `experiments_*.png`,
`experiments_summary.csv`.

## Q-learning in one paragraph

Q(s, a) estimates the total discounted reward of taking action `a` in state `s`
and acting well afterwards. After every step the agent nudges that estimate
toward a better one:

    Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]

The bracket is the TD error (target minus current estimate). At a real ending
(goal or pit) the target is just `r`. Actions are chosen epsilon-greedily:
with probability epsilon a random action (explore), otherwise the action with
the highest Q (exploit); epsilon decays from 1.0 to 0.05.

## Hyperparameters

| Name | Default | Meaning |
|---|---|---|
| alpha | 0.1 | learning rate |
| gamma | 0.95 | discount factor |
| epsilon | 1.0 -> 0.05 | exploration, multiplied by 0.995 each episode |
| episodes | 3000 | training length |
| max steps | 100 | per-episode limit |

## Experiments included

Both versions run the same experiments (5 seeds each): learning rate
(0.01/0.1/0.5), discount (0.5/0.8/0.95/0.99), epsilon decay (0.9/0.995/0.999),
and reward structures (no step penalty, big step penalty, no wall penalty,
small goal reward, deadly pit). Metrics: success rate over the last 100
training episodes, greedy test success, greedy path length vs the optimal 15,
and episodes needed to reach 90% success.

## Observations from our runs (see your own output for exact numbers)

* A random agent reaches the goal in only about 1% of episodes; the trained agent finds the optimal 15-step path.
* Slow learning rate (0.01) needs more episodes to converge; 0.1 and 0.5 are similar on this small deterministic maze.
* Very fast epsilon decay (0.9) learns quickest here, because the maze is small; slow decay (0.999) wastes many episodes exploring.
* Removing the wall penalty makes the agent fail completely: bumping into a wall costs 0 while every real move costs -1, so the agent learns that standing still is the best option and exploration fades before it ever finds the goal. Reward design matters.
* Limitations: tabular Q-learning needs one table row per state, so it does not scale to huge or continuous state spaces; the maze is small and deterministic; results are averaged over only 5 seeds.
