# Maze Runner · Learning a safe route in Python

[Python implementation](maze_runner.py) · [Live demonstration](https://pranavperingeth.github.io/Maze-Runner-CSEA-AI-ML-/) · [Setup](README.md)

## Research question

Can an agent learn the shortest safe route through a maze without receiving a path or a distance-to-goal signal? On the fixed 5 × 8 maze in [`maze_runner.py`](maze_runner.py), the greedy policy reached the goal in **15 steps in all six seeded runs**. The result matches the shortest safe distance computed independently by breadth-first search (BFS).

## Python implementation

The maze has a start in the upper left, a goal in the lower right and two pits. The agent observes its position. The function `state` maps a cell to `row * 8 + column`. NumPy initializes a 40 × 4 table of zeros, with one column each for up, down, left and right. The table includes rows for walls, although the agent cannot enter them.

| Result of an action | Reward | Next state |
| --- | ---: | --- |
| Move to a free cell | −1 | Adjacent cell |
| Hit a wall or boundary | −10 | Same cell |
| Fall into a pit | −50 | Episode ends |
| Reach the goal | +100 | Episode ends |

Each episode begins at the start. With probability $\epsilon$, `choose_action` samples one of the four moves uniformly. Otherwise `np.argmax` takes the first action with the highest value. After `step` returns the reward and next position, `train` changes one table entry.

$$
Q(s,a) \leftarrow Q(s,a)+\alpha\left[y-Q(s,a)\right]
$$

For an ordinary transition, $y=r+\gamma\max_{a'}Q(s',a')$. At a pit or the goal, $y=r$ because no actions follow. The 100-step time limit stops the loop after the update, so a nonterminal final move still includes the estimated future value.

Each run trains for 3,000 episodes with $\alpha=0.1$ and $\gamma=0.95$. After each episode, exploration follows $\epsilon\leftarrow\max(0.05,0.995\epsilon)$, starting at 1.0.

## Python results

I evaluated each table with exploration turned off. For comparison, the script also tests a uniformly random agent 1,000 times per seed. The middle column below measures training while exploration is still active. The last column measures a single greedy evaluation per seed.

| Python seed | Random wins out of 1,000 | Wins in final 100 training episodes | Greedy steps to goal |
| ---: | ---: | ---: | ---: |
| 42 | 13 | 100 | 15 |
| 1000 | 13 | 99 | 15 |
| 1001 | 19 | 100 | 15 |
| 1002 | 23 | 96 | 15 |
| 1003 | 10 | 100 | 15 |
| 1004 | 9 | 99 | 15 |
| **Combined** | **87 / 6,000 (1.45%)** | **594 / 600 (99%)** | **15 in all six runs** |

The seed 42 route went right twice, down twice, right twice, up twice, right three times and down four times. The agent made 14 ordinary moves and then reached the goal, earning $14(-1)+100=86$. BFS treats pits and walls as blocked and confirms that a safe route cannot be shorter. It supplies no training targets.

![Example random and greedy paths produced by the Python script](before_after.png)

The saved figures illustrate the script’s output. The [learning curves](learning_curves.png) show the training history, and the [policy map](policy.png) shows which direction has the highest value at each learned cell. The table above comes from the seeded reruns. The repository images may represent another run.

## How the live demo works

[Open the sandbox](https://pranavperingeth.github.io/Maze-Runner-CSEA-AI-ML-/) and select **Classic** to compare against the Python experiment. GitHub Pages serves static files from `main/docs`. The browser runs its own JavaScript implementation of Q-learning. No Python server, saved Q-table or stream of precomputed images is involved.

1. **Build the environment.** [maze.js](docs/maze.js) loads the same five rows as the Python script or generates a custom layout. BFS checks that a route exists and supplies the shortest safe distance.
2. **Train in the browser.** When you click **Train Agent**, [app.js](docs/app.js) sends the grid, rewards and training settings to a Web Worker built from [engine.js](docs/engine.js). The worker updates the table in batches. If workers are unavailable, the same engine runs in batches on the main thread.
3. **Display progress.** Between batches the engine sends a table snapshot, episode count, ε, recent success rate and grouped averages of reward, steps and wins. [renderer.js](docs/renderer.js) draws these on HTML Canvas. The policy arrows show high-value actions. The heatmap compares each cell’s best action value with the range across the grid.
4. **Replay the route.** The trained agent takes a greedy walk. The browser uses `requestAnimationFrame` to animate the recorded positions and trail. Playback speed affects only the replay. Reduced-motion mode shows the finished route immediately.

**Why the numbers can differ.** The browser breaks ties randomly and evaluates 200 random walks. The Python script chooses the first maximum and evaluates 1,000 random walks. The browser also uses a separate random number generator. Compare route lengths on the same maze and settings before comparing success percentages.

## Limits

Six seeds test training variability on one layout. Changing the walls changes what an action means at a given position. A broader evaluation would train fresh tables on multiple solvable layouts and measure the gap between each greedy path and its BFS distance. Success and path length should be reported together because a fall into a pit can also end an episode quickly.

## Reproduce the Python results

Install NumPy and Matplotlib as shown in the [README](README.md). Save this snippet as `reproduce.py` next to `maze_runner.py` and run `python reproduce.py`. It runs the original script in a temporary directory so the repository figures stay intact. The measured environment used Python 3.12.16, NumPy 2.3.5 and Matplotlib 3.10.8.

```python
import os
import random
import runpy
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

script = Path(__file__).resolve().with_name("maze_runner.py")
original = Path.cwd()
with tempfile.TemporaryDirectory() as work:
    try:
        os.chdir(work)
        for seed in (42, 1000, 1001, 1002, 1003, 1004):
            random.seed(seed)
            run = runpy.run_path(str(script))
            steps = len(run["after"]) - 1 if run["ok_a"] else "failed"
            print(seed, run["wins"], sum(run["suc_log"][-100:]), steps)
            plt.close("all")
    finally:
        os.chdir(original)
```

## Supplementary benchmark (C++)

The following earlier measurements come from [the separate C++ implementation](ai/maze_qlearning.cpp). They are retained for comparison and are excluded from the Python totals above. The C++ agent breaks ties randomly.

The main run used seed 42. A random policy reached the goal **9 times in 1,000 episodes**. After 3,000 training episodes, the agent succeeded in 96 of the final 100. With exploration switched off, it reached the goal in **15 steps**, matching BFS. Its return was 86 because it made 14 ordinary moves before earning the goal reward.

The sweep trained a fresh table for each seed from 1000 through 1004. Baseline settings were $\alpha=0.1$, $\gamma=0.95$ and initial $\epsilon=1$. Each episode multiplied exploration by 0.995 down to a floor of 0.05.

| Change from baseline | Final 100 success, mean | Greedy wins | Steps per win | Mean episode to 90% |
|---|---:|---:|---:|---:|
| Baseline | 98.6% | 5/5 | 15 | 296.4 |
| Learning rate 0.01 | 99.2% | 5/5 | 15 | 420.4 |
| Learning rate 0.50 | 98.6% | 5/5 | 15 | 275.8 |
| Exploration decay 0.900 | 98.8% | 5/5 | 15 | 106.2 |
| Exploration decay 0.999 | 98.8% | 5/5 | 15 | 952.0 |
| Free ordinary moves | 98.8% | 5/5 | 15 | 278.8 |
| Free wall collisions | 0% | 0/5 | — | Never |

Each seed contributes one greedy rollout. The last column measures the first complete 100-episode window containing at least 90 wins, averaged across seeds that reached it.

### Interpreting the C++ sweep

Faster exploration decay reached the training threshold sooner. The threshold also depends on how often the agent still takes random actions, so it cannot isolate how quickly the table learned a good route.

Free wall collisions create a zero-reward way to stay in place while ordinary moves still cost a point. Before the goal reward propagates back to the start, repeatedly trying a wall can look preferable to moving. This is a plausible explanation for the failure. Logging collision counts would test it directly.


### Reproduce the C++ benchmark

From the repository root, run the following in a clean working directory for results. The executable writes CSVs under `results/`.

```bash
g++ -O2 -std=c++17 ai/maze_qlearning.cpp -o maze
./maze
cat results/summary.csv
```

The reported run used GCC 14.2.0 and source revision `34be295`. The summary aggregates five seeds. Individual sweep curves record only the first seed.

