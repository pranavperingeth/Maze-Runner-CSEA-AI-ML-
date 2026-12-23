# Maze Runner | Learning a route through a hazardous grid

A tabular Q-learning agent learned the shortest safe route through a 5 × 8 maze in all five baseline runs. The most informative result came from changing a single reward. When wall collisions cost nothing, all five greedy evaluations failed.

## Problem and design

The agent knows its current cell and chooses up, down, left or right. A normal move costs 1 point. Walking into a wall or boundary costs 10 and leaves the agent in place. Reaching the goal earns 100 and falling into a pit costs 50. Both end the episode. A 100-step cap stops unproductive runs.

The [C++ implementation](ai/maze_qlearning.cpp) stores four action values per cell. During training, the agent samples a random action with probability $\epsilon$ and otherwise chooses a highest-valued action, breaking ties randomly. After each transition it updates just one entry.

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]
$$

At the goal or a pit, the target is just the immediate reward. A time limit ends the rollout but still permits a future-value estimate. This distinction prevents the arbitrary cap from making an ordinary cell look terminal.

Breadth-first search treats walls and pits as blocked. It provides an independent answer to the question of route length without supplying actions to the learner. The [Python implementation](ai/q_learning.py) and [interactive app](docs/index.html) offer other ways to inspect the policy. All measurements below use C++.

## Experiment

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

## Interpretation and limits

Faster exploration decay reached the training threshold sooner. The threshold also depends on how often the agent still takes random actions, so it cannot isolate how quickly the table learned a good route.

Free wall collisions create a zero-reward way to stay in place while ordinary moves still cost a point. Before the goal reward propagates back to the start, repeatedly trying a wall can look preferable to moving. This is a plausible explanation for the failure. Logging collision counts would test it directly.

All five seeds shared one map. To test how reliably the method learns on new layouts, train fresh tables on multiple solvable mazes and compare greedy path length with each maze's BFS distance. A table indexed only by position cannot encode a changed wall layout.

## Reproduction

From the repository root, run the following in a clean working directory for results. The executable writes CSVs under `results/`.

```bash
g++ -O2 -std=c++17 ai/maze_qlearning.cpp -o maze
./maze
cat results/summary.csv
```

The reported run used GCC 14.2.0 and source revision `34be295`. The summary aggregates five seeds. Individual sweep curves record only the first seed.
