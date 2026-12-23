# Maze Runner · Tabular Q-learning in Python

[**Python source**](maze_runner.py) · [Experiment report](report.md) · [Interactive demo](https://pranavperingeth.github.io/Maze-Runner-CSEA-AI-ML-/)

![Maze Runner](assets/banner.jpg)

Can an agent find the shortest safe path using only the rewards it earns along the way? In [`maze_runner.py`](maze_runner.py), a NumPy table stores what the agent learns about moving up, down, left and right. The agent starts with no route, explores a 5 × 8 maze and learns which moves lead to the goal.

**In six seeded Python runs, the trained agent finished in 15 steps every time.** Breadth-first search independently found the same shortest distance. The agent never sees the BFS route during training.

## Run the Python project

Use Python 3 with NumPy and Matplotlib. Run these commands from a terminal.

```bash
git clone https://github.com/pranavperingeth/Maze-Runner-CSEA-AI-ML-.git
cd Maze-Runner-CSEA-AI-ML-
python -m pip install numpy matplotlib
python maze_runner.py
```

The script prints the success rate over the last 100 training episodes. Close each plot window to advance to the next figure. Each run writes three PNGs to the current directory, replacing files with the same names. The [report](report.md#reproduce-the-python-results) includes a seeded version that runs without plot windows.

## Read the results

![A random walk and a trained route on the same maze](before_after.png)

The left panel shows one random walk. Its percentage comes from 1,000 random episodes. The right panel shows a greedy run after training, with exploration turned off.

| Python output | What to look for |
| --- | --- |
| [before_after.png](before_after.png) | Does the trained path avoid both pits and reach the goal? |
| [learning_curves.png](learning_curves.png) | Compare reward, episode length and success together. A short episode can also mean the agent fell into a pit. |
| [policy.png](policy.png) | Follow the best action from each cell. The script omits arrows where all four values are equal. |

<details>
<summary>View the learning curves and policy</summary>

![Reward, steps and success across training](learning_curves.png)

![Best learned direction at each cell](policy.png)

</details>

## Follow the code

1. [`state` and `step`](maze_runner.py) turn a position into a table index and apply the maze rules. A move costs 1, a wall collision costs 10, a pit costs 50 and the goal pays 100.
2. `choose_action` explores with probability ε. Otherwise it picks the first maximum in the row using `np.argmax`.
3. `train` updates one entry per transition for 3,000 episodes, with up to 100 actions per episode. The learning rate is 0.1 and the discount factor is 0.95. Exploration starts at 1.0 and decays by a factor of 0.995 to a floor of 0.05.
4. `run_episode` evaluates random and learned behavior. Matplotlib draws the routes, training curves and policy.

## Try the same maze in your browser

[Open Maze Runner](https://pranavperingeth.github.io/Maze-Runner-CSEA-AI-ML-/). **Classic** loads the Python maze and its training settings. Choose **Watch Random**, then **Train Agent**. Compare **Path / BFS** with the 15-step benchmark. Try the heatmap to see how values change across cells, or edit the maze and retrain.

The demo trains a fresh JavaScript agent in your browser. It uses the same Q-learning rule and renders the results live. The [report explains the rendering pipeline](report.md#how-the-live-demo-works) and why individual runs can differ. To serve the demo locally, run `python -m http.server 8080 --directory docs` and open [localhost:8080](http://localhost:8080).

## Additional implementations

- [Modular Python and Gymnasium](ai/main.py) separates the [environment](ai/maze_env.py), [training](ai/q_learning.py), [visualizations](ai/visualize.py) and [experiments](ai/experiments.py). From `ai/`, run `python -m pip install -r requirements.txt` and `python main.py`. Add `--skip-experiments` for a quick run or `--episodes 5000` to change the budget.
- [C++17 comparison](ai/maze_qlearning.cpp) provides a separate benchmark. See the [appendix](report.md#supplementary-benchmark-c) for its results and build commands. [plot_results.py](ai/plot_results.py) plots the CSVs using pandas and Matplotlib.
