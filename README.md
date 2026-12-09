<div align="center">

<img src="assets/banner.jpg" alt="Maze Runner — Tabular Q-Learning Banner" width="100%" />

<br />
<br />

# 🧭 Maze Runner — CSEA AI/ML

**An autonomous Reinforcement Learning agent that learns to navigate hazardous grid mazes from scratch using Tabular Q-Learning and $\varepsilon$-greedy exploration — implemented in standalone Python, Gymnasium, and native C++17.**

<p>
  <a href="https://pranavperingeth.github.io/Maze-Runner-CSEA-AI-ML-/">
    <img src="https://img.shields.io/badge/Live%20Web%20App-Launch%20Sandbox-38bdf8?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Launch Live Web App" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++17" />
  <img src="https://img.shields.io/badge/HTML5%20%2F%20JS-Web%20Worker-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" alt="HTML5 / JS Web Worker" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Gymnasium-0081A5?style=for-the-badge&logo=openaigym&logoColor=white" alt="Gymnasium" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
</p>

<p>
  <img src="https://img.shields.io/badge/Algorithm-Tabular%20Q--Learning-f59e0b?style=flat-square" alt="Tabular Q-Learning" />
  <img src="https://img.shields.io/badge/Exploration-%CE%B5--Greedy%20Decay-10b981?style=flat-square" alt="Epsilon-Greedy" />
  <img src="https://img.shields.io/badge/Club-CSEA%20AI%2FML-3b82f6?style=flat-square" alt="CSEA AI/ML" />
</p>

[Overview](#-overview) •
[Visual Results](#-visual-results) •
[How It Works](#-how-it-works) •
[Quick Start](#-quick-start) •
[Experiments](#-experiments--key-findings) •
[Project Structure](#-project-structure)

</div>

---

## 🎯 Overview

**Maze Runner** demonstrates how a reinforcement learning agent with **zero prior knowledge** of its environment learns to escape a maze filled with walls (`#`) and fatal pits (`X`) solely through trial, error, and scalar reward signals.

Rather than relying on a black-box RL library, this repository provides **four complementary implementations** of the same Q-learning algorithm:

| Implementation | Location | Highlights |
| :--- | :--- | :--- |
| **Interactive Web App** | [`docs/`](docs/) ([Live Demo](https://pranavperingeth.github.io/Maze-Runner-CSEA-AI-ML-/)) | Zero-dependency static app running Q-learning live in a Web Worker. Customize grid size (`5×5`–`51×51`), number of pits/holes (`X`), paint cells manually, tune all hyperparameters & rewards, and watch Before/After animations with policy arrows, Q-heatmap, and live learning curves. |
| **Standalone Python** | [`maze_runner.py`](maze_runner.py) | Built from scratch using only `numpy` and `matplotlib`. Trains an agent directly on a grid maze and exports before/after trajectories, learning curves, and the learned policy map. |
| **Modular Python + Gymnasium** | [`ai/`](ai/) (`main.py`, `maze_env.py`, `q_learning.py`, `visualize.py`, `experiments.py`) | Custom `gymnasium.Env` maze environment, BFS shortest-path optimality benchmark, animated GIF rollouts (`before_training.gif` / `after_training.gif`), and multi-seed hyperparameter & reward-shaping sweeps. |
| **Native C++17 + Plotter** | [`ai/maze_qlearning.cpp`](ai/maze_qlearning.cpp) & [`ai/plot_results.py`](ai/plot_results.py) | Zero-dependency, high-speed C++17 Q-learning engine with ASCII terminal rendering, 5-seed experiment suite exported to CSV, and a Pandas/Matplotlib visualization script. |

---

## 📊 Visual Results

### Before vs. After Training
An untrained random agent wanders blindly and almost never reaches the goal. After Q-learning converges, the greedy policy navigates cleanly around walls and pits straight to the target:

<p align="center">
  <img src="before_after.png" alt="Before vs After Training Comparison" width="95%" />
</p>

### Learning Curves
Tracking **total reward**, **steps per episode**, and **success rate** (raw + 100-episode moving average) shows the transition from early exploration to stable, near-100% convergence:

<p align="center">
  <img src="learning_curves.png" alt="Training Learning Curves" width="95%" />
</p>

### Learned Policy Map
Each visited cell displays the highest-value action (`↑`, `↓`, `←`, `→`) from the converged Q-table, forming a vector field guiding the agent to `G` while steering clear of red pits (`X`):

<p align="center">
  <img src="policy.png" alt="Learned Policy Arrows" width="75%" />
</p>

---

## 🧠 How It Works

### 1. The Grid Environment
Every cell `(row, col)` is mapped to a discrete integer state `s = row * cols + col`, and the agent chooses from 4 discrete actions: `0 = UP`, `1 = DOWN`, `2 = LEFT`, `3 = RIGHT`.

| Symbol | Cell Type | Color in Plots | Default Reward | Episode Effect |
| :---: | :--- | :--- | :---: | :--- |
| `S` | **Start** | 🔵 Blue | `-1` (if revisited) | Agent spawn position |
| `.` | **Open Path** | ⬜ White | `-1` | Encourages shortest paths |
| `#` | **Wall / Border** | ⬛ Dark Gray | `-10` | Blocked — agent stays in place |
| `X` | **Pit (Hazard)** | 🟥 Red | `-50` | **Terminates episode (Failure)** |
| `G` | **Goal** | 🟩 Green | `+100` | **Terminates episode (Success)** |

Episodes also **truncate** if the agent hits `max_steps` without reaching a terminal cell, preventing infinite loops.

### 2. Tabular Q-Learning Update
The agent maintains a Q-table $Q(s, a)$ of shape `(num_states, 4)` initialized to zeros. After taking action $a$ in state $s$, receiving reward $r$, and landing in state $s'$, it updates its estimate via the Bellman temporal-difference rule:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[ \underbrace{r + \gamma \max_{a'} Q(s', a')}_{\text{TD Target}} - Q(s, a) \Big]$$

* When $s'$ is a **terminal state** (`G` or `X`), there are no future rewards, so $\text{Target} = r$.
* $\alpha$ (**learning rate**) controls how aggressively new experience overwrites old estimates.
* $\gamma$ (**discount factor**) balances immediate rewards against future rewards.

### 3. Exploration vs. Exploitation ($\varepsilon$-Greedy)
To discover the goal before locking into a path, the agent uses decaying $\varepsilon$-greedy action selection:
* With probability $\varepsilon$, pick a **random action** (explore).
* Otherwise, pick $\arg\max_a Q(s, a)$ (exploit).
* After every episode, decay exploration: $\varepsilon \leftarrow \max(\varepsilon_{\min},\ \varepsilon \cdot \varepsilon_{\text{decay}})$.

```mermaid
flowchart LR
    A["Reset Maze (s = S)"] --> B{"rand() < ε ?"}
    B -- Yes --> C["Explore: Random Action a"]
    B -- No --> D["Exploit: argmax Q(s, a)"]
    C --> E["Step Environment → (s', r, done)"]
    D --> E
    E --> F["Update Q(s, a) via TD Error"]
    F --> G{"done or max_steps?"}
    G -- No --> B
    G -- Yes --> H["Decay ε & Log Episode"]
    H --> A
```

---

## 🚀 Quick Start

### Clone the Repository
```bash
git clone https://github.com/pranavperingeth/Maze-Runner-CSEA-AI-ML-.git
cd Maze-Runner-CSEA-AI-ML-
```

### Interactive Web App (`docs/`)
Run the interactive sandbox locally with any static HTTP server (no build step required):
```bash
python3 -m http.server -d docs 8080
```
Then open `http://localhost:8080` in your browser.

**Deploy to GitHub Pages (zero-config):**
1. Go to your repository **Settings → Pages**.
2. Under **Build and deployment**, set **Source** to **Deploy from a branch**.
3. Select branch **`main`** and folder **`/docs`**, then click **Save**.
4. Your live app will be available at `https://pranavperingeth.github.io/Maze-Runner-CSEA-AI-ML-/`.

### Option 1: Standalone Python (`maze_runner.py`)
Only requires `numpy` and `matplotlib`:
```bash
pip install numpy matplotlib
python3 maze_runner.py
```
This trains the Q-table and generates `learning_curves.png`, `before_after.png`, and `policy.png` in the project root.

### Option 2: Modular Python + Gymnasium Suite (`ai/`)
Includes GIF animations and full hyperparameter/reward-shaping experiments:
```bash
cd ai
pip install -r requirements.txt

# Run full pipeline (training, plots, GIFs, and 5-seed experiments)
python3 main.py

# Quick run (skip multi-seed experiments)
python3 main.py --skip-experiments

# Customize episode count
python3 main.py --episodes 5000
```
Outputs are saved in `ai/outputs/`:
* `before_after.png`, `learning_curves.png`, `policy.png`
* `before_training.gif`, `after_training.gif`
* `experiments_alpha.png`, `experiments_gamma.png`, `experiments_eps_decay.png`, `experiments_rewards.png`
* `experiments_summary.csv`

### Option 3: Native C++17 Engine (`ai/maze_qlearning.cpp`)
Compile with any C++17 compiler (`g++` or `clang++`):
```bash
cd ai
g++ -O2 -std=c++17 maze_qlearning.cpp -o maze
./maze
```
This prints ASCII before/after paths, the learned policy grid, and a 5-seed experiment table, while exporting raw logs to `ai/results/*.csv`. To plot the C++ results:
```bash
pip install matplotlib pandas
python3 plot_results.py
```

---

## ⚙️ Hyperparameters

| Parameter | Symbol | Default (`ai/` 5×8 Maze) | Meaning |
| :--- | :---: | :---: | :--- |
| Learning Rate | $\alpha$ | `0.1` | Step size for TD updates |
| Discount Factor | $\gamma$ | `0.95` | Weight given to future rewards |
| Initial Exploration | $\varepsilon_{\text{start}}$ | `1.0` | Start 100% random |
| Minimum Exploration | $\varepsilon_{\min}$ | `0.05` | Exploration floor |
| Exploration Decay | $\varepsilon_{\text{decay}}$ | `0.995` | Multiplicative decay per episode |
| Training Episodes | `episodes` | `3000` | Total training episodes (scaled up for larger grids) |
| Step Limit | `max_steps` | `100` | Max steps per episode before truncation |

---

## 🧪 Experiments & Key Findings

Both the Python (`ai/experiments.py`) and C++17 (`ai/maze_qlearning.cpp`) suites run systematic **5-seed experiments** across 4 axes on the benchmark 5×8 maze (BFS optimal path = **15 steps**):

1. **Learning Rate ($\alpha$):** `0.01`, `0.1`, `0.5`
2. **Discount Factor ($\gamma$):** `0.5`, `0.8`, `0.95`, `0.99`
3. **Exploration Decay ($\varepsilon_{\text{decay}}$):** `0.9`, `0.995`, `0.999`
4. **Reward Shaping:** baseline, no step penalty (`0`), big step penalty (`-5`), no wall penalty (`0`), small goal reward (`+10`), and deadly pit (`-200`).

### Takeaways
* **Random vs. Learned:** An untrained random agent reaches the goal in only **~1%** of episodes on the 5×8 maze (and **0.0%** on larger grids); the trained Q-learning agent reliably converges to the optimal path.
* **Reward Design Is Critical:** Setting the wall penalty to `0` while keeping a `-1` step penalty causes **total failure** — the agent discovers that repeatedly bumping into a wall yields `0` reward (better than `-1` per step), so it learns to stand still and never reaches the goal.
* **Learning Rate & Decay Tradeoffs:** Very low $\alpha = 0.01$ converges slowly; very slow $\varepsilon_{\text{decay}} = 0.999$ wastes episodes over-exploring on small deterministic grids, whereas larger mazes benefit from longer exploration and higher episode budgets.
* **Tabular Limits:** Because the Q-table stores one row per cell, memory and exploration time grow with grid area — motivating function approximation (e.g., DQN) for massive or continuous spaces.

---

## 📁 Project Structure

```text
Maze-Runner-CSEA-AI-ML-/
├── assets/
│   └── banner.jpg              # Project hero banner
├── docs/                       # Deployable interactive web app (GitHub Pages / Vercel / Netlify)
│   ├── index.html              # Layout, controls & canvas workspace
│   ├── styles.css              # Dark-mode styling & responsive layout
│   ├── maze.js                 # Solvable maze generator, pit placer, BFS & auto-tune
│   ├── worker.js               # Tabular Q-learning Web Worker engine
│   ├── renderer.js             # High-DPI maze, heatmap, policy & chart renderers
│   └── app.js                  # UI orchestration & animated rollout playback
├── maze_runner.py              # Standalone NumPy + Matplotlib Q-learning script
├── before_after.png            # Random vs. trained agent path comparison
├── learning_curves.png         # Reward, steps, and success rate curves
├── policy.png                  # Learned greedy policy arrow map
├── ai/
│   ├── maze_env.py             # Gymnasium-compatible MazeEnv + BFS shortest path
│   ├── q_learning.py           # Modular Q-learning, ε-greedy, and evaluation helpers
│   ├── visualize.py            # Matplotlib figures & Pillow GIF animations
│   ├── experiments.py          # 5-seed hyperparameter & reward-shaping sweeps
│   ├── main.py                 # Python CLI runner (train, plot, animate, benchmark)
│   ├── requirements.txt        # Python dependencies for ai/
│   ├── maze_qlearning.cpp      # Native C++17 Q-learning engine + experiment runner
│   ├── plot_results.py         # Plots CSV outputs generated by the C++17 binary
│   └── README.md               # Implementation notes for the ai/ suite
└── README.md                   # You are here
```

---

<div align="center">
  <sub>Built for <strong>CSEA AI/ML</strong> • Powered by Tabular Q-Learning</sub>
</div>
