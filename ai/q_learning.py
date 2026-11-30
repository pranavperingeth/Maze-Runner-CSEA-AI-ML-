"""Tabular Q-learning with epsilon-greedy exploration."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Hyper:
    alpha: float = 0.1        # learning rate
    gamma: float = 0.95       # discount factor
    eps_start: float = 1.0    # initial exploration probability
    eps_min: float = 0.05     # exploration floor
    eps_decay: float = 0.995  # eps *= eps_decay after every episode
    episodes: int = 3000


def greedy_action(q_row, rng):
    """Best action for a state; ties (e.g. all zeros) broken randomly."""
    best = np.flatnonzero(q_row == q_row.max())
    return int(rng.choice(best))


def choose_action(q_row, eps, rng):
    """Epsilon-greedy: explore with probability eps, otherwise exploit."""
    if rng.random() < eps:
        return int(rng.integers(len(q_row)))   # explore: random action
    return greedy_action(q_row, rng)           # exploit: best known action


def train(env, h: Hyper, seed=0):
    """Train a Q-table. Returns (Q, log) where log holds per-episode metrics."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    eps = h.eps_start
    log = {"reward": [], "steps": [], "success": [], "eps": []}

    for ep in range(h.episodes):
        s, _ = env.reset(seed=seed if ep == 0 else None)
        total, done, success = 0.0, False, False

        while not done:
            a = choose_action(Q[s], eps, rng)
            s2, r, terminated, truncated, info = env.step(a)

            # ---- the Q-learning update ----
            # target = reward + gamma * value of the best action in next state.
            # At a real ending (goal/pit) there is no future: target = reward.
            target = r if terminated else r + h.gamma * Q[s2].max()
            td_error = target - Q[s, a]          # how wrong the old estimate was
            Q[s, a] += h.alpha * td_error        # nudge the estimate

            s, total = s2, total + r
            success = info["success"]
            done = terminated or truncated

        log["reward"].append(total)
        log["steps"].append(env.steps)
        log["success"].append(int(success))
        log["eps"].append(eps)
        eps = max(h.eps_min, eps * h.eps_decay)  # explore less over time

    return Q, {k: np.array(v) for k, v in log.items()}


def rollout(env, Q, eps=0.0, seed=0):
    """Play one episode. eps=1.0 -> random agent, eps=0.0 -> greedy agent."""
    rng = np.random.default_rng(seed)
    s, info = env.reset()
    path, total, done, success = [info["pos"]], 0.0, False, False
    while not done:
        a = choose_action(Q[s], eps, rng)
        s, r, terminated, truncated, info = env.step(a)
        path.append(info["pos"])
        total += r
        success = info["success"]
        done = terminated or truncated
    return {"path": path, "reward": total, "steps": env.steps, "success": success}


def random_agent_success_rate(env, n=1000, seed=0):
    """How often does an untrained (random) agent reach the goal?"""
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    wins, first_fail = 0, None
    for i in range(n):
        ro = rollout(env, Q, eps=1.0, seed=seed + i)
        wins += ro["success"]
        if not ro["success"] and first_fail is None:
            first_fail = ro
    return wins / n, first_fail


def moving_average(x, window=100):
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i + 1 - window)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def episodes_to_90(success, window=100):
    """First episode where the success rate over `window` episodes >= 90%."""
    ma = moving_average(success, window)
    idx = np.flatnonzero(ma[window - 1:] >= 0.9)
    return int(idx[0] + window) if len(idx) else -1
