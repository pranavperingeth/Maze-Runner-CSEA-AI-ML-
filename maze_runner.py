import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import random

maze = [
    "S..#....",
    ".#.#.##.",
    ".#...#X.",
    ".####.#.",
    "...X..#G",
]

rows = len(maze)
cols = len(maze[0])

moves = [(-1,0),(1,0),(0,-1),(0,1)]

n_states = rows*cols
n_actions = 4

start = ()
for i in range(rows):
    for j in range(cols):
        if maze[i][j] == 'S':
            start = (i,j)
r_goal = 100
r_step = -1
r_pit = -50
r_wall = -10

alpha = 0.1
gamma = .95
eps_start, eps_min, eps_decay = 1.0,0.05,0.995
episodes, max_steps = 3000, 100







def state(pos) :
    reward = -1
    row, col = pos
    return row*cols +col

def step(pos,action):
    reward = -10
    
    row, col = pos
    nr = row + moves[action][0]
    nc = col + moves[action][1]

    if (nr<0 or nr >= rows or nc <0 or nc >= cols or maze[nr][nc] == '#') :
        return -10,pos,False
    pos = (nr,nc)
    if maze[nr][nc] == 'G':
       

        return 100,pos,True
    
    elif maze[nr][nc] == 'X':
        
        return -50,pos,True
    
    return -1, pos , False

"""print(step((0, 0), 0))   # up off the map  -> (-10, (0, 0), False)
print(step((0, 0), 3))   # right           -> (-1, (0, 1), False)
print(step((0, 2), 3))   # right into '#'  -> (-10, (0, 2), False)
print(step((3, 7), 1))   # down into G     -> (100, (4, 7), True)
print(step((1, 7), 1))   # down            -> (-1, (2, 7), False)
print(step((2, 7), 2))   # left into X     -> (-50, (2, 6), True)
"""

def choose_action(Q,s,eps) :
    if random.random() < eps :
        return random.randint(0,3)
    else :
        return int(np.argmax(Q[s,:]))

def train():

    Q = np.zeros((rows*cols,4))
    eps = eps_start
    r_log = []
    stp_log = []
    suc_log = []
    for episode in range(episodes):
        pos = start
        steps = 0
        done = False
        total = 0
        while not done and steps < max_steps:
            s = state(pos)
            a = choose_action(Q,s,eps)
            r, n_pos, done = step(pos,a)
            s2 = state(n_pos)
            if done : target = r
            else : target = r + gamma* max(Q[s2])
            Q[s,a] += alpha * (target - Q[s,a])
            pos = n_pos
            steps += 1
            total += r
        eps = max(eps_min, eps*eps_decay)
        r_log.append(total)
        stp_log.append(steps)
        suc_log.append(1 if r == 100 else 0)
    return Q, r_log, stp_log,suc_log


              




# ---------- run training ----------
Q, r_log, stp_log, suc_log = train()
print("success (last 100):", sum(suc_log[-100:]) / 100)

# ---------- helpers ----------
def moving_avg(x, w=100):
    return np.convolve(x, np.ones(w) / w, mode='valid')

def run_episode(Q, eps):
    pos = start
    path = [pos]
    done = False
    steps = 0
    r = 0
    while not done and steps < max_steps:
        a = choose_action(Q, state(pos), eps)
        r, pos, done = step(pos, a)
        path.append(pos)
        steps += 1
    return path, r == 100

codes = {'.': 0, '#': 1, 'S': 2, 'G': 3, 'X': 4}
cmap = ListedColormap(["white", "#444444", "#4c8bf5", "#3cb371", "#e55353"])

def draw_maze(ax, path=None, title=""):
    img = [[codes[ch] for ch in row] for row in maze]
    ax.imshow(img, cmap=cmap, vmin=0, vmax=4)
    if path:
        ax.plot([p[1] for p in path], [p[0] for p in path], "-o", color="orange")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

# ---------- 1) learning curves ----------
def plot_curves(r_log, stp_log, suc_log, w=100):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, d, t in zip(ax, [r_log, stp_log, suc_log],
                       ["Reward per episode", "Steps per episode", "Success rate"]):
        a.plot(d, alpha=0.2, label="raw")
        a.plot(range(w - 1, len(d)), moving_avg(d, w), label=f"{w}-episode average")
        a.set_title(t)
        a.set_xlabel("episode")
        a.legend()
    plt.tight_layout()
    plt.savefig("learning_curves.png", dpi=120)
    plt.show()

plot_curves(r_log, stp_log, suc_log)

# ---------- 2) before vs after ----------
Q0 = np.zeros((n_states, 4))
wins = sum(run_episode(Q0, 1.0)[1] for _ in range(1000))
rate = wins / 10

# show a typical failed random run (falls back to any run if none failed)
before, ok_b = run_episode(Q0, 1.0)
for _ in range(100):
    if not ok_b:
        break
    before, ok_b = run_episode(Q0, 1.0)
after, ok_a = run_episode(Q, 0.0)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
draw_maze(ax[0], before,
          f"BEFORE: random agent ({rate:.1f}% reach goal)\n"
          f"{'success' if ok_b else 'failed'}, {len(before) - 1} steps")
draw_maze(ax[1], after,
          f"AFTER: trained agent\n"
          f"{'success' if ok_a else 'failed'}, {len(after) - 1} steps")
plt.tight_layout()
plt.savefig("before_after.png", dpi=120)
plt.show()

# ---------- 3) learned policy (arrows) ----------
arrows = ["↑", "↓", "←", "→"]          # needs moves = up, down, left, right
fig, ax = plt.subplots(figsize=(6, 4))
draw_maze(ax, None, "Learned policy (best action per cell)")
for r in range(rows):
    for c in range(cols):
        if maze[r][c] in ".S":
            q = Q[state((r, c))]
            if q.max() != q.min():      # skip cells the agent never learned
                ax.text(c, r, arrows[int(np.argmax(q))],
                        ha="center", va="center", fontsize=16)
plt.tight_layout()
plt.savefig("policy.png", dpi=120)
plt.show()