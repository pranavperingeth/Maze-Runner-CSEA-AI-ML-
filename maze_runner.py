import numpy as np
import matplotlib as mp

maze = [
    "S..#....",
    ".#.#.##.",
    ".#...#X.",
    ".####.#.",
    "...X..#G",
]

rows = len(maze)
cols = len(maze[0])

moves = [(-1,0),(1,0),(0,1),(0,-1)]

n_states = rows*cols
n_actions = 4

start = ()
for i in range(rows):
    for j in range(cols):
        if maze[i][j] == S:
            start = (i,j)
r_goal = 100
r_step = -1
r_pit = -50
r_wall = -10

alpha = 0.1
gamma = .05
eps_start, eps_min, eps_decay = 1.0,0.05,0.995

Q = np.zeroes((rows*cols,4))





def state() :
    return row*cols + col