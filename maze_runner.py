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
        if maze[i][j] == 'S':
            start = (i,j)
r_goal = 100
r_step = -1
r_pit = -50
r_wall = -10

alpha = 0.1
gamma = .05
eps_start, eps_min, eps_decay = 1.0,0.05,0.995
episodes, max_steps = 3000, 100


Q = np.zeros((rows*cols,4))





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

print(step((0, 0), 0))   # up off the map  -> (-10, (0, 0), False)
print(step((0, 0), 3))   # right           -> (-1, (0, 1), False)
print(step((0, 2), 3))   # right into '#'  -> (-10, (0, 2), False)
print(step((3, 7), 1))   # down into G     -> (100, (4, 7), True)
print(step((1, 7), 1))   # down            -> (-1, (2, 7), False)
print(step((2, 7), 2))   # left into X     -> (-50, (2, 6), True)
