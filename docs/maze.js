/**
 * Maze presets, guaranteed-solvable maze generator, pit placement,
 * BFS shortest-path validator, and grid-aware hyperparameter auto-tuning.
 */
(function (global) {
  "use strict";

  const CLASSIC_5X8 = [
    "S..#....",
    ".#.#.##.",
    ".#...#X.",
    ".####.#.",
    "...X..#G",
  ];

  const DIRS = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
  ];

  function cloneGrid(grid) {
    return grid.map((row) => row.slice());
  }

  function findCell(grid, target) {
    for (let r = 0; r < grid.length; r++) {
      for (let c = 0; c < grid[0].length; c++) {
        if (grid[r][c] === target) return [r, c];
      }
    }
    return null;
  }

  /**
   * Shortest path from S to G treating '#' and 'X' as impassable.
   * Returns { length, path } where length is -1 if unreachable.
   */
  function shortestPathBFS(grid) {
    const rows = grid.length;
    const cols = grid[0].length;
    const start = findCell(grid, "S");
    const goal = findCell(grid, "G");
    if (!start || !goal) return { length: -1, path: [] };

    const total = rows * cols;
    const parent = new Int32Array(total).fill(-1);
    const dist = new Int32Array(total).fill(-1);
    const queue = new Int32Array(total);
    let head = 0;
    let tail = 0;

    const startIdx = start[0] * cols + start[1];
    const goalIdx = goal[0] * cols + goal[1];
    dist[startIdx] = 0;
    queue[tail++] = startIdx;

    while (head < tail) {
      const idx = queue[head++];
      if (idx === goalIdx) {
        const path = [];
        let cur = goalIdx;
        while (cur !== -1) {
          path.push([Math.floor(cur / cols), cur % cols]);
          cur = parent[cur];
        }
        path.reverse();
        return { length: dist[goalIdx], path };
      }

      const r = Math.floor(idx / cols);
      const c = idx % cols;
      for (let d = 0; d < 4; d++) {
        const nr = r + DIRS[d][0];
        const nc = c + DIRS[d][1];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
        const ch = grid[nr][nc];
        if (ch === "#" || ch === "X") continue;
        const nIdx = nr * cols + nc;
        if (dist[nIdx] !== -1) continue;
        dist[nIdx] = dist[idx] + 1;
        parent[nIdx] = idx;
        queue[tail++] = nIdx;
      }
    }

    return { length: -1, path: [] };
  }

  function shuffleInPlace(arr) {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }

  /**
   * Generate a guaranteed-solvable maze of size rows x cols with up to numPits pits
   * and optional loopPercent% extra interior wall removals.
   */
  function generateMaze(rows, cols, numPits = 6, loopPercent = 12) {
    rows = Math.max(5, Math.min(51, Math.floor(rows)));
    cols = Math.max(5, Math.min(51, Math.floor(cols)));
    numPits = Math.max(0, Math.floor(numPits));
    loopPercent = Math.max(0, Math.min(50, Number(loopPercent) || 0));

    let grid;
    let start;
    let goal;

    if (rows < 7 || cols < 7) {
      // For very compact grids (5x5 - 6xN), carve a clean sparse grid with guaranteed path
      grid = Array.from({ length: rows }, () => Array(cols).fill("."));
      start = [0, 0];
      goal = [rows - 1, cols - 1];
      grid[start[0]][start[1]] = "S";
      grid[goal[0]][goal[1]] = "G";

      // Randomly sprinkle walls (~25%) while preserving S->G connectivity
      const candidates = [];
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          if ((r === start[0] && c === start[1]) || (r === goal[0] && c === goal[1])) continue;
          candidates.push([r, c]);
        }
      }
      shuffleInPlace(candidates);
      const wallTarget = Math.floor(candidates.length * 0.28);
      let placedWalls = 0;
      for (const [r, c] of candidates) {
        if (placedWalls >= wallTarget) break;
        grid[r][c] = "#";
        if (shortestPathBFS(grid).length === -1) {
          grid[r][c] = ".";
        } else {
          placedWalls++;
        }
      }
    } else {
      // Iterative randomized DFS maze carver on odd coordinates inside a bordered grid
      grid = Array.from({ length: rows }, () => Array(cols).fill("#"));
      start = [1, 1];
      const goalR = rows % 2 === 1 ? rows - 2 : rows - 2;
      const goalC = cols % 2 === 1 ? cols - 2 : cols - 2;
      goal = [goalR, goalC];

      const stack = [[1, 1]];
      grid[1][1] = ".";

      while (stack.length > 0) {
        const [r, c] = stack[stack.length - 1];
        const neighbors = [];
        for (const [dr, dc] of DIRS) {
          const nr = r + dr * 2;
          const nc = c + dc * 2;
          if (nr > 0 && nr < rows - 1 && nc > 0 && nc < cols - 1 && grid[nr][nc] === "#") {
            neighbors.push([nr, nc, r + dr, c + dc]);
          }
        }
        if (neighbors.length === 0) {
          stack.pop();
        } else {
          const pick = neighbors[Math.floor(Math.random() * neighbors.length)];
          grid[pick[2]][pick[3]] = ".";
          grid[pick[0]][pick[1]] = ".";
          stack.push([pick[0], pick[1]]);
        }
      }

      // Ensure even-dimension goal cells connect cleanly to an open neighbor
      if (grid[goal[0]][goal[1]] === "#") {
        grid[goal[0]][goal[1]] = ".";
        const adj = [
          [goal[0] - 1, goal[1]],
          [goal[0], goal[1] - 1],
        ];
        let connected = false;
        for (const [ar, ac] of adj) {
          if (ar > 0 && ac > 0 && grid[ar][ac] === ".") {
            connected = true;
            break;
          }
        }
        if (!connected && goal[0] > 1) {
          grid[goal[0] - 1][goal[1]] = ".";
        }
      }

      // Carve extra loops by knocking down interior walls that separate two open cells
      if (loopPercent > 0) {
        const breakable = [];
        for (let r = 1; r < rows - 1; r++) {
          for (let c = 1; c < cols - 1; c++) {
            if (grid[r][c] !== "#") continue;
            const horiz = grid[r][c - 1] === "." && grid[r][c + 1] === "." &&
                          grid[r - 1][c] === "#" && grid[r + 1][c] === "#";
            const vert = grid[r - 1][c] === "." && grid[r + 1][c] === "." &&
                         grid[r][c - 1] === "#" && grid[r][c + 1] === "#";
            if (horiz || vert) breakable.push([r, c]);
          }
        }
        shuffleInPlace(breakable);
        const toBreak = Math.floor((breakable.length * loopPercent) / 100);
        for (let i = 0; i < toBreak; i++) {
          const [r, c] = breakable[i];
          grid[r][c] = ".";
        }
      }

      grid[start[0]][start[1]] = "S";
      grid[goal[0]][goal[1]] = "G";
    }

    // Find guaranteed safe path before placing pits
    const safeBFS = shortestPathBFS(grid);
    const safeSet = new Set(safeBFS.path.map(([r, c]) => r * cols + c));

    // Place pits only on open cells NOT on the guaranteed safe path
    const openOffPath = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (grid[r][c] === "." && !safeSet.has(r * cols + c)) {
          openOffPath.push([r, c]);
        }
      }
    }
    shuffleInPlace(openOffPath);

    let pitsPlaced = 0;
    for (let i = 0; i < openOffPath.length && pitsPlaced < numPits; i++) {
      const [r, c] = openOffPath[i];
      grid[r][c] = "X";
      pitsPlaced++;
    }

    const finalBFS = shortestPathBFS(grid);
    return {
      grid,
      start,
      goal,
      optimalLength: finalBFS.length,
      optimalPath: finalBFS.path,
      pitsPlaced,
    };
  }

  function loadClassic5x8() {
    const grid = CLASSIC_5X8.map((row) => row.split(""));
    const bfs = shortestPathBFS(grid);
    return {
      grid,
      start: findCell(grid, "S"),
      goal: findCell(grid, "G"),
      optimalLength: bfs.length,
      optimalPath: bfs.path,
      pitsPlaced: 2,
    };
  }

  function recommendedHyperparams(rows, cols) {
    const area = rows * cols;
    if (area <= 60) {
      return { alpha: 0.10, gamma: 0.95, epsStart: 1.0, epsMin: 0.05, epsDecay: 0.995, episodes: 3000, maxSteps: 100 };
    }
    if (area <= 250) {
      return { alpha: 0.10, gamma: 0.95, epsStart: 1.0, epsMin: 0.05, epsDecay: 0.996, episodes: 6000, maxSteps: 400 };
    }
    if (area <= 700) {
      return { alpha: 0.12, gamma: 0.96, epsStart: 1.0, epsMin: 0.05, epsDecay: 0.998, episodes: 12000, maxSteps: 1000 };
    }
    return { alpha: 0.15, gamma: 0.97, epsStart: 1.0, epsMin: 0.05, epsDecay: 0.999, episodes: 20000, maxSteps: 2500 };
  }

  global.MazeUtils = {
    CLASSIC_5X8,
    cloneGrid,
    findCell,
    shortestPathBFS,
    generateMaze,
    loadClassic5x8,
    recommendedHyperparams,
  };
})(window);
