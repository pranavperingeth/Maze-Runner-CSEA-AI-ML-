/**
 * Web Worker running Tabular Q-Learning with epsilon-greedy exploration.
 * Mirrors maze_runner.py and ai/q_learning.py cleanly off the main thread.
 */
"use strict";

const DR = [-1, 1, 0, 0];
const DC = [0, 0, -1, 1];

let running = false;
let stopRequested = false;

function greedyAction(Q, offset) {
  let best = Q[offset];
  for (let a = 1; a < 4; a++) {
    if (Q[offset + a] > best) best = Q[offset + a];
  }
  const ties = [];
  for (let a = 0; a < 4; a++) {
    if (Q[offset + a] === best) ties.push(a);
  }
  return ties[(Math.random() * ties.length) | 0];
}

function chooseAction(Q, state, eps) {
  if (Math.random() < eps) {
    return (Math.random() * 4) | 0;
  }
  return greedyAction(Q, state * 4);
}

function stepEnv(grid, rows, cols, r, c, action, rewards) {
  const nr = r + DR[action];
  const nc = c + DC[action];
  if (nr < 0 || nr >= rows || nc < 0 || nc >= cols || grid[nr][nc] === "#") {
    return { r, c, reward: rewards.wall, terminated: false, success: false };
  }
  const cell = grid[nr][nc];
  if (cell === "G") {
    return { r: nr, c: nc, reward: rewards.goal, terminated: true, success: true };
  }
  if (cell === "X") {
    return { r: nr, c: nc, reward: rewards.pit, terminated: true, success: false };
  }
  return { r: nr, c: nc, reward: rewards.step, terminated: false, success: false };
}

function rollout(grid, rows, cols, start, Q, eps, maxSteps, rewards) {
  let r = start[0];
  let c = start[1];
  const path = [[r, c]];
  let totalReward = 0;
  let steps = 0;
  let terminated = false;
  let success = false;

  while (!terminated && steps < maxSteps) {
    const s = r * cols + c;
    const a = chooseAction(Q, s, eps);
    const res = stepEnv(grid, rows, cols, r, c, a, rewards);
    r = res.r;
    c = res.c;
    totalReward += res.reward;
    terminated = res.terminated;
    success = res.success;
    steps++;
    path.push([r, c]);
  }
  return { path, steps, reward: totalReward, success };
}

function findStart(grid) {
  for (let r = 0; r < grid.length; r++) {
    for (let c = 0; c < grid[0].length; c++) {
      if (grid[r][c] === "S") return [r, c];
    }
  }
  return [0, 0];
}

function startTraining(cfg) {
  const { grid, hyper, rewards, initialQ } = cfg;
  const rows = grid.length;
  const cols = grid[0].length;
  const nStates = rows * cols;
  const start = findStart(grid);

  const Q = initialQ ? new Float64Array(initialQ) : new Float64Array(nStates * 4);
  const { alpha, gamma, epsStart, epsMin, epsDecay, episodes, maxSteps } = hyper;

  let eps = epsStart;
  let ep = 0;

  const rewardLog = new Float64Array(episodes);
  const stepsLog = new Int32Array(episodes);
  const successLog = new Uint8Array(episodes);

  const batchSize = Math.max(20, Math.min(250, Math.floor(episodes / 60)));

  running = true;
  stopRequested = false;

  function runBatch() {
    if (!running) return;
    const targetEp = stopRequested ? ep : Math.min(episodes, ep + batchSize);

    while (ep < targetEp) {
      let r = start[0];
      let c = start[1];
      let total = 0;
      let steps = 0;
      let terminated = false;
      let success = false;

      while (!terminated && steps < maxSteps) {
        const s = r * cols + c;
        const a = chooseAction(Q, s, eps);
        const res = stepEnv(grid, rows, cols, r, c, a, rewards);
        const s2 = res.r * cols + res.c;
        const idx = s * 4 + a;

        let target = res.reward;
        if (!res.terminated) {
          const o2 = s2 * 4;
          let maxNext = Q[o2];
          if (Q[o2 + 1] > maxNext) maxNext = Q[o2 + 1];
          if (Q[o2 + 2] > maxNext) maxNext = Q[o2 + 2];
          if (Q[o2 + 3] > maxNext) maxNext = Q[o2 + 3];
          target = res.reward + gamma * maxNext;
        }

        Q[idx] += alpha * (target - Q[idx]);
        r = res.r;
        c = res.c;
        total += res.reward;
        terminated = res.terminated;
        success = res.success;
        steps++;
      }

      rewardLog[ep] = total;
      stepsLog[ep] = steps;
      successLog[ep] = success ? 1 : 0;
      eps = Math.max(epsMin, eps * epsDecay);
      ep++;
    }

    const winStart = Math.max(0, ep - 100);
    let winSum = 0;
    for (let i = winStart; i < ep; i++) winSum += successLog[i];
    const successRate100 = ep > 0 ? winSum / (ep - winStart) : 0;

    if (ep < episodes && !stopRequested) {
      self.postMessage({
        type: "progress",
        episode: ep,
        episodes,
        eps,
        successRate100,
        rewardSlice: Array.from(rewardLog.subarray(0, ep)),
        stepsSlice: Array.from(stepsLog.subarray(0, ep)),
        successSlice: Array.from(successLog.subarray(0, ep)),
        Q: new Float64Array(Q),
      });
      setTimeout(runBatch, 0);
    } else {
      running = false;
      const trainedRollout = rollout(grid, rows, cols, start, Q, 0.0, maxSteps, rewards);

      // Baseline random agent over 200 episodes
      const zeroQ = new Float64Array(nStates * 4);
      let randomWins = 0;
      let randomRollout = null;
      const nRand = 200;
      for (let i = 0; i < nRand; i++) {
        const ro = rollout(grid, rows, cols, start, zeroQ, 1.0, maxSteps, rewards);
        if (ro.success) randomWins++;
        else if (!randomRollout) randomRollout = ro;
      }
      if (!randomRollout) {
        randomRollout = rollout(grid, rows, cols, start, zeroQ, 1.0, maxSteps, rewards);
      }

      self.postMessage({
        type: "done",
        stopped: stopRequested,
        episode: ep,
        episodes,
        eps,
        successRate100,
        rewardLog: Array.from(rewardLog.subarray(0, ep)),
        stepsLog: Array.from(stepsLog.subarray(0, ep)),
        successLog: Array.from(successLog.subarray(0, ep)),
        Q: new Float64Array(Q),
        trainedRollout,
        randomRollout,
        randomWinRate: randomWins / nRand,
      });
    }
  }

  setTimeout(runBatch, 0);
}

self.onmessage = function (e) {
  const msg = e.data;
  if (msg.type === "start") {
    startTraining(msg);
  } else if (msg.type === "stop") {
    stopRequested = true;
  }
};
