/**
 * Self-contained Tabular Q-Learning engine supporting both an inline Blob
 * Web Worker (works on http(s) and file://) and a chunked main-thread fallback.
 */
function QEngineModule(scope) {
  "use strict";

  var DR = [-1, 1, 0, 0];
  var DC = [0, 0, -1, 1];

  var running = false;
  var stopRequested = false;

  function greedyAction(Q, offset) {
    var best = Q[offset];
    for (var a = 1; a < 4; a++) {
      if (Q[offset + a] > best) best = Q[offset + a];
    }
    var ties = [];
    for (var a2 = 0; a2 < 4; a2++) {
      if (Q[offset + a2] === best) ties.push(a2);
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
    var nr = r + DR[action];
    var nc = c + DC[action];
    if (nr < 0 || nr >= rows || nc < 0 || nc >= cols || grid[nr][nc] === "#") {
      return { r: r, c: c, reward: rewards.wall, terminated: false, success: false };
    }
    var cell = grid[nr][nc];
    if (cell === "G") {
      return { r: nr, c: nc, reward: rewards.goal, terminated: true, success: true };
    }
    if (cell === "X") {
      return { r: nr, c: nc, reward: rewards.pit, terminated: true, success: false };
    }
    return { r: nr, c: nc, reward: rewards.step, terminated: false, success: false };
  }

  function rollout(grid, rows, cols, start, Q, eps, maxSteps, rewards) {
    var r = start[0];
    var c = start[1];
    var path = [[r, c]];
    var totalReward = 0;
    var steps = 0;
    var terminated = false;
    var success = false;

    while (!terminated && steps < maxSteps) {
      var s = r * cols + c;
      var a = chooseAction(Q, s, eps);
      var res = stepEnv(grid, rows, cols, r, c, a, rewards);
      r = res.r;
      c = res.c;
      totalReward += res.reward;
      terminated = res.terminated;
      success = res.success;
      steps++;
      path.push([r, c]);
    }
    return { path: path, steps: steps, reward: totalReward, success: success };
  }

  function findStart(grid) {
    for (var r = 0; r < grid.length; r++) {
      for (var c = 0; c < grid[0].length; c++) {
        if (grid[r][c] === "S") return [r, c];
      }
    }
    return [0, 0];
  }

  function downsampleMean(arr, count, maxPoints) {
    if (count <= 0) return [];
    if (count <= maxPoints) {
      var out = new Array(count);
      for (var i = 0; i < count; i++) out[i] = arr[i];
      return out;
    }
    var res = new Array(maxPoints);
    var bucketSize = count / maxPoints;
    for (var b = 0; b < maxPoints; b++) {
      var startIdx = Math.floor(b * bucketSize);
      var endIdx = Math.min(count, Math.floor((b + 1) * bucketSize));
      if (endIdx <= startIdx) endIdx = Math.min(count, startIdx + 1);
      var sum = 0;
      for (var k = startIdx; k < endIdx; k++) {
        sum += arr[k];
      }
      res[b] = sum / (endIdx - startIdx);
    }
    return res;
  }

  function train(cfg, onProgress, onDone) {
    var grid = cfg.grid;
    var hyper = cfg.hyper;
    var rewards = cfg.rewards;
    var rows = grid.length;
    var cols = grid[0].length;
    var nStates = rows * cols;
    var start = findStart(grid);

    var Q = new Float64Array(nStates * 4);
    var alpha = hyper.alpha;
    var gamma = hyper.gamma;
    var eps = hyper.epsStart;
    var epsMin = hyper.epsMin;
    var epsDecay = hyper.epsDecay;
    var episodes = hyper.episodes;
    var maxSteps = hyper.maxSteps;

    var ep = 0;
    var rewardLog = new Float64Array(episodes);
    var stepsLog = new Float64Array(episodes);
    var successLog = new Float64Array(episodes);

    var batchSize = Math.max(20, Math.min(250, Math.floor(episodes / 60)));

    running = true;
    stopRequested = false;

    function runBatch() {
      if (!running) return;
      var targetEp = stopRequested ? ep : Math.min(episodes, ep + batchSize);

      while (ep < targetEp) {
        var r = start[0];
        var c = start[1];
        var total = 0;
        var steps = 0;
        var terminated = false;
        var success = false;

        while (!terminated && steps < maxSteps) {
          var s = r * cols + c;
          var a = chooseAction(Q, s, eps);
          var res = stepEnv(grid, rows, cols, r, c, a, rewards);
          var s2 = res.r * cols + res.c;
          var idx = s * 4 + a;

          var target = res.reward;
          if (!res.terminated) {
            var o2 = s2 * 4;
            var maxNext = Q[o2];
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

      var winStart = Math.max(0, ep - 100);
      var winSum = 0;
      for (var i = winStart; i < ep; i++) winSum += successLog[i];
      var successRate100 = ep > 0 ? winSum / (ep - winStart) : 0;

      if (ep < episodes && !stopRequested) {
        if (onProgress) {
          onProgress({
            episode: ep,
            episodes: episodes,
            eps: eps,
            successRate100: successRate100,
            rewardLog: downsampleMean(rewardLog, ep, 600),
            stepsLog: downsampleMean(stepsLog, ep, 600),
            successLog: downsampleMean(successLog, ep, 600),
            Q: new Float64Array(Q),
          });
        }
        setTimeout(runBatch, 0);
      } else {
        running = false;
        var trainedRollout = rollout(grid, rows, cols, start, Q, 0.0, maxSteps, rewards);

        var zeroQ = new Float64Array(nStates * 4);
        var randomWins = 0;
        var randomRollout = null;
        var nRand = 200;
        for (var j = 0; j < nRand; j++) {
          var ro = rollout(grid, rows, cols, start, zeroQ, 1.0, maxSteps, rewards);
          if (ro.success) randomWins++;
          else if (!randomRollout) randomRollout = ro;
        }
        if (!randomRollout) {
          randomRollout = rollout(grid, rows, cols, start, zeroQ, 1.0, maxSteps, rewards);
        }

        if (onDone) {
          onDone({
            stopped: stopRequested,
            episode: ep,
            episodes: episodes,
            eps: eps,
            successRate100: successRate100,
            rewardLog: downsampleMean(rewardLog, ep, 600),
            stepsLog: downsampleMean(stepsLog, ep, 600),
            successLog: downsampleMean(successLog, ep, 600),
            Q: new Float64Array(Q),
            trainedRollout: trainedRollout,
            randomRollout: randomRollout,
            randomWinRate: randomWins / nRand,
          });
        }
      }
    }

    setTimeout(runBatch, 0);
  }

  function stop() {
    stopRequested = true;
  }

  scope.QEngine = { train: train, stop: stop };
}

function buildWorkerSource() {
  return (
    "(" +
    QEngineModule.toString() +
    ")(self);\n" +
    "self.onmessage=function(e){" +
    "var m=e.data;" +
    "if(m.type==='start'){" +
    "self.QEngine.train(m.cfg," +
    "function(p){self.postMessage({type:'progress',p:p});}," +
    "function(d){self.postMessage({type:'done',d:d});});" +
    "}else if(m.type==='stop'){" +
    "self.QEngine.stop();" +
    "}" +
    "};"
  );
}

if (typeof window !== "undefined") {
  QEngineModule(window);
  window.buildWorkerSource = buildWorkerSource;
}
