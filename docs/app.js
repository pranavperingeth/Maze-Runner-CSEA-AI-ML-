/**
 * Main UI controller for Maze Runner interactive Q-Learning sandbox.
 */
(function () {
  "use strict";

  const {
    shortestPathBFS,
    generateMaze,
    loadClassic5x8,
    recommendedHyperparams,
  } = window.MazeUtils;

  const state = {
    grid: [],
    optimalLength: -1,
    Q: null,
    worker: null,
    training: false,
    animFrame: null,
    activePath: null,
    agentPos: null,
    trainedRollout: null,
    randomRollout: null,
    randomWinRate: null,
    rewardLog: [],
    stepsLog: [],
    successLog: [],
    isPainting: false,
  };

  // DOM refs
  const els = {
    solvablePill: document.getElementById("solvablePill"),
    generateBtn: document.getElementById("generateBtn"),
    presetBtns: Array.from(document.querySelectorAll("[data-preset]")),
    rowsSlider: document.getElementById("rowsSlider"),
    colsSlider: document.getElementById("colsSlider"),
    pitsSlider: document.getElementById("pitsSlider"),
    loopsSlider: document.getElementById("loopsSlider"),
    rowsOut: document.getElementById("rowsOut"),
    colsOut: document.getElementById("colsOut"),
    pitsOut: document.getElementById("pitsOut"),
    loopsOut: document.getElementById("loopsOut"),

    alphaSlider: document.getElementById("alphaSlider"),
    gammaSlider: document.getElementById("gammaSlider"),
    epsStartSlider: document.getElementById("epsStartSlider"),
    epsMinSlider: document.getElementById("epsMinSlider"),
    epsDecaySlider: document.getElementById("epsDecaySlider"),
    episodesSlider: document.getElementById("episodesSlider"),
    maxStepsSlider: document.getElementById("maxStepsSlider"),
    alphaOut: document.getElementById("alphaOut"),
    gammaOut: document.getElementById("gammaOut"),
    epsStartOut: document.getElementById("epsStartOut"),
    epsMinOut: document.getElementById("epsMinOut"),
    epsDecayOut: document.getElementById("epsDecayOut"),
    episodesOut: document.getElementById("episodesOut"),
    maxStepsOut: document.getElementById("maxStepsOut"),
    autoTuneBtn: document.getElementById("autoTuneBtn"),
    resetHyperBtn: document.getElementById("resetHyperBtn"),

    rGoalInput: document.getElementById("rGoalInput"),
    rStepInput: document.getElementById("rStepInput"),
    rWallInput: document.getElementById("rWallInput"),
    rPitInput: document.getElementById("rPitInput"),

    trainBtn: document.getElementById("trainBtn"),
    stopBtn: document.getElementById("stopBtn"),
    watchRandomBtn: document.getElementById("watchRandomBtn"),
    watchTrainedBtn: document.getElementById("watchTrainedBtn"),
    resetQBtn: document.getElementById("resetQBtn"),
    speedSlider: document.getElementById("speedSlider"),
    speedOut: document.getElementById("speedOut"),
    showPolicyChk: document.getElementById("showPolicyChk"),
    showHeatmapChk: document.getElementById("showHeatmapChk"),
    showTrailChk: document.getElementById("showTrailChk"),

    kpiEpisode: document.getElementById("kpiEpisode"),
    trainProgress: document.getElementById("trainProgress"),
    kpiEpsilon: document.getElementById("kpiEpsilon"),
    kpiSuccess: document.getElementById("kpiSuccess"),
    kpiPath: document.getElementById("kpiPath"),
    kpiRandom: document.getElementById("kpiRandom"),

    canvasWrap: document.getElementById("canvasWrap"),
    mazeCanvas: document.getElementById("mazeCanvas"),
    rolloutStatus: document.getElementById("rolloutStatus"),

    rewardChart: document.getElementById("rewardChart"),
    stepsChart: document.getElementById("stepsChart"),
    successChart: document.getElementById("successChart"),
  };

  const mazeRenderer = new window.MazeRenderer(els.mazeCanvas);

  function syncOutputs() {
    els.rowsOut.textContent = els.rowsSlider.value;
    els.colsOut.textContent = els.colsSlider.value;
    els.pitsOut.textContent = els.pitsSlider.value;
    els.loopsOut.textContent = `${els.loopsSlider.value}%`;

    els.alphaOut.textContent = Number(els.alphaSlider.value).toFixed(2);
    els.gammaOut.textContent = Number(els.gammaSlider.value).toFixed(2);
    els.epsStartOut.textContent = Number(els.epsStartSlider.value).toFixed(2);
    els.epsMinOut.textContent = Number(els.epsMinSlider.value).toFixed(2);
    els.epsDecayOut.textContent = Number(els.epsDecaySlider.value).toFixed(3);
    els.episodesOut.textContent = els.episodesSlider.value;
    els.maxStepsOut.textContent = els.maxStepsSlider.value;
    els.speedOut.textContent = els.speedSlider.value;
  }

  function applyHyperparams(h) {
    els.alphaSlider.value = h.alpha;
    els.gammaSlider.value = h.gamma;
    els.epsStartSlider.value = h.epsStart;
    els.epsMinSlider.value = h.epsMin;
    els.epsDecaySlider.value = h.epsDecay;
    els.episodesSlider.value = h.episodes;
    els.maxStepsSlider.value = h.maxSteps;
    syncOutputs();
  }

  function getHyperparams() {
    return {
      alpha: parseFloat(els.alphaSlider.value),
      gamma: parseFloat(els.gammaSlider.value),
      epsStart: parseFloat(els.epsStartSlider.value),
      epsMin: parseFloat(els.epsMinSlider.value),
      epsDecay: parseFloat(els.epsDecaySlider.value),
      episodes: parseInt(els.episodesSlider.value, 10),
      maxSteps: parseInt(els.maxStepsSlider.value, 10),
    };
  }

  function getRewards() {
    return {
      goal: parseFloat(els.rGoalInput.value) || 100,
      step: parseFloat(els.rStepInput.value) || 0,
      wall: parseFloat(els.rWallInput.value) || 0,
      pit: parseFloat(els.rPitInput.value) || -50,
    };
  }

  function updateSolvability() {
    const bfs = shortestPathBFS(state.grid);
    state.optimalLength = bfs.length;
    if (bfs.length >= 0) {
      els.solvablePill.textContent = `BFS Optimal: ${bfs.length} steps`;
      els.solvablePill.className = "status-pill ok";
      if (!state.training) els.trainBtn.disabled = false;
    } else {
      els.solvablePill.textContent = "Unsolvable (no S→G path)";
      els.solvablePill.className = "status-pill bad";
      els.trainBtn.disabled = true;
    }
  }

  function stopAnimation() {
    if (state.animFrame) {
      cancelAnimationFrame(state.animFrame);
      state.animFrame = null;
    }
  }

  function stopTraining() {
    if (state.worker) {
      state.worker.postMessage({ type: "stop" });
    }
  }

  function terminateWorker() {
    if (state.worker) {
      state.worker.terminate();
      state.worker = null;
    }
    state.training = false;
    els.stopBtn.disabled = true;
    els.trainBtn.disabled = state.optimalLength < 0;
  }

  function resetKnowledge() {
    stopAnimation();
    terminateWorker();
    state.Q = null;
    state.activePath = null;
    state.agentPos = null;
    state.trainedRollout = null;
    state.randomRollout = null;
    state.randomWinRate = null;
    state.rewardLog = [];
    state.stepsLog = [];
    state.successLog = [];

    const totalEp = parseInt(els.episodesSlider.value, 10);
    els.kpiEpisode.textContent = `0 / ${totalEp}`;
    els.trainProgress.max = totalEp;
    els.trainProgress.value = 0;
    els.kpiEpsilon.textContent = Number(els.epsStartSlider.value).toFixed(3);
    els.kpiSuccess.textContent = "—";
    els.kpiPath.textContent = "—";
    els.kpiRandom.textContent = "—";
    els.watchTrainedBtn.disabled = true;
    els.rolloutStatus.textContent = "Ready — click Train Agent or paint cells on the grid.";

    renderMaze();
    renderCharts();
  }

  function renderMaze() {
    if (!state.grid.length) return;
    mazeRenderer.render({
      grid: state.grid,
      Q: state.Q,
      path: state.activePath,
      agentPos: state.agentPos,
      showPolicy: els.showPolicyChk.checked,
      showHeatmap: els.showHeatmapChk.checked,
      showTrail: els.showTrailChk.checked,
    });
  }

  function renderCharts() {
    window.ChartRenderer.drawCurve(els.rewardChart, state.rewardLog, {
      title: "Reward per Episode",
      color: "#38bdf8",
    });
    window.ChartRenderer.drawCurve(els.stepsChart, state.stepsLog, {
      title: "Steps per Episode",
      color: "#a78bfa",
      fixedMin: 0,
    });
    window.ChartRenderer.drawCurve(els.successChart, state.successLog, {
      title: "Success Rate (100-ep avg)",
      color: "#10b981",
      fixedMin: 0,
      fixedMax: 1,
    });
  }

  function loadMazeResult(res) {
    state.grid = res.grid;
    mazeRenderer.resize(state.grid.length, state.grid[0].length, els.canvasWrap);
    updateSolvability();
    resetKnowledge();
  }

  function generateCurrentMaze() {
    const rows = parseInt(els.rowsSlider.value, 10);
    const cols = parseInt(els.colsSlider.value, 10);
    const pits = parseInt(els.pitsSlider.value, 10);
    const loops = parseInt(els.loopsSlider.value, 10);
    els.presetBtns.forEach((b) => b.classList.remove("active"));
    const res = generateMaze(rows, cols, pits, loops);
    loadMazeResult(res);
  }

  function applyPreset(name) {
    els.presetBtns.forEach((b) => b.classList.toggle("active", b.dataset.preset === name));
    if (name === "classic") {
      els.rowsSlider.value = 5;
      els.colsSlider.value = 8;
      els.pitsSlider.value = 2;
      els.loopsSlider.value = 10;
      syncOutputs();
      applyHyperparams(recommendedHyperparams(5, 8));
      loadMazeResult(loadClassic5x8());
      return;
    }

    const presets = {
      medium: { rows: 15, cols: 15, pits: 6, loops: 12 },
      hard: { rows: 25, cols: 25, pits: 18, loops: 14 },
      giant: { rows: 41, cols: 41, pits: 35, loops: 15 },
    };
    const p = presets[name];
    if (!p) return;
    els.rowsSlider.value = p.rows;
    els.colsSlider.value = p.cols;
    els.pitsSlider.value = p.pits;
    els.loopsSlider.value = p.loops;
    syncOutputs();
    applyHyperparams(recommendedHyperparams(p.rows, p.cols));
    loadMazeResult(generateMaze(p.rows, p.cols, p.pits, p.loops));
  }

  function animateRollout(ro, label) {
    stopAnimation();
    if (!ro || !ro.path || ro.path.length === 0) return;

    const path = ro.path;
    let stepIdx = 0;
    let lastTime = performance.now();

    state.activePath = [path[0]];
    state.agentPos = path[0];
    renderMaze();

    function tick(now) {
      const speed = parseInt(els.speedSlider.value, 10);
      const interval = 1000 / speed;
      if (now - lastTime >= interval) {
        lastTime = now;
        stepIdx++;
        if (stepIdx >= path.length) {
          state.activePath = path.slice();
          state.agentPos = path[path.length - 1];
          renderMaze();
          const outcome = ro.success ? "REACHED GOAL" : "FAILED";
          els.rolloutStatus.textContent = `${label}: ${outcome} in ${ro.steps} steps (reward: ${Math.round(ro.reward)})`;
          state.animFrame = null;
          return;
        }
        state.activePath = path.slice(0, stepIdx + 1);
        state.agentPos = path[stepIdx];
        els.rolloutStatus.textContent = `${label}: step ${stepIdx} / ${ro.steps}`;
        renderMaze();
      }
      state.animFrame = requestAnimationFrame(tick);
    }

    state.animFrame = requestAnimationFrame(tick);
  }

  function runRandomPreview() {
    stopAnimation();
    const rows = state.grid.length;
    const cols = state.grid[0].length;
    const maxSteps = parseInt(els.maxStepsSlider.value, 10);
    const rewards = getRewards();

    // Quick client-side random rollout (eps = 1.0)
    const DR = [-1, 1, 0, 0];
    const DC = [0, 0, -1, 1];
    let start = [0, 0];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (state.grid[r][c] === "S") start = [r, c];
      }
    }

    let r = start[0];
    let c = start[1];
    const path = [[r, c]];
    let steps = 0;
    let total = 0;
    let terminated = false;
    let success = false;

    while (!terminated && steps < maxSteps) {
      const a = (Math.random() * 4) | 0;
      const nr = r + DR[a];
      const nc = c + DC[a];
      if (nr < 0 || nr >= rows || nc < 0 || nc >= cols || state.grid[nr][nc] === "#") {
        total += rewards.wall;
      } else {
        r = nr;
        c = nc;
        const ch = state.grid[r][c];
        if (ch === "G") {
          total += rewards.goal;
          terminated = true;
          success = true;
        } else if (ch === "X") {
          total += rewards.pit;
          terminated = true;
        } else {
          total += rewards.step;
        }
      }
      steps++;
      path.push([r, c]);
    }

    animateRollout({ path, steps, reward: total, success }, "BEFORE (Random)");
  }

  function startTraining() {
    if (state.optimalLength < 0 || state.training) return;
    stopAnimation();
    terminateWorker();

    const hyper = getHyperparams();
    const rewards = getRewards();

    state.training = true;
    state.activePath = null;
    state.agentPos = null;
    state.trainedRollout = null;
    els.trainBtn.disabled = true;
    els.stopBtn.disabled = false;
    els.watchTrainedBtn.disabled = true;
    els.trainProgress.max = hyper.episodes;
    els.trainProgress.value = 0;
    els.kpiEpisode.textContent = `0 / ${hyper.episodes}`;
    els.rolloutStatus.textContent = "Training Q-learning agent in Web Worker…";

    const worker = new Worker("worker.js");
    state.worker = worker;

    worker.onmessage = function (e) {
      const msg = e.data;
      if (msg.type === "progress") {
        state.Q = msg.Q;
        state.rewardLog = msg.rewardSlice;
        state.stepsLog = msg.stepsSlice;
        state.successLog = msg.successSlice;

        els.kpiEpisode.textContent = `${msg.episode} / ${msg.episodes}`;
        els.trainProgress.value = msg.episode;
        els.kpiEpsilon.textContent = msg.eps.toFixed(3);
        els.kpiSuccess.textContent = `${(msg.successRate100 * 100).toFixed(0)}%`;

        renderMaze();
        renderCharts();
      } else if (msg.type === "done") {
        state.training = false;
        state.Q = msg.Q;
        state.rewardLog = msg.rewardLog;
        state.stepsLog = msg.stepsLog;
        state.successLog = msg.successLog;
        state.trainedRollout = msg.trainedRollout;
        state.randomRollout = msg.randomRollout;
        state.randomWinRate = msg.randomWinRate;

        els.kpiEpisode.textContent = `${msg.episode} / ${msg.episodes}`;
        els.trainProgress.value = msg.episode;
        els.kpiEpsilon.textContent = msg.eps.toFixed(3);
        els.kpiSuccess.textContent = `${(msg.successRate100 * 100).toFixed(0)}%`;
        els.kpiRandom.textContent = `${(msg.randomWinRate * 100).toFixed(1)}%`;

        const tr = msg.trainedRollout;
        if (tr.success) {
          els.kpiPath.textContent = `${tr.steps} / ${state.optimalLength} steps`;
        } else {
          els.kpiPath.textContent = `Failed (${tr.steps} steps)`;
        }

        els.trainBtn.disabled = false;
        els.stopBtn.disabled = true;
        els.watchTrainedBtn.disabled = false;

        worker.terminate();
        state.worker = null;

        renderMaze();
        renderCharts();
        animateRollout(tr, "AFTER (Trained)");
      }
    };

    worker.onerror = function (err) {
      state.training = false;
      els.trainBtn.disabled = false;
      els.stopBtn.disabled = true;
      els.rolloutStatus.textContent = `Worker error: ${err.message}`;
    };

    worker.postMessage({
      type: "start",
      grid: state.grid,
      hyper,
      rewards,
      initialQ: null,
    });
  }

  function paintCellAt(clientX, clientY) {
    const cell = mazeRenderer.pixelToCell(clientX, clientY);
    if (!cell) return;
    const { r, c } = cell;
    const brushInput = document.querySelector('input[name="brush"]:checked');
    const brush = brushInput ? brushInput.value : "#";
    const cur = state.grid[r][c];
    if (cur === brush) return;

    // Preserve unique Start 'S' and Goal 'G'
    if (cur === "S" && brush !== "S") return;
    if (cur === "G" && brush !== "G") return;

    if (brush === "S" || brush === "G") {
      for (let i = 0; i < state.grid.length; i++) {
        for (let j = 0; j < state.grid[0].length; j++) {
          if (state.grid[i][j] === brush) {
            state.grid[i][j] = ".";
          }
        }
      }
    }

    state.grid[r][c] = brush;
    updateSolvability();
    resetKnowledge();
  }

  // Event bindings
  [
    els.rowsSlider,
    els.colsSlider,
    els.pitsSlider,
    els.loopsSlider,
    els.alphaSlider,
    els.gammaSlider,
    els.epsStartSlider,
    els.epsMinSlider,
    els.epsDecaySlider,
    els.episodesSlider,
    els.maxStepsSlider,
    els.speedSlider,
  ].forEach((input) => {
    input.addEventListener("input", syncOutputs);
  });

  els.generateBtn.addEventListener("click", generateCurrentMaze);

  els.presetBtns.forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  els.autoTuneBtn.addEventListener("click", () => {
    const rows = state.grid.length || parseInt(els.rowsSlider.value, 10);
    const cols = (state.grid[0] && state.grid[0].length) || parseInt(els.colsSlider.value, 10);
    applyHyperparams(recommendedHyperparams(rows, cols));
  });

  els.resetHyperBtn.addEventListener("click", () => {
    applyHyperparams({
      alpha: 0.10,
      gamma: 0.95,
      epsStart: 1.0,
      epsMin: 0.05,
      epsDecay: 0.995,
      episodes: 3000,
      maxSteps: 100,
    });
  });

  els.trainBtn.addEventListener("click", startTraining);
  els.stopBtn.addEventListener("click", stopTraining);
  els.watchRandomBtn.addEventListener("click", runRandomPreview);
  els.watchTrainedBtn.addEventListener("click", () => {
    if (state.trainedRollout) {
      animateRollout(state.trainedRollout, "AFTER (Trained)");
    }
  });
  els.resetQBtn.addEventListener("click", resetKnowledge);

  [els.showPolicyChk, els.showHeatmapChk, els.showTrailChk].forEach((chk) => {
    chk.addEventListener("change", renderMaze);
  });

  els.mazeCanvas.addEventListener("pointerdown", (e) => {
    state.isPainting = true;
    els.mazeCanvas.setPointerCapture(e.pointerId);
    paintCellAt(e.clientX, e.clientY);
  });

  els.mazeCanvas.addEventListener("pointermove", (e) => {
    if (!state.isPainting) return;
    paintCellAt(e.clientX, e.clientY);
  });

  els.mazeCanvas.addEventListener("pointerup", () => {
    state.isPainting = false;
  });

  els.mazeCanvas.addEventListener("pointercancel", () => {
    state.isPainting = false;
  });

  window.addEventListener("resize", () => {
    if (state.grid.length) {
      mazeRenderer.resize(state.grid.length, state.grid[0].length, els.canvasWrap);
      renderMaze();
      renderCharts();
    }
  });

  // Initialize with 15x15 Medium preset
  applyPreset("medium");
})();
