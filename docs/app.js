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
    workerUrl: null,
    usingMainThread: false,
    gotFirstProgress: false,
    training: false,
    editMode: false,
    isPainting: false,
    lastPaintedCell: null,
    strokeChanged: false,
    animFrame: null,
    activePath: null,
    agentPos: null,
    trainedRollout: null,
    rewardLog: [],
    stepsLog: [],
    successLog: [],
  };

  const els = {
    solvablePill: document.getElementById("solvablePill"),
    tabBtns: Array.from(document.querySelectorAll(".tab-btn")),
    tabPanels: Array.from(document.querySelectorAll(".tab-panel")),
    presetCards: Array.from(document.querySelectorAll(".preset-card[data-preset]")),
    generateBtn: document.getElementById("generateBtn"),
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
    trainBtnText: document.getElementById("trainBtnText"),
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
    trainProgressFill: document.getElementById("trainProgressFill"),
    kpiEpsilon: document.getElementById("kpiEpsilon"),
    kpiSuccess: document.getElementById("kpiSuccess"),
    kpiPath: document.getElementById("kpiPath"),
    kpiRandom: document.getElementById("kpiRandom"),

    gridSizeCaption: document.getElementById("gridSizeCaption"),
    editMazeBtn: document.getElementById("editMazeBtn"),
    brushPalette: document.getElementById("brushPalette"),
    canvasWrap: document.getElementById("canvasWrap"),
    mazeCanvas: document.getElementById("mazeCanvas"),
    rolloutStatus: document.getElementById("rolloutStatus"),

    rewardChart: document.getElementById("rewardChart"),
    stepsChart: document.getElementById("stepsChart"),
    successChart: document.getElementById("successChart"),
    latestReward: document.getElementById("latestReward"),
    latestSteps: document.getElementById("latestSteps"),
    latestSuccess: document.getElementById("latestSuccess"),
    toasts: document.getElementById("toasts"),
  };

  const mazeRenderer = new window.MazeRenderer(els.mazeCanvas);

  function showToast(msg, kind = "info") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.setAttribute("role", "status");
    el.textContent = msg;
    els.toasts.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 4000);
  }

  function setStatus(text, tone = "neutral") {
    els.rolloutStatus.textContent = text;
    if (tone !== "neutral") document.getElementById("outcome").textContent = text;
    els.rolloutStatus.className = `status-line ${tone}`;
  }

  function updateFill(rangeEl) {
    const min = parseFloat(rangeEl.min) || 0;
    const max = parseFloat(rangeEl.max) || 100;
    const val = parseFloat(rangeEl.value) || 0;
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    rangeEl.style.setProperty("--fill", `${pct.toFixed(1)}%`);
  }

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
    els.speedOut.textContent = `${els.speedSlider.value}/s`;

    document.querySelectorAll('input[type="range"]').forEach(updateFill);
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
    const num = (el, fallback) => {
      const v = parseFloat(el.value);
      return Number.isFinite(v) ? v : fallback;
    };
    return {
      goal: num(els.rGoalInput, 100),
      step: num(els.rStepInput, -1),
      wall: num(els.rWallInput, -10),
      pit: num(els.rPitInput, -50),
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

  function cleanupWorker() {
    if (state.worker) {
      state.worker.terminate();
      state.worker = null;
    }
    if (state.workerUrl) {
      URL.revokeObjectURL(state.workerUrl);
      state.workerUrl = null;
    }
    state.usingMainThread = false;
  }

  function setTrainingUI(isTraining, pct = 0) {
    state.training = isTraining;
    els.trainBtn.disabled = isTraining || state.optimalLength < 0;
    els.trainBtn.classList.toggle("loading", isTraining);
    els.trainBtnText.textContent = isTraining ? `Training… ${pct}%` : "▶ Train Agent";
    els.stopBtn.hidden = !isTraining;
  }

  function stopTraining() {
    if (!state.training) return;
    if (state.usingMainThread) {
      window.QEngine.stop();
    } else if (state.worker) {
      state.worker.postMessage({ type: "stop" });
    }
  }

  function resetKnowledge() {
    stopAnimation();
    if (state.training) {
      if (state.usingMainThread) window.QEngine.stop();
      cleanupWorker();
      setTrainingUI(false);
    }

    state.Q = null;
    state.activePath = null;
    state.agentPos = null;
    state.trainedRollout = null;
    state.rewardLog = [];
    state.stepsLog = [];
    state.successLog = [];

    const totalEp = parseInt(els.episodesSlider.value, 10);
    els.kpiEpisode.textContent = `0 / ${totalEp}`;
    els.trainProgressFill.style.width = "0%";
    els.kpiEpsilon.textContent = Number(els.epsStartSlider.value).toFixed(3);
    els.kpiSuccess.textContent = "—";
    els.kpiSuccess.className = "kpi-value";
    els.kpiPath.textContent = "—";
    els.kpiRandom.textContent = "—";
    els.watchTrainedBtn.disabled = true;
    els.latestReward.textContent = "—";
    els.latestSteps.textContent = "—";
    els.latestSuccess.textContent = "—";
    setStatus("Try Watch Random, then Train Agent to compare the routes.", "neutral");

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
    const palette = getComputedStyle(document.documentElement);
    const ink = key => palette.getPropertyValue(key).trim();
    window.ChartRenderer.drawCurve(els.rewardChart, state.rewardLog, { color: ink("--accent") });
    window.ChartRenderer.drawCurve(els.stepsChart, state.stepsLog, { color: ink("--violet"), fixedMin: 0 });
    window.ChartRenderer.drawCurve(els.successChart, state.successLog, {
      color: ink("--green"),
      fixedMin: 0,
      fixedMax: 1,
    });

    if (state.rewardLog.length) {
      const rLast = state.rewardLog[state.rewardLog.length - 1];
      const sLast = state.stepsLog[state.stepsLog.length - 1];
      const uLast = state.successLog[state.successLog.length - 1];
      els.latestReward.textContent = rLast.toFixed(1);
      els.latestSteps.textContent = Math.round(sLast).toString();
      els.latestSuccess.textContent = `${Math.round(uLast * 100)}%`;
    }
  }

  function loadMazeResult(res) {
    state.grid = res.grid;
    if (!reducedMotion.matches) {
      els.mazeCanvas.animate([{ opacity: 0.4, transform: "translateY(5px)" }, { opacity: 1, transform: "none" }], { duration: 270, easing: "ease-out" });
    }
    els.gridSizeCaption.textContent = `${state.grid.length}×${state.grid[0].length}`;
    mazeRenderer.resize(state.grid.length, state.grid[0].length, els.canvasWrap);
    updateSolvability();
    resetKnowledge();
  }

  function generateCurrentMaze() {
    const rows = parseInt(els.rowsSlider.value, 10);
    const cols = parseInt(els.colsSlider.value, 10);
    const pits = parseInt(els.pitsSlider.value, 10);
    const loops = parseInt(els.loopsSlider.value, 10);
    els.presetCards.forEach((b) => b.classList.remove("active"));
    loadMazeResult(generateMaze(rows, cols, pits, loops));
    showToast(`Generated ${rows}×${cols} maze`, "ok");
  }

  function applyPreset(name) {
    els.presetCards.forEach((b) => b.classList.toggle("active", b.dataset.preset === name));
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
    let step = 0;
    let lastTime = performance.now();
    let previous = -1;

    function tick(now) {
      const dt = Math.min(100, now - lastTime);
      lastTime = now;
      step += dt * Number(els.speedSlider.value) / 1000;
      if (reducedMotion.matches || step >= path.length - 1) {
        state.activePath = path.slice();
        state.agentPos = path[path.length - 1];
        renderMaze();
        const outcome = ro.success ? "REACHED GOAL" : "FAILED";
        setStatus(`${label}: ${outcome} in ${ro.steps} steps (reward: ${Math.round(ro.reward)})`,
          ro.success ? "success" : "fail");
        state.animFrame = null;
        return;
      }

      const i = Math.floor(step);
      if (previous !== i) {
        previous = i;
        state.activePath = path.slice(0, i + 1);
        setStatus(`${label}: step ${i} / ${ro.steps}`, "neutral");
      }
      // Only interpolate the marker. The learned trajectory stays discrete.
      state.agentPos = path[i].map((v, axis) => v + (path[i + 1][axis] - v) * (step - i));
      state.activePath[i + 1] = state.agentPos;
      renderMaze();
      state.animFrame = requestAnimationFrame(tick);
    }
    tick(lastTime);
  }

  function runRandomPreview() {
    stopAnimation();
    const rows = state.grid.length;
    const cols = state.grid[0].length;
    const maxSteps = parseInt(els.maxStepsSlider.value, 10);
    const rewards = getRewards();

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

  function handleProgress(p) {
    state.gotFirstProgress = true;
    state.Q = p.Q;
    state.rewardLog = p.rewardLog;
    state.stepsLog = p.stepsLog;
    state.successLog = p.successLog;

    const pct = Math.min(100, Math.round((p.episode / p.episodes) * 100));
    setTrainingUI(true, pct);
    els.kpiEpisode.textContent = `${p.episode} / ${p.episodes}`;
    els.trainProgressFill.style.width = `${pct}%`;
    els.kpiEpsilon.textContent = p.eps.toFixed(3);

    const succPct = Math.round(p.successRate100 * 100);
    els.kpiSuccess.textContent = `${succPct}%`;
    els.kpiSuccess.className = succPct >= 90 ? "kpi-value good" : "kpi-value";

    renderMaze();
    renderCharts();
  }

  function handleDone(d) {
    state.Q = d.Q;
    state.rewardLog = d.rewardLog;
    state.stepsLog = d.stepsLog;
    state.successLog = d.successLog;
    state.trainedRollout = d.trainedRollout;

    const pct = Math.min(100, Math.round((d.episode / d.episodes) * 100));
    els.kpiEpisode.textContent = `${d.episode} / ${d.episodes}`;
    els.trainProgressFill.style.width = `${pct}%`;
    els.kpiEpsilon.textContent = d.eps.toFixed(3);

    const succPct = Math.round(d.successRate100 * 100);
    els.kpiSuccess.textContent = `${succPct}%`;
    els.kpiSuccess.className = succPct >= 90 ? "kpi-value good" : "kpi-value";
    els.kpiRandom.textContent = `${(d.randomWinRate * 100).toFixed(1)}%`;

    const tr = d.trainedRollout;
    if (tr.success) {
      els.kpiPath.textContent = `${tr.steps} / ${state.optimalLength}`;
    } else {
      els.kpiPath.textContent = `Failed (${tr.steps})`;
    }

    cleanupWorker();
    setTrainingUI(false);
    els.watchTrainedBtn.disabled = false;

    renderMaze();
    renderCharts();
    animateRollout(tr, "AFTER (Trained)");
  }

  function startTraining() {
    if (state.optimalLength < 0) {
      showToast("Maze is unsolvable — fix walls/pits first.", "error");
      return;
    }
    if (state.training) return;

    stopAnimation();
    cleanupWorker();

    const cfg = {
      grid: state.grid,
      hyper: getHyperparams(),
      rewards: getRewards(),
    };

    state.gotFirstProgress = false;
    state.activePath = null;
    state.agentPos = null;
    state.trainedRollout = null;
    els.watchTrainedBtn.disabled = true;
    els.trainProgressFill.style.width = "0%";
    els.kpiEpisode.textContent = `0 / ${cfg.hyper.episodes}`;
    setTrainingUI(true, 0);
    setStatus("Training Tabular Q-Learning agent…", "neutral");

    const runMainThreadFallback = (reason) => {
      cleanupWorker();
      state.usingMainThread = true;
      showToast(reason || "Worker unavailable — training on main thread", "warn");
      window.QEngine.train(cfg, handleProgress, handleDone);
    };

    try {
      const src = window.buildWorkerSource();
      const blob = new Blob([src], { type: "text/javascript" });
      state.workerUrl = URL.createObjectURL(blob);
      const worker = new Worker(state.workerUrl);
      state.worker = worker;

      worker.onmessage = function (e) {
        const msg = e.data;
        if (msg.type === "progress") handleProgress(msg.p);
        else if (msg.type === "done") handleDone(msg.d);
      };

      worker.onerror = function (err) {
        if (typeof err.preventDefault === "function") err.preventDefault();
        if (!state.gotFirstProgress) {
          runMainThreadFallback("Worker unavailable — training on main thread");
        } else {
          cleanupWorker();
          setTrainingUI(false);
          const msg = `Training error: ${err.message || "Worker crashed"}`;
          setStatus(msg, "fail");
          showToast(msg, "error");
        }
      };

      worker.postMessage({ type: "start", cfg });
    } catch (err) {
      runMainThreadFallback("Worker blocked — training on main thread");
    }
  }

  function toggleEditMode() {
    if (state.training) {
      showToast("Stop training before editing", "warn");
      return;
    }
    state.editMode = !state.editMode;
    els.editMazeBtn.setAttribute("aria-pressed", String(state.editMode));
    els.brushPalette.hidden = !state.editMode;
    els.mazeCanvas.classList.toggle("editing", state.editMode);
    if (state.editMode) {
      setStatus("Edit mode ON — click or drag on the grid to place cells.", "neutral");
    } else {
      setStatus("Edit mode OFF.", "neutral");
    }
  }

  function paintCellAt(clientX, clientY) {
    const cell = mazeRenderer.pixelToCell(clientX, clientY);
    if (!cell) return;
    const { r, c } = cell;
    if (state.lastPaintedCell && state.lastPaintedCell.r === r && state.lastPaintedCell.c === c) {
      return;
    }
    state.lastPaintedCell = { r, c };

    const brushInput = document.querySelector('input[name="brush"]:checked');
    const brush = brushInput ? brushInput.value : "#";
    const cur = state.grid[r][c];
    if (cur === brush) return;

    if (cur === "S" && brush !== "S") return;
    if (cur === "G" && brush !== "G") return;

    if (brush === "S" || brush === "G") {
      for (let i = 0; i < state.grid.length; i++) {
        for (let j = 0; j < state.grid[0].length; j++) {
          if (state.grid[i][j] === brush) state.grid[i][j] = ".";
        }
      }
    }

    state.grid[r][c] = brush;
    state.strokeChanged = true;
    updateSolvability();
    renderMaze();
  }

  // Tab switching
  els.tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("aria-controls");
      els.tabBtns.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      els.tabPanels.forEach((panel) => {
        panel.hidden = panel.id !== targetId;
      });
    });
  });

  // Slider bindings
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

  els.presetCards.forEach((card) => {
    card.addEventListener("click", () => applyPreset(card.dataset.preset));
  });

  els.autoTuneBtn.addEventListener("click", () => {
    const rows = state.grid.length || parseInt(els.rowsSlider.value, 10);
    const cols = (state.grid[0] && state.grid[0].length) || parseInt(els.colsSlider.value, 10);
    applyHyperparams(recommendedHyperparams(rows, cols));
    showToast(`Auto-tuned hyperparameters for ${rows}×${cols} grid`, "ok");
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
    showToast("Reset hyperparameters to defaults", "info");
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
  els.editMazeBtn.addEventListener("click", toggleEditMode);

  [els.showPolicyChk, els.showHeatmapChk, els.showTrailChk].forEach((chk) => {
    chk.addEventListener("change", renderMaze);
  });

  els.mazeCanvas.addEventListener("pointerdown", (e) => {
    if (state.training) {
      showToast("Stop training before editing", "warn");
      return;
    }
    if (!state.editMode) return;
    state.isPainting = true;
    state.lastPaintedCell = null;
    state.strokeChanged = false;
    els.mazeCanvas.setPointerCapture(e.pointerId);
    paintCellAt(e.clientX, e.clientY);
  });

  els.mazeCanvas.addEventListener("pointermove", (e) => {
    if (!state.isPainting || !state.editMode) return;
    paintCellAt(e.clientX, e.clientY);
  });

  const endStroke = () => {
    if (!state.isPainting) return;
    state.isPainting = false;
    state.lastPaintedCell = null;
    if (state.strokeChanged) {
      state.strokeChanged = false;
      resetKnowledge();
    }
  };

  els.mazeCanvas.addEventListener("pointerup", endStroke);
  els.mazeCanvas.addEventListener("pointercancel", endStroke);

  window.addEventListener("resize", () => {
    if (state.grid.length) {
      mazeRenderer.resize(state.grid.length, state.grid[0].length, els.canvasWrap);
      renderMaze();
      renderCharts();
    }
  });

  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const themeButton = document.getElementById("theme");
  function updateTheme() {
    const dark = document.documentElement.dataset.theme === "dark";
    themeButton.querySelector("span").textContent = dark ? "Light" : "Dark";
    themeButton.title = dark ? "Switch to light mode" : "Switch to dark mode";
    themeButton.setAttribute("aria-label", themeButton.title);
    if (state.grid.length) {
      renderMaze();
      renderCharts();
    }
  }
  themeButton.addEventListener("click", () => {
    themeChoice = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = themeChoice;
    try { localStorage.setItem("maze-theme", themeChoice); } catch {}
    updateTheme();
  });
  systemTheme.addEventListener("change", () => {
    if (themeChoice) return;
    document.documentElement.dataset.theme = systemTheme.matches ? "dark" : "light";
    updateTheme();
  });
  const config = document.querySelector(".config-toggle");
  config.addEventListener("click", () => {
    config.setAttribute("aria-expanded", String(config.getAttribute("aria-expanded") !== "true"));
  });
  updateTheme();
  applyPreset("classic");
})();
