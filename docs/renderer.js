/**
 * High-DPI HTML5 Canvas renderers for the Maze grid (with Q-heatmap, policy arrows,
 * and animated agent trail) and the 3 live learning curve charts.
 */
(function (global) {
  "use strict";

  const ARROWS = ["↑", "↓", "←", "→"];

  class MazeRenderer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.cellSize = 24;
      this.rows = 0;
      this.cols = 0;
    }

    resize(rows, cols, containerEl) {
      this.rows = rows;
      this.cols = cols;
      const availW = Math.max(280, (containerEl ? containerEl.clientWidth : 640) - 28);
      const maxH = 540;
      const rawCell = Math.floor(Math.min(availW / cols, maxH / rows));
      this.cellSize = Math.max(9, Math.min(48, rawCell));

      const cssW = cols * this.cellSize;
      const cssH = rows * this.cellSize;
      const dpr = global.devicePixelRatio || 1;

      this.canvas.style.width = `${cssW}px`;
      this.canvas.style.height = `${cssH}px`;
      this.canvas.width = Math.round(cssW * dpr);
      this.canvas.height = Math.round(cssH * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    pixelToCell(clientX, clientY) {
      const rect = this.canvas.getBoundingClientRect();
      const x = clientX - rect.left;
      const y = clientY - rect.top;
      const c = Math.floor((x / rect.width) * this.cols);
      const r = Math.floor((y / rect.height) * this.rows);
      if (r < 0 || r >= this.rows || c < 0 || c >= this.cols) return null;
      return { r, c };
    }

    render({ grid, Q = null, path = null, agentPos = null, showPolicy = true, showHeatmap = false, showTrail = true }) {
      const rows = grid.length;
      const cols = grid[0].length;
      const cs = this.cellSize;
      const ctx = this.ctx;

      ctx.clearRect(0, 0, cols * cs, rows * cs);

      // Compute heatmap min/max if enabled
      let qMin = 0;
      let qMax = 0;
      if (showHeatmap && Q) {
        let first = true;
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const ch = grid[r][c];
            if (ch !== "." && ch !== "S") continue;
            const off = (r * cols + c) * 4;
            const mx = Math.max(Q[off], Q[off + 1], Q[off + 2], Q[off + 3]);
            const mn = Math.min(Q[off], Q[off + 1], Q[off + 2], Q[off + 3]);
            if (mx === mn) continue;
            if (first) {
              qMin = mx;
              qMax = mx;
              first = false;
            } else {
              if (mx < qMin) qMin = mx;
              if (mx > qMax) qMax = mx;
            }
          }
        }
      }

      // Draw cells
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const ch = grid[r][c];
          const x = c * cs;
          const y = r * cs;

          if (ch === "#") {
            ctx.fillStyle = "#1e293b";
            ctx.fillRect(x, y, cs, cs);
            ctx.strokeStyle = "rgba(56, 189, 248, 0.12)";
            ctx.lineWidth = 1;
            ctx.strokeRect(x + 0.5, y + 0.5, cs - 1, cs - 1);
            continue;
          }

          if (ch === "X") {
            ctx.fillStyle = "#dc2626";
          } else if (ch === "S") {
            ctx.fillStyle = "#2563eb";
          } else if (ch === "G") {
            ctx.fillStyle = "#059669";
          } else {
            ctx.fillStyle = "#0f172a";
          }
          ctx.fillRect(x, y, cs, cs);

          // Optional Q-Value heatmap tint on open/start cells
          if (showHeatmap && Q && (ch === "." || ch === "S") && qMax > qMin) {
            const off = (r * cols + c) * 4;
            const mx = Math.max(Q[off], Q[off + 1], Q[off + 2], Q[off + 3]);
            const mn = Math.min(Q[off], Q[off + 1], Q[off + 2], Q[off + 3]);
            if (mx !== mn) {
              const t = Math.max(0, Math.min(1, (mx - qMin) / (qMax - qMin)));
              const hue = Math.round(t * 155); // red (0) -> green/teal (155)
              ctx.fillStyle = `hsla(${hue}, 82%, 44%, 0.45)`;
              ctx.fillRect(x, y, cs, cs);
            }
          }

          // Subtle gridline
          ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
          ctx.lineWidth = 0.75;
          ctx.strokeRect(x, y, cs, cs);

          // Cell glyph for S / G / X
          if ((ch === "S" || ch === "G" || ch === "X") && cs >= 12) {
            ctx.fillStyle = "#ffffff";
            ctx.font = `bold ${Math.max(8, Math.floor(cs * 0.48))}px ui-monospace, monospace`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(ch, x + cs / 2, y + cs / 2 + 0.5);
          }
        }
      }

      // Policy arrows overlay
      if (showPolicy && Q && cs >= 10) {
        ctx.fillStyle = "rgba(226, 232, 240, 0.85)";
        ctx.font = `${Math.max(8, Math.floor(cs * 0.52))}px system-ui, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const ch = grid[r][c];
            if (ch !== "." && ch !== "S") continue;
            const off = (r * cols + c) * 4;
            let bestA = 0;
            let mx = Q[off];
            let mn = Q[off];
            for (let a = 1; a < 4; a++) {
              const v = Q[off + a];
              if (v > mx) {
                mx = v;
                bestA = a;
              }
              if (v < mn) mn = v;
            }
            if (mx === mn) continue;
            ctx.fillText(ARROWS[bestA], c * cs + cs / 2, r * cs + cs / 2 + 0.5);
          }
        }
      }

      // Agent trail
      if (showTrail && path && path.length > 1) {
        ctx.save();
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = Math.max(2, cs * 0.2);
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        ctx.beginPath();
        for (let i = 0; i < path.length; i++) {
          const [pr, pc] = path[i];
          const px = pc * cs + cs / 2;
          const py = pr * cs + cs / 2;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        // Trail nodes
        ctx.fillStyle = "#fbbf24";
        const dotR = Math.max(1.5, cs * 0.14);
        for (let i = 0; i < path.length; i++) {
          const [pr, pc] = path[i];
          ctx.beginPath();
          ctx.arc(pc * cs + cs / 2, pr * cs + cs / 2, dotR, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // Active animated agent marker
      if (agentPos) {
        const [ar, ac] = agentPos;
        const cx = ac * cs + cs / 2;
        const cy = ar * cs + cs / 2;
        ctx.save();
        ctx.fillStyle = "#fde047";
        ctx.strokeStyle = "#0f172a";
        ctx.lineWidth = Math.max(1.5, cs * 0.08);
        ctx.shadowColor = "rgba(250, 204, 21, 0.85)";
        ctx.shadowBlur = 10;
        ctx.beginPath();
        ctx.arc(cx, cy, Math.max(4, cs * 0.32), 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  function movingAverage(values, windowSize) {
    const out = new Float64Array(values.length);
    let sum = 0;
    for (let i = 0; i < values.length; i++) {
      sum += values[i];
      if (i >= windowSize) sum -= values[i - windowSize];
      out[i] = sum / Math.min(i + 1, windowSize);
    }
    return out;
  }

  function drawCurve(canvas, values, { title, color = "#38bdf8", windowSize = 100, fixedMin = null, fixedMax = null }) {
    const dpr = global.devicePixelRatio || 1;
    const w = canvas.clientWidth || 320;
    const h = canvas.clientHeight || 190;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#0d1117";
    ctx.fillRect(0, 0, w, h);

    const padL = 46;
    const padR = 12;
    const padT = 26;
    const padB = 22;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    // Title
    ctx.fillStyle = "#e6edf3";
    ctx.font = "600 12px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(title, padL, 6);

    if (!values || values.length === 0) {
      ctx.strokeStyle = "#30363d";
      ctx.strokeRect(padL, padT, plotW, plotH);
      ctx.fillStyle = "#8b949e";
      ctx.font = "11px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Waiting for training…", padL + plotW / 2, padT + plotH / 2);
      return;
    }

    let yMin = fixedMin !== null ? fixedMin : Infinity;
    let yMax = fixedMax !== null ? fixedMax : -Infinity;
    if (fixedMin === null || fixedMax === null) {
      for (let i = 0; i < values.length; i++) {
        if (fixedMin === null && values[i] < yMin) yMin = values[i];
        if (fixedMax === null && values[i] > yMax) yMax = values[i];
      }
    }
    if (yMax <= yMin) {
      yMax = yMin + 1;
    }

    // Horizontal gridlines + Y labels
    ctx.strokeStyle = "rgba(48, 54, 61, 0.7)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#8b949e";
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 2; i++) {
      const frac = i / 2;
      const y = padT + plotH * (1 - frac);
      const val = yMin + (yMax - yMin) * frac;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillText(Math.abs(val) >= 100 ? Math.round(val) : val.toFixed(2).replace(/\.00$/, ""), padL - 6, y);
    }

    // Downsample if huge
    const n = values.length;
    const stride = Math.max(1, Math.floor(n / plotW));
    const avg = movingAverage(values, windowSize);

    // Raw series (faded)
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.22;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < n; i += stride) {
      const x = padL + (i / Math.max(1, n - 1)) * plotW;
      const y = padT + (1 - (values[i] - yMin) / (yMax - yMin)) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Moving average (crisp)
    ctx.globalAlpha = 1;
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < n; i += stride) {
      const x = padL + (i / Math.max(1, n - 1)) * plotW;
      const y = padT + (1 - (avg[i] - yMin) / (yMax - yMin)) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    const lastX = padL + plotW;
    const lastY = padT + (1 - (avg[n - 1] - yMin) / (yMax - yMin)) * plotH;
    ctx.lineTo(lastX, lastY);
    ctx.stroke();

    // X-axis label
    ctx.fillStyle = "#8b949e";
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText(`ep ${n}`, padL + plotW, h - 4);
  }

  global.MazeRenderer = MazeRenderer;
  global.ChartRenderer = { drawCurve };
})(window);
