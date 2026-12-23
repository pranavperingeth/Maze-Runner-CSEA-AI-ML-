/**
 * High-DPI HTML5 Canvas renderers for the rounded Maze grid (with vector
 * policy chevrons, Q-heatmap, glowing nodes, hole pits) and gradient area charts.
 */
(function (global) {
  "use strict";

  function drawRoundedRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(x, y, w, h, r);
    } else {
      ctx.rect(x, y, w, h);
    }
  }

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
      const availW = Math.max(100, (containerEl ? containerEl.clientWidth : 640) - 28);
      const maxH = Math.min(560, Math.max(310, global.innerHeight * 0.53));
      const rawCell = Math.floor(Math.min(availW / cols, maxH / rows));
      this.cellSize = Math.max(3, Math.min(62, rawCell));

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
      if (r < 0 || nrOut(r, this.rows) || c < 0 || nrOut(c, this.cols)) return null;
      return { r, c };
    }

    render({ grid, Q = null, path = null, agentPos = null, showPolicy = true, showHeatmap = false, showTrail = true }) {
      const rows = grid.length;
      const cols = grid[0].length;
      const cs = this.cellSize;
      const ctx = this.ctx;
      const light = document.documentElement.dataset.theme === "light";
      const gap = cs >= 12 ? 1 : 0.5;
      const size = cs - gap * 2;
      const radius = Math.max(1.5, cs * 0.18);

      ctx.clearRect(0, 0, cols * cs, rows * cs);

      // Compute heatmap min/max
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
          const x = c * cs + gap;
          const y = r * cs + gap;

          if (ch === "#") {
            ctx.fillStyle = light ? "#485674" : "#526483";
            drawRoundedRect(ctx, x, y, size, size, radius);
            ctx.fill();
            // Faint top highlight
            ctx.fillStyle = "rgba(148, 163, 184, 0.08)";
            ctx.fillRect(x + radius * 0.5, y + 0.5, Math.max(1, size - radius), 1);
            continue;
          }

          if (ch === "S") {
            const grad = ctx.createLinearGradient(x, y, x + size, y + size);
            grad.addColorStop(0, "#3b82f6");
            grad.addColorStop(1, "#2563eb");
            ctx.save();
            ctx.shadowColor = "rgba(59, 130, 246, 0.55)";
            ctx.shadowBlur = 8;
            ctx.fillStyle = grad;
            drawRoundedRect(ctx, x, y, size, size, radius);
            ctx.fill();
            ctx.restore();
          } else if (ch === "G") {
            const grad = ctx.createLinearGradient(x, y, x + size, y + size);
            grad.addColorStop(0, "#34d399");
            grad.addColorStop(1, "#059669");
            ctx.save();
            ctx.shadowColor = "rgba(16, 185, 129, 0.7)";
            ctx.shadowBlur = 12;
            ctx.fillStyle = grad;
            drawRoundedRect(ctx, x, y, size, size, radius);
            ctx.fill();
            ctx.restore();
          } else if (ch === "X") {
            ctx.fillStyle = "#dc2626";
            drawRoundedRect(ctx, x, y, size, size, radius);
            ctx.fill();

            // Dark inner circle ("hole")
            ctx.fillStyle = "rgba(11, 15, 23, 0.72)";
            ctx.beginPath();
            ctx.arc(x + size / 2, y + size / 2, Math.max(1, size * 0.28), 0, Math.PI * 2);
            ctx.fill();
          } else {
            ctx.fillStyle = light ? "#ffffff" : "#19253a";
            drawRoundedRect(ctx, x, y, size, size, radius);
            ctx.fill();
          }

          // Optional Q-Value heatmap tint
          if (showHeatmap && Q && (ch === "." || ch === "S") && qMax > qMin) {
            const off = (r * cols + c) * 4;
            const mx = Math.max(Q[off], Q[off + 1], Q[off + 2], Q[off + 3]);
            const mn = Math.min(Q[off], Q[off + 1], Q[off + 2], Q[off + 3]);
            if (mx !== mn) {
              const t = Math.max(0, Math.min(1, (mx - qMin) / (qMax - qMin)));
              const hue = Math.round(t * 155);
              ctx.fillStyle = `hsla(${hue}, 82%, 44%, 0.42)`;
              drawRoundedRect(ctx, x, y, size, size, radius);
              ctx.fill();
            }
          }

          // Cell labels (S / G always when >= 13px; X only when >= 22px)
          if ((ch === "S" || ch === "G") && cs >= 13) {
            ctx.fillStyle = "#ffffff";
            ctx.font = `700 ${Math.max(8, Math.floor(cs * 0.45))}px "JetBrains Mono", monospace`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(ch, c * cs + cs / 2, r * cs + cs / 2 + 0.5);
          } else if (ch === "X" && cs >= 22) {
            ctx.fillStyle = "rgba(255, 255, 255, 0.88)";
            ctx.font = `700 ${Math.floor(cs * 0.34)}px "JetBrains Mono", monospace`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("X", c * cs + cs / 2, r * cs + cs / 2 + 0.5);
          }
        }
      }

      // Policy vector chevrons overlay (actions: 0=up, 1=down, 2=left, 3=right)
      if (showPolicy && Q && cs >= 10) {
        const angles = [-Math.PI / 2, Math.PI / 2, Math.PI, 0];
        const chevR = Math.max(2.5, cs * 0.22);
        ctx.strokeStyle = light ? "#334565" : "#d6def3";
        ctx.lineWidth = Math.max(1.2, cs * 0.08);
        ctx.lineCap = "round";
        ctx.lineJoin = "round";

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

            const cx = c * cs + cs / 2;
            const cy = r * cs + cs / 2;
            ctx.save();
            ctx.translate(cx, cy);
            ctx.rotate(angles[bestA]);
            ctx.beginPath();
            ctx.moveTo(-chevR * 0.55, -chevR * 0.75);
            ctx.lineTo(chevR * 0.65, 0);
            ctx.lineTo(-chevR * 0.55, chevR * 0.75);
            ctx.stroke();
            ctx.restore();
          }
        }
      }

      // Agent trail
      if (showTrail && path && path.length > 1) {
        ctx.save();
        ctx.strokeStyle = "rgba(245, 158, 11, 0.9)";
        ctx.lineWidth = Math.max(1, cs * 0.19);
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

        if (cs >= 14) {
          ctx.fillStyle = "rgba(251, 191, 36, 0.9)";
          const dotR = Math.max(1.6, cs * 0.12);
          for (let i = 0; i < path.length; i++) {
            const [pr, pc] = path[i];
            ctx.beginPath();
            ctx.arc(pc * cs + cs / 2, pr * cs + cs / 2, dotR, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.restore();
      }

      // Active animated agent marker
      if (agentPos) {
        const [ar, ac] = agentPos;
        const cx = ac * cs + cs / 2;
        const cy = ar * cs + cs / 2;
        ctx.save();
        ctx.fillStyle = "#f59e0b";
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = Math.max(1.5, cs * 0.08);
        ctx.shadowColor = "rgba(245, 158, 11, 0.85)";
        ctx.shadowBlur = 12;
        ctx.beginPath();
        ctx.arc(cx, cy, Math.max(1.5, cs * 0.3), 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  function nrOut(v, limit) {
    return v >= limit;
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

  function drawCurve(canvas, values, { color = "#38bdf8", fixedMin = null, fixedMax = null } = {}) {
    const dpr = global.devicePixelRatio || 1;
    const w = canvas.clientWidth || 320;
    const h = canvas.clientHeight || 170;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.clearRect(0, 0, w, h);

    const padL = 42;
    const padR = 10;
    const padT = 10;
    const padB = 14;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    if (!values || values.length === 0) {
      ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
      ctx.strokeRect(padL, padT, plotW, plotH);
      ctx.fillStyle = getComputedStyle(canvas).color;
      ctx.font = '11px "JetBrains Mono", monospace';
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
    if (yMax <= yMin) yMax = yMin + 1;

    // 3 horizontal gridlines + labels
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    ctx.fillStyle = getComputedStyle(canvas).color;
    ctx.font = '10px "JetBrains Mono", monospace';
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

    const n = values.length;
    const windowSize = Math.max(3, Math.round(n / 30));
    const avg = movingAverage(values, windowSize);

    // Raw series at low alpha
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.2;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = padL + (i / Math.max(1, n - 1)) * plotW;
      const y = padT + (1 - (values[i] - yMin) / (yMax - yMin)) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.globalAlpha = 1;

    // Gradient area fill under moving average
    const areaGrad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
    areaGrad.addColorStop(0, "rgba(245, 158, 11, 0.25)");
    areaGrad.addColorStop(1, "rgba(245, 158, 11, 0.0)");

    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = padL + (i / Math.max(1, n - 1)) * plotW;
      const y = padT + (1 - (avg[i] - yMin) / (yMax - yMin)) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.lineTo(padL, padT + plotH);
    ctx.closePath();
    ctx.fillStyle = areaGrad;
    ctx.fill();

    // Moving average line
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = padL + (i / Math.max(1, n - 1)) * plotW;
      const y = padT + (1 - (avg[i] - yMin) / (yMax - yMin)) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  global.MazeRenderer = MazeRenderer;
  global.ChartRenderer = { drawCurve };
})(window);
