// Theme-aware responsive SVG charts for Understanding Inference Engine Scheduling Logic (Part 2).
// Visual palette matches Part 1 (nano-vllm-scheduling.css); every experiment figure renders directly without tab toggles.
(function () {
  const ink = "var(--text)";
  const quiet = "var(--nv-quiet)";
  const line = "var(--line)";
  const nanoC = "var(--A)";
  const miniC = "var(--C)";
  const warnC = "var(--D)";
  const purpC = "var(--B)";
  const errC = "var(--nv-error)";
  const tint = (paint, pct) => `color-mix(in srgb, ${paint} ${pct}%, var(--bg))`;

  function svg(w, h, body) {
    return `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true">${body}</svg>`;
  }
  function rect(x, y, w, h, fill, rx = 4, extra = "") {
    return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(0, w).toFixed(1)}" height="${Math.max(0, h).toFixed(1)}" rx="${rx}" fill="${fill}" ${extra}/>`;
  }
  function text(x, y, str, size = 12, fill = quiet, weight = 500, anchor = "middle", extra = "") {
    return `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" font-size="${size}" fill="${fill}" font-weight="${weight}" text-anchor="${anchor}" dominant-baseline="central" ${extra}>${str}</text>`;
  }
  function lineEl(x1, y1, x2, y2, stroke = line, w = 1, dash = "none", opacity = 1) {
    return `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${stroke}" stroke-width="${w}" stroke-dasharray="${dash}" opacity="${opacity}"/>`;
  }
  function pathEl(d, stroke, w = 2, dash = "none", fill = "none", opacity = 1) {
    return `<path d="${d}" stroke="${stroke}" stroke-width="${w}" stroke-dasharray="${dash}" fill="${fill}" stroke-linecap="round" stroke-linejoin="round" opacity="${opacity}"/>`;
  }
  function circle(x, y, r, fill, stroke = "var(--bg)", sw = 1.5) {
    return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`;
  }
  function watchWidth(el, render) {
    let w = 0;
    const resize = () => {
      const next = el.clientWidth;
      if (next && Math.abs(next - w) > 2) {
        w = next;
        render(w);
      }
    };
    new ResizeObserver(resize).observe(el);
    resize();
  }
  function legendHtml(items) {
    return `<div class="nv-key">${items.map(([c, label, type]) => {
      const icon = type === "dash"
        ? `<i style="display:inline-block;width:16px;border-top:2px dashed ${c};vertical-align:middle"></i>`
        : type === "dot"
          ? `<i class="nv-dot" style="color:${c}"></i>`
          : `<i class="nv-bar" style="color:${c}"></i>`;
      return `<span>${icon}${label}</span>`;
    }).join("")}</div>`;
  }
  function niceTicks(maxVal, count = 4) {
    if (maxVal <= 0) return [0, 1];
    const rough = maxVal / count;
    const pow = Math.pow(10, Math.floor(Math.log10(rough)));
    const norm = rough / pow;
    const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * pow;
    const ticks = [];
    for (let v = 0; v <= maxVal + step * 0.01; v += step) ticks.push(Number(v.toPrecision(6)));
    if (ticks[ticks.length - 1] < maxVal) ticks.push(Number((ticks[ticks.length - 1] + step).toPrecision(6)));
    return ticks;
  }
  function fmtNum(v) {
    if (Math.abs(v) >= 1000) return `${(v / 1000).toFixed(v % 1000 === 0 ? 0 : 1)}k`;
    return Number.isInteger(v) ? String(v) : v.toFixed(v < 10 ? 2 : 1);
  }

  // =========================================================================
  // 1. Step 1: Kernel Calibration (Separate Prefill & Decode figures)
  // =========================================================================
  function mountKernelChart(elId, cfg) {
    const el = document.getElementById(elId);
    if (!el) return;
    watchWidth(el, (width) => {
      const W = Math.max(320, width);
      const small = W < 540;
      const n = cfg.items.length;
      const padL = 48, padR = 46, padT = 26, padB = small && cfg.splitLbl ? 48 : 36;
      const H = 250;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;
      const maxMs = Math.max(...cfg.items.map(x => Math.max(x.nano, x.mini))) * 1.15;
      const ticks = niceTicks(maxMs, 4);
      const yMax = ticks[ticks.length - 1];
      const yMs = v => padT + plotH * (1 - v / yMax);
      const yR = r => padT + plotH * (1 - r / cfg.rMax);

      let b = "";
      ticks.forEach(t => {
        const y = yMs(t);
        b += lineEl(padL, y, W - padR, y, line, 1, t === 0 ? "none" : "3 3");
        b += text(padL - 6, y, fmtNum(t), 10.5, quiet, 500, "end");
      });
      b += text(padL - 6, padT - 13, "耗时 (ms)", 10.5, quiet, 600, "end");
      b += text(W - padR + 6, padT - 13, "比值", 10.5, warnC, 600, "start");

      b += lineEl(padL, yR(1.0), W - padR, yR(1.0), warnC, 1, "4 3", 0.55);
      b += text(W - padR + 5, yR(1.0), "1.0×", 10, warnC, 600, "start");
      b += text(W - padR + 5, yR(cfg.rMax), `${cfg.rMax.toFixed(1)}×`, 10, warnC, 500, "start");

      const grpW = plotW / n;
      const barW = Math.min(28, grpW * 0.32);
      const ratioPts = [];

      cfg.items.forEach((it, i) => {
        const cx = padL + (i + 0.5) * grpW;
        b += rect(cx - barW - 1.5, yMs(it.nano), barW, plotH * (it.nano / yMax), nanoC, 3);
        b += rect(cx + 1.5, yMs(it.mini), barW, plotH * (it.mini / yMax), miniC, 3);
        if (small && cfg.splitLbl) {
          const [p1, p2] = it.lbl.split("·");
          b += text(cx, padT + plotH + 14, p1, 9.5, quiet, 600, "middle");
          b += text(cx, padT + plotH + 27, p2, 9.5, quiet, 500, "middle");
        } else {
          b += text(cx, padT + plotH + 16, it.lbl, small ? 10 : 11, quiet, 500, "middle");
        }
        ratioPts.push([cx, yR(it.ratio), it.ratio]);
      });

      const pathD = ratioPts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
      b += pathEl(pathD, warnC, 2);
      ratioPts.forEach(([x, y, r]) => {
        b += circle(x, y, 4, warnC);
        b += text(x, y - 12, `${r.toFixed(2)}×`, 10.5, warnC, 700, "middle");
      });

      el.innerHTML = `<div class="nv-title">${cfg.title}</div>`
        + legendHtml([
          [nanoC, "Nano vLLM (FA2)", "bar"],
          [miniC, "Mini SGLang (FlashInfer)", "bar"],
          [warnC, "比值 Nano / Mini（右轴）", "dot"],
        ])
        + svg(W, H, b);
    });
  }

  // =========================================================================
  // 2. Step 2: Goodput Ratio Heatmap (Fixed & Bimodal, no toggle)
  // =========================================================================
  function mountStep2() {
    const el = document.getElementById("cmp-step2-heatmap");
    if (!el) return;
    const cols = ["1× (Oracle)", "2×", "4×", "8×"];
    const rows = ["Tight (4K)", "Medium (8K)", "Loose (16K)"];
    const panels = [
      {
        title: "Fixed 分布（100% @ 200 tok）",
        cells: [
          [{ r: 0.28, n: 0.53, m: 1.87, res: "0.2%" }, { r: 1.21, n: 0.53, m: 0.43, res: "30.3%" }, { r: 2.36, n: 0.52, m: 0.22, res: "53.4%" }, { r: 6.46, n: 0.52, m: 0.08, res: "74.7%" }],
          [{ r: 0.35, n: 2.28, m: 6.61, res: "0.2%" }, { r: 0.59, n: 2.06, m: 3.52, res: "28.3%" }, { r: 2.08, n: 2.05, m: 0.98, res: "52.8%" }, { r: 6.98, n: 2.04, m: 0.29, res: "74.0%" }],
          [{ r: 0.81, n: 5.38, m: 6.62, res: "0.1%" }, { r: 0.81, n: 5.35, m: 6.59, res: "18.4%" }, { r: 0.93, n: 5.36, m: 5.76, res: "45.8%" }, { r: 2.69, n: 5.33, m: 1.98, res: "70.6%" }],
        ],
      },
      {
        title: "Bimodal 分布（80% @ 50 + 20% @ 800）",
        cells: [
          [{ r: 1.15, n: 0.97, m: 0.84, res: "29.7%" }, { r: 1.16, n: 0.97, m: 0.84, res: "33.3%" }, { r: 1.34, n: 1.01, m: 0.75, res: "38.7%" }, { r: 2.68, n: 1.01, m: 0.38, res: "62.4%" }],
          [{ r: 0.96, n: 2.44, m: 2.53, res: "22.9%" }, { r: 1.04, n: 2.43, m: 2.33, res: "24.9%" }, { r: 1.38, n: 2.43, m: 1.76, res: "30.4%" }, { r: 2.13, n: 2.43, m: 1.14, res: "60.8%" }],
          [{ r: 0.65, n: 2.49, m: 3.84, res: "14.6%" }, { r: 0.65, n: 2.49, m: 3.83, res: "16.5%" }, { r: 0.65, n: 2.49, m: 3.85, res: "20.5%" }, { r: 0.83, n: 2.50, m: 3.02, res: "45.8%" }],
        ],
      },
    ];
    function cellFill(r) {
      if (r >= 1.0) return tint(nanoC, Math.round(Math.min(62, 16 + Math.log2(r) * 18)));
      return tint(miniC, Math.round(Math.min(55, 16 + Math.log2(1 / r) * 20)));
    }
    watchWidth(el, (width) => {
      const W = Math.max(320, width);
      const stacked = W < 640;
      const gap = 22;
      const pW = stacked ? W : (W - gap) / 2;
      const rowLblW = 78;
      const cellGap = 5;
      const cellW = (pW - rowLblW - 3 * cellGap - 6) / 4;
      const cellH = 54;
      const pH = 44 + 3 * (cellH + cellGap) + 8;
      const H = stacked ? pH * 2 + 16 : pH;

      let b = "";
      panels.forEach((p, pi) => {
        const ox = stacked ? 0 : pi * (pW + gap);
        const oy = stacked ? pi * (pH + 16) : 0;
        b += text(ox + rowLblW + (pW - rowLblW) / 2, oy + 12, p.title, 12.5, ink, 650, "middle");
        cols.forEach((c, ci) => {
          const cx = ox + rowLblW + ci * (cellW + cellGap) + cellW / 2;
          b += text(cx, oy + 32, ci === 0 && cellW < 62 ? "1×" : c, 10.5, quiet, 600, "middle");
        });
        rows.forEach((rl, ri) => {
          const y = oy + 44 + ri * (cellH + cellGap);
          b += text(ox + rowLblW - 8, y + cellH / 2, rl, 11, quiet, 600, "end");
          p.cells[ri].forEach((c, ci) => {
            const x = ox + rowLblW + ci * (cellW + cellGap);
            const border = c.r >= 1.0 ? nanoC : miniC;
            b += rect(x, y, cellW, cellH, cellFill(c.r), 6, `stroke="${border}" stroke-opacity="0.35" stroke-width="1"`);
            b += text(x + cellW / 2, y + 15, `${c.r.toFixed(2)}×`, 12.5, ink, 700, "middle");
            b += text(x + cellW / 2, y + 31, `${c.n.toFixed(2)} / ${c.m.toFixed(2)}`, 9.2, quiet, 500, "middle");
            b += text(x + cellW / 2, y + 44, `Res ${c.res}`, 8.8, quiet, 500, "middle");
          });
        });
      });

      el.innerHTML = `<div class="nv-title">Goodput 比值热力矩阵（Nano / Mini，单元格内附 Goodput 明细与 Mini 预留占比）</div>`
        + legendHtml([
          [miniC, "< 1.0×（Mini SGLang 占优）", "bar"],
          [nanoC, "> 1.0×（Nano vLLM 反超）", "bar"],
        ])
        + svg(W, H, b);
    });
  }

  // =========================================================================
  // 3. Step 3: Burst Interference (Separate Size & Rate figures)
  // =========================================================================
  function mountBurstChart(elId, cfg) {
    const el = document.getElementById(elId);
    if (!el) return;
    watchWidth(el, (width) => {
      const W = Math.max(320, width);
      const padL = 50, padR = 16, padT = 26, padB = 46;
      const H = 248;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;
      const yMax = 1800;
      const ticks = [0, 400, 800, 1200, 1600];
      const yS = v => padT + plotH * (1 - v / yMax);

      let b = "";
      ticks.forEach(t => {
        const y = yS(t);
        b += lineEl(padL, y, W - padR, y, line, 1, t === 0 ? "none" : "3 3");
        b += text(padL - 7, y, `${t}`, 10.5, quiet, 500, "end");
      });
      b += text(padL - 7, padT - 13, "ITL (ms)", 10.5, quiet, 600, "end");

      const grpW = plotW / cfg.groups.length;
      const barW = Math.min(28, grpW * 0.28);

      cfg.groups.forEach((g, i) => {
        const cx = padL + (i + 0.5) * grpW;
        b += rect(cx - barW - 2, yS(g.nMax), barW, plotH * (g.nMax / yMax), nanoC, 3);
        b += text(cx - barW / 2 - 2, yS(g.nMax) - 9, `${Math.round(g.nMax)}`, 10, nanoC, 700, "middle");
        b += rect(cx + 2, yS(g.mMax), barW, plotH * (g.mMax / yMax), miniC, 3);
        b += text(cx + barW / 2 + 2, yS(g.mMax) - 9, `${Math.round(g.mMax)}`, 10, miniC, 700, "middle");
        const nP99H = Math.max(2.5, plotH * (g.nP99 / yMax));
        const mP99H = Math.max(2.5, plotH * (g.mP99 / yMax));
        b += rect(cx - barW - 2, padT + plotH - nP99H, barW, nP99H, warnC, 1);
        b += rect(cx + 2, padT + plotH - mP99H, barW, mP99H, warnC, 1);
        b += text(cx, padT + plotH + 15, g.lbl, 11, ink, 600, "middle");
        b += text(cx, padT + plotH + 31, `连续 Prefill ${g.steps} · P99 ${g.nP99}/${g.mP99}ms`, 9.5, quiet, 450, "middle");
      });

      el.innerHTML = `<div class="nv-title">${cfg.title}</div>`
        + legendHtml([
          [nanoC, "Nano ITL Max (ms)", "bar"],
          [miniC, "Mini ITL Max (ms)", "bar"],
          [warnC, "ITL P99 位置（全程 < 32 ms）", "bar"],
        ])
        + svg(W, H, b);
    });
  }

  // =========================================================================
  // 4. Step 4: Real Traces (Separate figures for Bailian & Mooncake + Queue & KV)
  // =========================================================================
  const step4Data = {
    bailian: {
      name: "Qwen Bailian Trace（500 条请求）",
      qps: [1.20, 1.64, 2.24, 2.99, 4.48, 7.47],
      nano: {
        ttft: [4582, 17322, 95098, 147289, 209739, 239573],
        tpot: [21.8, 31.0, 32.0, 32.9, 34.9, 32.4],
        goodput: [1.02, 0.45, 0.08, 0.04, 0.04, 0.04],
        tput: [1.16, 1.50, 1.50, 1.51, 1.48, 1.54],
      },
      mini: {
        ttft: [2109, 5266, 48365, 85220, 139741, 182451],
        tpot: [12.8, 14.5, 17.0, 15.6, 16.8, 17.0],
        goodput: [1.14, 1.20, 0.42, 0.05, 0.05, 0.05],
        tput: [1.19, 1.60, 1.80, 1.92, 1.92, 1.94],
      },
    },
    mooncake: {
      name: "Mooncake Conversation Trace（500 条请求）",
      qps: [1.06, 1.67, 2.58, 3.79],
      nano: {
        ttft: [198952, 403033, 474095, 549022],
        tpot: [38.7, 35.2, 32.3, 34.1],
        goodput: [0.01, 0.01, 0.01, 0.01],
        tput: [0.73, 0.70, 0.74, 0.72],
      },
      mini: {
        ttft: [65610, 217898, 317147, 376392],
        tpot: [26.6, 23.9, 23.7, 23.9],
        goodput: [0.03, 0.01, 0.01, 0.01],
        tput: [0.92, 0.95, 0.96, 0.97],
      },
    },
  };

  function drawLinePanel(ox, oy, w, h, title, yLabel, xVals, seriesA, seriesB, opts = {}) {
    const padL = 48, padR = 14, padT = 30, padB = 34;
    const pW = w - padL - padR;
    const pH = h - padT - padB;
    const xMin = 0, xMax = Math.max(...xVals) * 1.06;
    const rawMax = Math.max(...seriesA, ...seriesB, opts.minYMax || 0) * 1.12;
    const ticks = niceTicks(rawMax, 4);
    const yMax = ticks[ticks.length - 1];
    const xS = v => ox + padL + pW * ((v - xMin) / (xMax - xMin));
    const yS = v => oy + padT + pH * (1 - v / yMax);

    let b = "";
    b += text(ox + padL + pW / 2, oy + 12, title, 12, ink, 650, "middle");
    ticks.forEach(t => {
      const y = yS(t);
      b += lineEl(ox + padL, y, ox + w - padR, y, line, 1, t === 0 ? "none" : "3 3");
      b += text(ox + padL - 6, y, opts.yFmt ? opts.yFmt(t) : fmtNum(t), 10, quiet, 500, "end");
    });
    if (opts.sloY && opts.sloY <= yMax) {
      const sy = yS(opts.sloY);
      b += lineEl(ox + padL, sy, ox + w - padR, sy, warnC, 1.2, "4 3", 0.75);
      b += text(ox + w - padR - 2, sy - 8, opts.sloLbl || "SLO", 9.5, warnC, 650, "end");
    }
    xVals.forEach(xv => {
      const x = xS(xv);
      b += lineEl(x, oy + padT + pH, x, oy + padT + pH + 4, line, 1);
      b += text(x, oy + padT + pH + 14, xv.toFixed(1), 9.5, quiet, 500, "middle");
    });
    b += text(ox + padL + pW / 2, oy + h - 5, "有效到达速率 QPS (req/s)", 10, quiet, 500, "middle");
    b += text(ox + padL - 6, oy + padT - 10, yLabel, 9.5, quiet, 600, "end");

    [[seriesA, nanoC], [seriesB, miniC]].forEach(([arr, col]) => {
      const d = arr.map((v, i) => `${i === 0 ? "M" : "L"}${xS(xVals[i]).toFixed(1)} ${yS(v).toFixed(1)}`).join(" ");
      b += pathEl(d, col, 2.2);
      arr.forEach((v, i) => { b += circle(xS(xVals[i]), yS(v), 3.6, col); });
    });
    return b;
  }

  function mountStep4Dual(elId, trace, kind) {
    const el = document.getElementById(elId);
    if (!el) return;
    const d = step4Data[trace];
    watchWidth(el, (width) => {
      const W = Math.max(320, width);
      const stacked = W < 580;
      const gap = 16;
      const pW = stacked ? W : (W - gap) / 2;
      const pH = 215;
      const H = stacked ? pH * 2 + 12 : pH;

      let b = "";
      if (kind === "latency") {
        b += drawLinePanel(0, 0, pW, pH, "TTFT P99 随 QPS 变化", "s", d.qps,
          d.nano.ttft.map(v => v / 1000), d.mini.ttft.map(v => v / 1000),
          { sloY: 1, sloLbl: "SLO 1s", yFmt: v => `${v.toFixed(0)}s` });
        b += drawLinePanel(stacked ? 0 : pW + gap, stacked ? pH + 12 : 0, pW, pH,
          "TPOT P99 随 QPS 变化", "ms", d.qps, d.nano.tpot, d.mini.tpot,
          { sloY: 50, sloLbl: "SLO 50ms", minYMax: 52 });
      } else {
        b += drawLinePanel(0, 0, pW, pH, "SLO Goodput 随 QPS 变化", "req/s", d.qps,
          d.nano.goodput, d.mini.goodput, { minYMax: trace === "mooncake" ? 0.1 : 1.3 });
        b += drawLinePanel(stacked ? 0 : pW + gap, stacked ? pH + 12 : 0, pW, pH,
          "持续吞吐 Throughput 随 QPS 变化", "req/s", d.qps, d.nano.tput, d.mini.tput,
          { minYMax: 1.0 });
      }

      const title = kind === "latency"
        ? `${d.name}：TTFT P99 与 TPOT P99`
        : `${d.name}：SLO Goodput 与持续吞吐`;
      el.innerHTML = `<div class="nv-title">${title}</div>`
        + legendHtml([
          [nanoC, "Nano vLLM", "dot"],
          [miniC, "Mini SGLang", "dot"],
          ...(kind === "latency" ? [[warnC, "SLO 阈值线", "dash"]] : []),
        ])
        + svg(W, H, b);
    });
  }

  const tsData = {
    nano: {
      pts: [[0,0,1,1,0,0],[3.9,15,11,14.25,.25,0],[7.3,36,6,15.5,.5,0],[11.3,54,8,13,3,0],[15.1,76,13,15.75,.25,0],[18.9,91,11,15.75,.25,0],[22.4,107,7,15,1,0],[25.9,123,11,13.25,2.25,0],[29.5,148,9,15.25,.5,0],[33.1,154,16,15.25,.5,0],[37,177,15,14.75,1.25,0],[40.8,192,15,16,0,0],[44.3,221,9,13.75,2.25,0],[47.9,233,11,14.25,1.5,0],[51.3,256,8,14,1.5,0],[55,283,12,15.75,.25,0],[58.8,301,22,16,0,0],[62.7,330,14,14.75,1,0],[66.2,365,8,14.75,1,0],[69.8,364,10,14.25,1.5,0],[73.7,356,10,13.5,2.5,0],[77.4,354,7,15.5,.5,0],[81.1,350,6,15.5,.5,0],[84.7,350,5,12.75,3.25,0],[88.2,346,6,13.75,1.75,0],[92.2,338,9,15.25,.75,0],[95.8,326,12,15.75,.25,0],[99.4,322,9,15.25,.5,0],[103.1,321,7,15.25,.75,0],[106.8,317,8,16,0,0],[110.6,313,7,15.25,.5,0],[113.9,313,6,16,0,0],[118,306,7,16,0,0],[121.7,297,10,14.25,1.75,0],[125.1,296,8,15.75,.25,0],[128.8,290,7,15.5,.25,0],[132.1,288,6,14.75,1,0],[135.8,284,6,13.75,2.25,0],[139.2,283,5,15.5,.5,0],[143.4,259,19,15.25,.75,0],[146.7,259,14,15.25,.5,0],[150.4,252,10,15.75,.25,0],[154,247,9,15.25,.5,0],[157.7,238,11,15.5,.5,0],[161.4,232,9,14.75,1.25,0],[165.1,231,8,16,0,0],[168.8,225,10,16,0,0],[172.2,222,10,14.75,1.25,0],[175.7,217,8,15.25,.25,0],[179.2,213,6,13.25,2,0],[182.9,207,9,15.75,.25,0],[186.4,205,8,15.75,.25,0],[189.9,198,11,13.5,2.5,0],[193.1,196,9,14.5,1.5,0],[196.8,182,13,15.75,0,0],[199.9,181,8,14.25,1.25,0],[203.2,180,6,14.75,1.25,0],[206.4,180,5,14.75,1,0],[210.2,175,5,15.25,.75,0],[213.3,175,4,13,3,0],[217,171,5,12.25,3.5,0],[220.9,160,10,15.75,0,0],[224.6,151,9,14,1.75,0],[228.4,144,9,15.25,.5,0],[231.8,138,9,14.75,.75,0],[235.8,129,10,15,1,0],[239.5,127,9,16,0,0],[243.3,117,15,15.25,.75,0],[247.5,105,17,15.75,.25,0],[251,103,11,16,0,0],[254.8,92,11,15,.5,0],[258.4,86,10,15.75,.25,0],[261.8,83,9,16,0,0],[265.2,78,11,15.25,.75,0],[268.6,75,10,13.5,2.25,0],[272.2,70,11,14.75,1,0],[275.8,60,11,15.5,.25,0],[279.3,54,12,16,0,0],[283.1,40,12,14.25,1.5,0],[286.7,38,7,15.25,.5,0],[290,37,5,15.5,.5,0],[293.8,26,10,15.75,.25,0],[297.2,26,7,15.75,.25,0],[300.7,17,9,15,.75,0],[304.4,14,9,15.75,.25,0],[307.9,4,12,14.25,1.25,0],[311.5,0,7,10,4.75,0],[314.6,0,4,8.25,6,0],[317.7,0,1,1,12.5,0],[320.6,0,1,1.25,12.25,0],[323.4,0,1,1.25,12.25,0],[323.8,0,0,0,13.25,0]],
      preempts: [8,13.5,20.6,25,29.6,31.4,32.9,36.2,38.2,39.8,41.3,43.8,46.2,55.5,58.3,60.7,64,68.1,75.9,83.2,92.6,94.1,96.7,98.2,107.8,115.4,120.5,124.2,130.2,138.1,141,143.7,145.3,147.6,150,152.5,154.5,156.7,159.8,162.9,166.7,168.8,183.5,186.3,188.2,190.3,192.5,194.6,207.6,221,227.7,235.2,238.4,240.1,242.1,245.6,247.6,252.1,254.1,256.2,258.2,260.6,262.8,264.5,269.9,273.4,276.4,278.9,281,282.5,287.2,289,293,299.1,305.7],
    },
    mini: {
      pts: [[.1,0,1,1,0,.5],[3.4,12,10,14,.25,2],[6.6,31,6,12.5,3.5,.5],[10.5,48,8,13.25,0,1],[13.9,65,10,10.75,4.75,2],[17.3,83,9,14,1.5,1.5],[20.4,93,6,13.75,2.25,.75],[23.6,104,10,13,.5,2.5],[26.5,117,15,12.5,3.5,3.5],[29.1,127,11,13,2.75,2.25],[31.9,137,10,12,3,3.25],[34.5,150,13,11.5,4.25,3.5],[37.1,169,7,12,3.25,1.75],[40.1,181,10,13.25,1.75,2.5],[42.9,196,8,13.25,2.5,2],[45.7,209,13,13.25,.25,2.5],[48.8,206,18,11,4.25,4.25],[51.7,230,11,13.75,1.75,2],[54.7,254,6,13,1.5,1.5],[57.6,279,10,14,0,1.25],[60.8,300,10,13.75,0,2],[63.7,320,6,12.5,3.5,.75],[67.3,351,5,13.5,0,1.5],[70.2,350,5,12.75,3.25,1.25],[73.2,346,5,11.5,3,1.25],[76.3,339,7,7.75,5.75,2.75],[79.4,332,6,13.25,2.5,2.75],[81.9,326,8,10.75,5.25,3],[84.4,322,9,13.25,0,2],[87.2,321,5,14.75,1.25,1.25],[90.1,318,6,14.25,0,1.25],[92.9,313,6,12.75,2.5,1.25],[95.7,308,8,13.25,0,1.75],[98.8,303,6,12.75,.75,1],[101.8,296,8,13,1.5,.75],[104.6,292,6,14.25,.5,.75],[107.5,288,5,13.5,2.25,1],[110.3,287,4,13.25,.5,.5],[113.5,283,5,15.5,0,.25],[116.7,263,14,10.5,5.25,3],[119.4,259,13,14.25,1.75,1.75],[122.4,250,11,12,4,3.75],[124.7,250,6,9.75,6.25,2.5],[127.4,248,6,14,2,1.5],[130.2,237,8,9.75,4.25,2.75],[133,234,7,13.75,2,1.5],[136.1,229,7,14.25,1,1.5],[138.8,225,8,13,1.25,2.75],[141.6,222,7,11.75,2.25,1.75],[144.5,216,7,12.75,.75,2.75],[147.6,212,6,13,0,2.75],[150.6,207,7,11.75,4,3.75],[153.7,202,9,11.5,4,4.25],[156.5,198,11,12.75,3,3],[159.5,197,9,13.75,2,1],[162.5,188,7,10.5,5.25,3.5],[165.4,186,6,13,3,2.75],[168.5,180,7,13.25,2.25,2],[171.6,179,6,13.25,.5,1.25],[174.8,175,4,12.5,1,1],[177.5,173,5,15,0,.5],[180.5,165,8,13.75,.75,2.25],[183.5,157,8,12.25,3,2],[186.5,148,9,11.25,3.25,1.75],[189.3,144,7,14.25,1.5,1],[192.3,134,11,13.75,.5,2],[194.9,129,9,13,3,2],[197.7,122,11,13,1,2.75],[200.4,114,11,12,4,1.5],[203.4,104,12,13,3,2.5],[206.1,100,11,13.5,0,1.5],[209,89,9,11.75,2.25,3.75],[211.4,87,7,9.75,6,2],[214.3,82,8,11.5,3.5,3.5],[217,79,8,13.75,1,2.25],[219.8,73,10,13.75,2.25,1.75],[222.6,63,11,13,2.75,2.5],[225,61,8,11.25,4.75,1.25],[228.1,51,10,13,2.5,1.5],[231.1,40,8,11.75,4.25,1],[234.1,37,5,15,.75,1],[236.9,34,6,13.25,2.25,1.75],[239.6,27,8,13.5,.5,1],[242.5,21,10,13.75,0,2],[245.2,17,7,12,4,1.25],[248.4,7,10,12.25,2,2.25],[251.2,0,8,10.5,5,2.5],[253.3,0,3,6.75,8.75,1],[255,0,1,1,14.5,.5],[256.3,0,1,1.25,14.5,.25],[257.7,0,1,1.25,14.5,.25],[257.8,0,0,0,15.75,0]],
      preempts: [],
    },
  };

  function mountStep4TS(elId, mode) {
    const el = document.getElementById(elId);
    if (!el) return;
    watchWidth(el, (width) => {
      const W = Math.max(320, width);
      const stacked = W < 580;
      const gap = 16;
      const pW = stacked ? W : (W - gap) / 2;
      const pH = 198;
      const H = stacked ? pH * 2 + 12 : pH;
      const padL = 42, padR = 12, padT = 28, padB = 28;
      const plotW = pW - padL - padR;
      const plotH = pH - padT - padB;
      const tMax = 330;

      let b = "";
      [["nano", "Nano vLLM（323.8s，135 次抢占）", 0, 324], ["mini", "Mini SGLang（257.8s，0 次抢占）", 1, 258]].forEach(([k, title, idx, tMax]) => {
        const ox = stacked ? 0 : idx * (pW + gap);
        const oy = stacked ? idx * (pH + 12) : 0;
        const d = tsData[k];
        const xS = t => ox + padL + plotW * (t / tMax);

        b += text(ox + padL + plotW / 2, oy + 12, title, 11.5, ink, 650, "middle");
        [0, Math.round(tMax / 3), Math.round((tMax * 2) / 3), tMax].forEach(t => {
          b += text(xS(t), oy + padT + plotH + 14, `${t}s`, 9.5, quiet, 500, "middle");
        });

        if (mode === "queue") {
          const yMax = 400;
          const yS = v => oy + padT + plotH * (1 - v / yMax);
          [0, 100, 200, 300, 400].forEach(v => {
            b += lineEl(ox + padL, yS(v), ox + pW - padR, yS(v), line, 1, v === 0 ? "none" : "3 3");
            b += text(ox + padL - 5, yS(v), `${v}`, 9.5, quiet, 500, "end");
          });
          b += pathEl(d.pts.map((p, i) => `${i === 0 ? "M" : "L"}${xS(p[0]).toFixed(1)} ${yS(p[1]).toFixed(1)}`).join(" "), warnC, 1.8);
          b += pathEl(d.pts.map((p, i) => `${i === 0 ? "M" : "L"}${xS(p[0]).toFixed(1)} ${yS(p[2]).toFixed(1)}`).join(" "), nanoC, 1.8);
          d.preempts.forEach(t => {
            b += lineEl(xS(t), oy + padT + plotH - 9, xS(t), oy + padT + plotH, errC, 1.2, "none", 0.75);
          });
        } else {
          const yMax = 16;
          const yS = v => oy + padT + plotH * (1 - v / yMax);
          [0, 4, 8, 12, 16].forEach(v => {
            b += lineEl(ox + padL, yS(v), ox + pW - padR, yS(v), line, 1, v === 0 ? "none" : "3 3");
            b += text(ox + padL - 5, yS(v), `${v}K`, 9.5, quiet, 500, "end");
          });
          // Three independent polylines from 0: Active, Evictable, Reserved
          b += pathEl(d.pts.map((p, i) => `${i === 0 ? "M" : "L"}${xS(p[0]).toFixed(1)} ${yS(p[3]).toFixed(1)}`).join(" "), nanoC, 1.8);
          b += pathEl(d.pts.map((p, i) => `${i === 0 ? "M" : "L"}${xS(p[0]).toFixed(1)} ${yS(p[4]).toFixed(1)}`).join(" "), miniC, 1.8);
          b += pathEl(d.pts.map((p, i) => `${i === 0 ? "M" : "L"}${xS(p[0]).toFixed(1)} ${yS(p[5]).toFixed(1)}`).join(" "), warnC, 1.8);
        }
      });

      const title = mode === "queue"
        ? "高负载时序诊断（Bailian 2.5×）：队列长度与抢占事件"
        : "高负载时序诊断（Bailian 2.5×）：KV Cache 构成拆分（总容量 16K）";
      const leg = mode === "queue"
        ? [[warnC, "Waiting 队列长度", "bar"], [nanoC, "Running 并发数", "bar"], [errC, "抢占事件刻度（底轴）", "bar"]]
        : [[nanoC, "Active KV (使用中)", "bar"], [miniC, "Evictable KV (可驱逐缓存)", "bar"], [warnC, "Reserved KV (逻辑预留)", "bar"]];

      el.innerHTML = `<div class="nv-title">${title}</div>` + legendHtml(leg) + svg(W, H, b);
    });
  }

  // =========================================================================
  // 5. Step 5: TTFT - ITL Max Pareto Frontier (Separate figures)
  // =========================================================================
  function mountPareto(elId, s) {
    const el = document.getElementById(elId);
    if (!el) return;
    watchWidth(el, (width) => {
      const W = Math.max(320, width);
      const padL = 52, padR = 40, padT = 28, padB = 38;
      const H = 255;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;
      const [xMin, xMax] = s.xDomain;
      const xS = v => padL + plotW * ((v - xMin) / (xMax - xMin));
      const yS = v => padT + plotH * (1 - v / s.yMax);

      let b = "";
      niceTicks(s.yMax, 4).forEach(t => {
        if (t > s.yMax) return;
        const y = yS(t);
        b += lineEl(padL, y, W - padR, y, line, 1, t === 0 ? "none" : "3 3");
        b += text(padL - 7, y, `${t}`, 10.5, quiet, 500, "end");
      });
      for (let i = 0; i <= 4; i++) {
        const xv = xMin + (xMax - xMin) * (i / 4);
        const x = xS(xv);
        b += lineEl(x, padT, x, padT + plotH, line, 1, "3 3", 0.5);
        b += text(x, padT + plotH + 15, `${(xv / 1000).toFixed(1)}s`, 10, quiet, 500, "middle");
      }
      b += text(2, padT - 14, "ITL Max (ms)", 10.5, quiet, 600, "start");
      b += text(padL + plotW / 2, H - 6, "TTFT P99（越靠左下越优）", 10.5, quiet, 500, "middle");

      // Pass 1: draw all polylines and circles first so they never cover labels
      [[s.nano, nanoC], [s.mini, miniC]].forEach(([pts, col]) => {
        b += pathEl(pts.map((p, i) => `${i === 0 ? "M" : "L"}${xS(p.x).toFixed(1)} ${yS(p.y).toFixed(1)}`).join(" "), col, 2.2);
        pts.forEach(p => {
          b += circle(xS(p.x), yS(p.y), 4.5, col);
        });
      });

      // Pass 2: draw all labels on top with background halo for crisp readability
      const halo = 'style="paint-order:stroke;stroke:var(--bg);stroke-width:3.5px;stroke-linejoin:round"';
      [[s.nano, nanoC], [s.mini, miniC]].forEach(([pts, col]) => {
        pts.forEach(p => {
          const cx = xS(p.x), cy = yS(p.y);
          const [dx, dy, anchor] = p.pos || [9, 0, "start"];
          b += text(cx + dx, cy + dy, `N=${p.n}`, 10, col, 700, anchor, halo);
        });
      });

      el.innerHTML = `<div class="nv-title">${s.title}</div>`
        + legendHtml([[nanoC, s.nanoLbl || "Nano vLLM", "dot"], [miniC, s.miniLbl || "Mini SGLang", "dot"]])
        + svg(W, H, b);
    });
  }

  // =========================================================================
  // 6. Step 6: Qwen3-8B Spot Checks (Separate figures)
  // =========================================================================
  function mountBarCompare(elId, t) {
    const el = document.getElementById(elId);
    if (!el) return;
    watchWidth(el, (width) => {
      const W = Math.max(320, width);
      const padL = 48, padR = 16, padT = 26, padB = 46;
      const H = 238;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;
      const ticks = niceTicks(t.yMax, 4);
      const yMax = ticks[ticks.length - 1];
      const yS = v => padT + plotH * (1 - v / yMax);

      let b = "";
      ticks.forEach(tk => {
        const y = yS(tk);
        b += lineEl(padL, y, W - padR, y, line, 1, tk === 0 ? "none" : "3 3");
        b += text(padL - 7, y, fmtNum(tk), 10.5, quiet, 500, "end");
      });
      b += text(padL - 7, padT - 13, t.yLbl, 10.5, quiet, 600, "end");

      const grpW = plotW / t.groups.length;
      const barW = Math.min(34, grpW * 0.32);

      t.groups.forEach((g, i) => {
        const cx = padL + (i + 0.5) * grpW;
        b += rect(cx - barW - 2, yS(g.n), barW, plotH * (g.n / yMax), nanoC, 3);
        b += text(cx - barW / 2 - 2, yS(g.n) - 9, fmtNum(g.n), 10, nanoC, 700, "middle");
        b += rect(cx + 2, yS(g.m), barW, plotH * (g.m / yMax), miniC, 3);
        b += text(cx + barW / 2 + 2, yS(g.m) - 9, fmtNum(g.m), 10, miniC, 700, "middle");
        b += text(cx, padT + plotH + 15, g.lbl, 11, ink, 600, "middle");
        b += text(cx, padT + plotH + 31, g.sub, 9.5, quiet, 500, "middle");
      });

      el.innerHTML = `<div class="nv-title">${t.title}</div>`
        + legendHtml([[nanoC, "Nano vLLM (FA2)", "bar"], [miniC, "Mini SGLang (FlashInfer)", "bar"]])
        + svg(W, H, b);
    });
  }

  // Mount all figures directly
  mountKernelChart("cmp-step1-prefill", {
    title: "Prefill 单步 P50 耗时（BS = 1）与 Nano / Mini 比值",
    rMax: 1.5,
    splitLbl: false,
    items: [
      { lbl: "L = 512", nano: 31.72, mini: 28.54, ratio: 1.11 },
      { lbl: "L = 2048", nano: 125.32, mini: 116.90, ratio: 1.07 },
      { lbl: "L = 4096", nano: 293.79, mini: 262.42, ratio: 1.12 },
    ],
  });
  mountKernelChart("cmp-step1-decode", {
    title: "Decode 单步 P50 耗时（BS × Context）与 Nano / Mini 比值",
    rMax: 3.0,
    splitLbl: true,
    items: [
      { lbl: "BS1·512", nano: 13.61, mini: 5.53, ratio: 2.46 },
      { lbl: "BS1·2K", nano: 13.90, mini: 6.86, ratio: 2.03 },
      { lbl: "BS1·8K", nano: 13.98, mini: 8.66, ratio: 1.61 },
      { lbl: "BS32·512", nano: 15.40, mini: 14.26, ratio: 1.08 },
      { lbl: "BS32·2K", nano: 31.13, mini: 32.86, ratio: 0.95 },
      { lbl: "BS32·8K", nano: 104.61, mini: 100.58, ratio: 1.04 },
      { lbl: "BS128·512", nano: 42.08, mini: 23.60, ratio: 1.78 },
      { lbl: "BS128·2K", nano: 103.32, mini: 68.04, ratio: 1.52 },
      { lbl: "BS128·8K", nano: 398.53, mini: 190.49, ratio: 2.09 },
    ],
  });

  mountStep2();

  mountBurstChart("cmp-step3-size", {
    title: "按突发规模扫描（同时到达 0 / 1 / 2 / 4 条 8K Prompt）",
    groups: [
      { lbl: "0 (无突发)", nMax: 145.1, mMax: 19.2, nP99: 19.4, mP99: 8.4, steps: "1步" },
      { lbl: "1 × 8K", nMax: 808.0, mMax: 718.0, nP99: 19.8, mP99: 10.5, steps: "2步" },
      { lbl: "2 × 8K", nMax: 1590.6, mMax: 1421.0, nP99: 18.6, mP99: 14.2, steps: "4步" },
      { lbl: "4 × 8K", nMax: 1492.3, mMax: 1532.7, nP99: 19.7, mP99: 15.4, steps: "4步" },
    ],
  });
  mountBurstChart("cmp-step3-rate", {
    title: "按到达速率扫描（固定 4 条 8K Prompt，0.5 / 1.0 / 2.0 / ∞ req/s）",
    groups: [
      { lbl: "0.5 req/s", nMax: 737.3, mMax: 783.9, nP99: 31.8, mP99: 13.4, steps: "2步" },
      { lbl: "1.0 req/s", nMax: 805.8, mMax: 804.3, nP99: 31.2, mP99: 15.4, steps: "2步" },
      { lbl: "2.0 req/s", nMax: 1609.2, mMax: 1494.6, nP99: 18.4, mP99: 15.4, steps: "4步" },
      { lbl: "∞ (同时)", nMax: 1492.3, mMax: 1532.7, nP99: 19.7, mP99: 15.4, steps: "4步" },
    ],
  });

  mountStep4Dual("cmp-step4-bailian-latency", "bailian", "latency");
  mountStep4Dual("cmp-step4-bailian-capacity", "bailian", "capacity");
  mountStep4Dual("cmp-step4-mooncake-latency", "mooncake", "latency");
  mountStep4Dual("cmp-step4-mooncake-capacity", "mooncake", "capacity");
  mountStep4TS("cmp-step4-timeseries-queue", "queue");
  mountStep4TS("cmp-step4-timeseries-kv", "kv");

  mountPareto("cmp-step5-b4096", {
    title: "突发负载（budget = 4096，单波 4 块 Prefill）：TTFT – ITL Max 前沿",
    nano: [
      { n: "∞", x: 4286, y: 1678, pos: [10, -8, "start"] },
      { n: "8", x: 4279, y: 1629, pos: [10, 7, "start"] },
      { n: "4", x: 4246, y: 1618, pos: [-10, 10, "end"] },
      { n: "2", x: 4207, y: 814, pos: [10, 0, "start"] },
      { n: "1", x: 4311, y: 533, pos: [10, 0, "start"] },
    ],
    mini: [
      { n: "∞", x: 4160, y: 1650, pos: [10, -10, "start"] },
      { n: "8", x: 4120, y: 1650, pos: [0, 15, "middle"] },
      { n: "4", x: 4050, y: 1659, pos: [-10, -8, "end"] },
      { n: "2", x: 4012, y: 819, pos: [-10, 0, "end"] },
      { n: "1", x: 3990, y: 506, pos: [-10, 0, "end"] },
    ],
    xDomain: [3900, 4420], yMax: 1920,
  });
  mountPareto("cmp-step5-b2048", {
    title: "细粒度突发负载（budget = 2048，单波 8 块 Prefill）：TTFT – ITL Max 前沿",
    nano: [
      { n: "∞", x: 4259, y: 1655, pos: [0, 16, "middle"] },
      { n: "8", x: 4566, y: 1755, pos: [10, -4, "start"] },
      { n: "4", x: 4491, y: 883, pos: [10, 0, "start"] },
      { n: "2", x: 4650, y: 558, pos: [10, 0, "start"] },
      { n: "1", x: 4758, y: 314, pos: [10, 0, "start"] },
    ],
    mini: [
      { n: "∞", x: 4255, y: 1701, pos: [-10, -2, "end"] },
      { n: "8", x: 4304, y: 1739, pos: [10, -10, "start"] },
      { n: "4", x: 4289, y: 879, pos: [-10, 0, "end"] },
      { n: "2", x: 4277, y: 535, pos: [-10, 0, "end"] },
      { n: "1", x: 4361, y: 310, pos: [-10, 0, "end"] },
    ],
    xDomain: [4140, 4900], yMax: 1950,
  });
  mountPareto("cmp-step5-bailian", {
    title: "真实轨迹饱和拐点（Bailian 200 reqs @ 0.55×）：TTFT – ITL Max 前沿",
    nanoLbl: "Nano vLLM（23～30 次抢占）",
    miniLbl: "Mini SGLang（0 次抢占）",
    nano: [
      { n: "∞", x: 11547, y: 2593, pos: [10, -6, "start"] },
      { n: "8", x: 9960, y: 2395, pos: [-10, -6, "end"] },
      { n: "4", x: 9625, y: 1615, pos: [-10, 4, "end"] },
      { n: "2", x: 15781, y: 1868, pos: [10, -4, "start"] },
      { n: "1", x: 14988, y: 2293, pos: [10, -8, "start"] },
    ],
    mini: [
      { n: "∞", x: 6456, y: 747, pos: [10, -6, "start"] },
      { n: "8", x: 5567, y: 744, pos: [-10, -10, "end"] },
      { n: "4", x: 5583, y: 720, pos: [-10, 10, "end"] },
      { n: "2", x: 5665, y: 492, pos: [10, 0, "start"] },
      { n: "1", x: 5530, y: 309, pos: [-10, 4, "end"] },
    ],
    xDomain: [4600, 17000], yMax: 2900,
  });

  mountBarCompare("cmp-step6-a", {
    title: "点检 A（准入反转）：Output 吞吐 (tok/s)，1× Mini 领先 → 8× Nano 反超",
    yLbl: "tok/s",
    yMax: 400,
    groups: [
      { lbl: "Tight·1×", n: 121.4, m: 235.3, sub: "0.52×" },
      { lbl: "Tight·4×", n: 121.1, m: 121.6, sub: "1.00×" },
      { lbl: "Tight·8×", n: 120.2, m: 89.4, sub: "1.35×" },
      { lbl: "Med·1×", n: 178.7, m: 353.6, sub: "0.51×" },
      { lbl: "Med·4×", n: 179.3, m: 211.4, sub: "0.85×" },
      { lbl: "Med·8×", n: 177.2, m: 166.1, sub: "1.07×" },
    ],
  });
  mountBarCompare("cmp-step6-b", {
    title: "点检 B（公平调度）：burst_4_sim 交互 ITL Max (ms)，N=1 压降 71%~73%",
    yLbl: "ms",
    yMax: 3200,
    groups: [
      { lbl: "N = ∞ (基线)", n: 2805.7, m: 2884.2, sub: "0%" },
      { lbl: "N = 2", n: 1507.1, m: 1466.3, sub: "-46% / -49%" },
      { lbl: "N = 1", n: 827.6, m: 773.2, sub: "-71% / -73%" },
    ],
  });
  mountBarCompare("cmp-step6-c", {
    title: "点检 C（Bailian 拐点）：持续吞吐 (req/s) 与 TPOT P99",
    yLbl: "req/s",
    yMax: 1.2,
    groups: [
      { lbl: "0.35× (0.98 QPS)", n: 0.51, m: 0.80, sub: "TPOT 73 / 33ms" },
      { lbl: "0.70× (1.97 QPS)", n: 0.52, m: 1.01, sub: "TPOT 72 / 37ms" },
    ],
  });

  // Reuse the site's #image-viewer modal so inline SVG charts support click-to-zoom.
  (function enableChartZoom() {
    const viewer = document.getElementById("image-viewer");
    if (!viewer || typeof viewer.showModal !== "function") return;
    const viewport = viewer.querySelector(".image-viewer-viewport");
    const sizeButton = viewer.querySelector(".image-viewer-size");
    if (!viewport) return;

    document.querySelectorAll('figure.nv-scheduler[id^="cmp-"]').forEach((fig) => {
      fig.style.cursor = "zoom-in";
      fig.title = "点击放大查看";
      fig.addEventListener("click", () => {
        const clone = fig.cloneNode(true);
        clone.removeAttribute("id");
        clone.removeAttribute("title");
        clone.style.cursor = "default";
        clone.style.width = "min(92vw, 1180px)";
        clone.style.maxWidth = "none";
        clone.style.margin = "auto";
        clone.style.padding = "1rem";
        viewport.replaceChildren(clone);
        if (sizeButton) sizeButton.setAttribute("aria-pressed", "false");
        viewer.showModal();
        viewport.scrollTo(0, 0);
      });
    });
  })();
})();
