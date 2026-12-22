// Selected steps from the same four-request nano-vllm replay, in execution order.
(function () {
  const frames = [
    // Step, event, waiting/running before and after the step, tokens by request.
    [1, "A、B 到达", "AB", "", "B", "A", { A: 2290 }],
    [2, "B 分块 Prefill", "B", "A", "B", "A", { B: 4096 }],
    [3, "B 进入 running", "B", "A", "", "AB", { B: 226 }],
    [4, "A、B 开始 Decode", "", "AB", "", "AB", { A: 1, B: 1 }],
    [6, "A、B 继续 Decode", "", "AB", "", "AB", { A: 1, B: 1 }],
    [7, "C、D 到达", "CD", "AB", "CD", "AB", { C: 4096 }],
    [8, "C 分块 Prefill", "CD", "AB", "CD", "AB", { C: 4096 }],
    [9, "C 分块 Prefill", "CD", "AB", "CD", "AB", { C: 4096 }],
    [10, "C、D 进入 running", "CD", "AB", "", "ABCD", { C: 744, D: 1500 }],
    [11, "四路 Decode", "", "ABCD", "", "ABCD", { A: 1, B: 1, C: 1, D: 1 }],
    [21, "A 的第 9 块写满", "", "ABCD", "", "ABCD", { A: 1, B: 1, C: 1, D: 1 }],
    [22, "D 被抢占", "", "ABCD", "D", "ABC", { A: 1, B: 1, C: 1 }],
    [23, "D 等待空闲块", "D", "ABC", "D", "ABC", { A: 1, B: 1, C: 1 }],
    [35, "C 取走 #81", "D", "ABC", "D", "ABC", { A: 1, B: 1, C: 1 }],
    [38, "B 取走 #80", "D", "ABC", "D", "ABC", { A: 1, B: 1, C: 1 }],
    [80, "C 完成", "D", "ABC", "D", "AB", { A: 1, B: 1, C: 1 }],
    [81, "D 重新 Prefill", "D", "AB", "", "ABD", { D: 744 }],
    [82, "D 恢复 Decode", "", "ABD", "", "ABD", { A: 1, B: 1, D: 1 }],
    [180, "B 完成", "", "ABD", "", "AD", { A: 1, B: 1, D: 1 }],
    [323, "A 完成", "", "AD", "", "D", { A: 1, D: 1 }],
    [422, "D 完成", "", "D", "", "", { D: 1 }],
  ].map(([step, event, waiting, running, nextWaiting, nextRunning, batch]) => ({
    step, event, waiting, running, nextWaiting, nextRunning, batch,
  }));

  // [Tokens cached before this batch, total context length].
  const prefill = {
    1: { A: [0, 2290] },
    2: { B: [512, 4834] },
    3: { B: [4608, 4834] },
    7: { C: [512, 13544] },
    8: { C: [4608, 13544] },
    9: { C: [8704, 13544] },
    10: { C: [12800, 13544], D: [512, 2012] },
    81: { D: [1280, 2024] },
  };

  const oldBlocks = [0, 1, 77, 78, 79, 80, 81, 82];
  const hashes = [
    "09223f92a4d83e02", "203dbad0034cb2f7", "a00b5af232e741af", "6d92a288a2a98a9e",
    "8a66f9a37d5efb62", "58221ed1a901ae23", "2a68e250c7cd1e15",
  ];
  const lookups = [
    { step: 23, free: 5, hits: 7, owners: { 7: "A" } },
    { step: 36, free: 4, hits: 6, owners: { 6: "C", 7: "A" } },
    { step: 39, free: 3, hits: 5, owners: { 5: "B", 6: "C", 7: "A" } },
    { step: 81, free: 55, hits: 5, owners: { 5: "B", 7: "A" }, slots: [0, 1, 77, 78, 79, 81, 76, 75] },
  ];

  const ink = "var(--text)";
  const quiet = "var(--nv-quiet)";
  const faint = "var(--nv-surface)";
  const track = "var(--nv-track)";
  const yes = "var(--nv-hit)";
  const no = "var(--nv-error)";
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const format = new Intl.NumberFormat("zh-CN").format;
  const color = id => `var(--${id})`;
  const tint = (paint, percent) => `color-mix(in srgb, ${paint} ${percent}%, var(--bg))`;

  function svg(width, height, body) {
    return `<svg viewBox="0 0 ${width} ${height}" aria-hidden="true">${body}</svg>`;
  }

  function box(x, y, width, height, fill, radius = 4) {
    return `<rect x="${x}" y="${y}" width="${width}" height="${height}" rx="${radius}" fill="${fill}"/>`;
  }

  function label(x, y, text, size = 12, fill = quiet, weight = 500, anchor = "middle") {
    return `<text x="${x}" y="${y}" font-size="${size}" fill="${fill}" font-weight="${weight}"
      text-anchor="${anchor}" dominant-baseline="central">${text}</text>`;
  }

  function path(d, stroke, width = 1.5, dash = "none") {
    return `<path d="${d}" stroke="${stroke}" stroke-width="${width}" fill="none"
      stroke-dasharray="${dash}" stroke-linecap="round" stroke-linejoin="round"/>`;
  }

  function circle(x, y, radius, fill) {
    return `<circle cx="${x}" cy="${y}" r="${radius}" fill="${fill}"/>`;
  }

  function request(x, y, id, radius = 12) {
    return circle(x, y, radius, tint(color(id), 43))
      + label(x, y, id, Math.max(11, radius), ink, 700);
  }

  // Resizing the article sidebar also changes the available drawing width.
  function watchWidth(element, render) {
    let width = 0;
    function resize() {
      const next = element.clientWidth;
      if (next && next !== width) {
        width = next;
        render(false);
      }
    }
    new ResizeObserver(resize).observe(element);
    resize();
  }

  // Timing in the model section is illustrative. The trace below uses actual replay steps.
  function cycle(width) {
    const small = width < 480;
    const span = Math.min(width, 710);
    const gap = Math.min(small ? 28 : 65, span * 0.078);
    const card = (span - 2 * gap) / 3;
    const mid = width / 2;
    const stride = card + gap;
    let body = "";
    const phases = [
      ["Schedule", small ? "选择请求" : "选请求、定计算量"],
      ["Model Run", "执行模型"],
      ["Postprocess", small ? "更新状态" : "更新状态、释放资源"],
    ];
    phases.forEach(([name, action], i) => {
      const x = mid + (i - 1) * stride;
      body += box(x - card / 2, 2, card, 64, faint, 9);
      body += label(x, 22, name, small ? 12 : 15, ink, 650);
      body += label(x, 46, action, small ? 11 : 13);
      if (i < 2) body += path(`M${x + card / 2 + 4} 34h${gap - 8}m-4 -4l4 4 -4 4`, quiet);
    });
    body += path(`M${mid + stride} 72v12q0 10 -10 10H${mid - stride + 10}q-10 0 -10 -10V72m-4 4l4-4 4 4`, quiet, 1.4);
    body += box(mid - 30, 82, 60, 24, "var(--bg)") + label(mid, 94, "下一轮", 12);
    return svg(width, 108, body);
  }

  function tokenProgress(width) {
    const small = width < 540;
    const span = Math.min(width - 8, 710);
    const mid = width / 2;
    const left = mid - span / 2;
    const unit = span / 12;
    const gap = small ? 2 : 4;
    const paint = color("B");
    let body = label(mid, 12, "num_tokens · 当前序列长度", 13, ink, 600);
    body += path(`M${left} 36v-6h${span}v6`, quiet, 1.2);
    for (let i = 0; i < 12; i++) {
      const fill = i < 4 ? tint(paint, 34) : i < 9 ? paint : track;
      body += box(left + i * unit + gap / 2, 43, unit - gap, 26, fill);
    }
    const parts = [
      [2, "已有 KV", "num_cached_tokens"],
      [6.5, "本轮计算", "num_scheduled_tokens"],
      [10.5, "留待后续", ""],
    ];
    for (const [at, title, field] of parts) {
      const x = left + at * unit;
      body += label(x, 87, title, 13, ink, 600);
      if (!small && field) body += label(x, 108, field, 12);
    }
    if (small) {
      body += box(left, 114, 13, 10, tint(paint, 34), 2)
        + label(left + 21, 119, "num_cached_tokens", 12, quiet, 500, "start");
      body += box(left, 136, 13, 10, paint, 2)
        + label(left + 21, 141, "num_scheduled_tokens", 12, quiet, 500, "start");
    }
    return svg(width, small ? 154 : 124, body);
  }

  // Read down the centre for the normal path. Self-loops keep the same status.
  function lifecycle(width, active) {
    const small = width < 480;
    const mid = width / 2;
    const span = Math.min(292, mid - 9);
    const half = Math.min(small ? 70 : 88, span * 0.405);
    const h = small ? 24 : 27;
    const left = mid - span;
    const right = mid + span;
    const size = small ? 12 : 14;
    const wait = 80, run = 236, done = 392;
    const purple = color("B"), blue = color("A"), orange = color("D");

    let body = "", motion = "";

    function edge(key, d, x, y, direction, paint) {
      const selected = key === active;
      const head = { down: "m-5 -6l5 6 5-6", right: "m-6 -5l6 5 -6 5", left: "m6 -5l-6 5 6 5" };
      body += path(d, paint, selected ? 4 : 2) + path(`M${x} ${y}${head[direction]}`, paint, 2.2);
      if (selected && !reducedMotion.matches) {
        motion = `<circle r="6" fill="${paint}" stroke="var(--bg)" stroke-width="2" opacity="0">
          <animateMotion dur="1.05s" path="${d}"/>
          <animate attributeName="opacity" dur="1.05s" values="0;1;1;0" keyTimes="0;0.08;0.92;1"/>
        </circle>`;
      }
    }

    function state(y, name, paint, icon) {
      const x = mid - (small ? 36 : 52);
      return box(mid - half, y - h, half * 2, h * 2, tint(paint, 14), 13)
        + circle(x, y, small ? 12 : 15, tint(paint, 32))
        + `<g transform="translate(${x},${y})">${icon}</g>`
        + label(mid + (small ? 14 : 19), y, name, small ? 13 : 16, ink, 700);
    }

    body += label(mid, 11, "新请求", size, ink, 600);
    edge("arrival", `M${mid} 27V${wait - h - 7}`, mid, wait - h - 7, "down", quiet);
    for (const [key, y, title, paint] of [
      ["chunk", wait, "Prefill 未完成", purple], ["decode", run, "Decode", blue],
    ]) {
      const start = mid - half + (small ? 13 : 24);
      const stop = mid - half - 7;
      const cx = (left + start) / 2;
      const loop = `M${start} ${y + h + 7}V${y + 65}q0 20 -20 20H${left + 20}q-20 0 -20 -20V${y + 20}q0 -20 20 -20H${stop}`;
      edge(key, loop, stop, y, "right", paint);
      body += label(cx, y + 59, title, size, ink, 550);
      const unit = Math.min(16, (start - left - 25) / 5);
      for (let i = 0; i < 5; i++) {
        const x = cx + (i - 2) * unit;
        if (key === "chunk") body += box(x - unit / 2 + 1, y + 29, unit - 2, 11, i < 3 ? paint : track, 2);
        else body += circle(x, y + 35, Math.min(4.8, unit / 3), i === 4 ? paint : tint(paint, 38));
      }
    }
    for (const [key, from, to, title, paint] of [
      ["ready", wait, run, "Prefill 完成", purple], ["end", run, done, "EOS 或达到输出上限", yes],
    ]) {
      const stop = to - h - 7;
      edge(key, `M${mid} ${from + h + 7}V${stop}`, mid, stop, "down", paint);
      body += label(mid + 12, from + 100, title, size, ink, 550, "start");
    }

    const port = mid + half + 7;
    const back = `M${port} ${run}H${right - 22}q22 0 22 -22V${wait + 22}q0 -22 -22 -22H${port}`;
    edge("preempt", back, port, wait, "left", orange);
    const side = mid + span * 0.64;
    body += path(`M${right - 5} 159l5-6 5 6`, orange, 2.4);
    body += label(side, 136, "抢占", size + 1, "var(--nv-hash)", 650);
    body += label(side, 157, "KV 块不足", small ? 11 : 13);
    body += state(wait, "WAITING", purple,
      `<circle r="7.5" stroke="${ink}" fill="none" stroke-width="1.5"/>` + path("M0 -4V0l3 2", ink, 1.6));
    body += state(run, "RUNNING", blue, `<path d="M-4 -7L7 0 -4 7Z" fill="${ink}"/>`);
    body += state(done, "FINISHED", color("C"), path("M-6 0l4 4 8-9", ink, 2.2));
    return svg(width, 424, body + motion);
  }

  function initLifecycle(root) {
    const route = [
      ["arrival", "新请求进入 waiting"],
      ["chunk", "Prefill 尚未算完，留在 waiting"],
      ["ready", "完成 Prefill，进入 running"],
      ["decode", "Decode 生成一个 token"],
      ["preempt", "被抢占，回到 waiting 队首"],
      ["ready", "补算缺失的 KV，回到 running"],
      ["decode", "继续 Decode"],
      ["end", "达到停止条件，释放 KV 块"],
    ];
    root.innerHTML = `
      <div data-states role="img" aria-label="新请求进入 WAITING。分块 Prefill 未完成时保持 WAITING，完成后进入 RUNNING。Decode 可重复执行，被抢占则回到 WAITING。满足 EOS 或输出长度限制后进入 FINISHED。"></div>
      <div class="nv-controls">
        <button type="button" data-play>播放示例</button>
        <span class="nv-hint" role="status"></span>
      </div>`;
    const board = root.querySelector("[data-states]");
    const play = root.querySelector("button");
    const status = root.querySelector("[role=status]");
    let index = -1;
    let timer, deadline, remaining;

    function render() {
      board.innerHTML = lifecycle(board.clientWidth, route[index]?.[0]);
      if (index >= 0 && !timer && remaining > 0) board.querySelector("svg").pauseAnimations();
    }

    function scheduleNext(delay) {
      deadline = performance.now() + delay;
      timer = setTimeout(advance, delay);
    }

    function advance() {
      index++;
      remaining = 0;
      render();
      status.textContent = route[index][1];
      if (index < route.length - 1) scheduleNext(1700);
      else {
        timer = null;
        play.textContent = "重新播放";
      }
    }

    play.addEventListener("click", () => {
      if (timer) {
        clearTimeout(timer);
        timer = null;
        remaining = Math.max(1, deadline - performance.now());
        board.querySelector("svg").pauseAnimations();
        play.textContent = "继续播放";
      } else {
        play.textContent = "暂停";
        if (remaining > 0) {
          board.querySelector("svg").unpauseAnimations();
          scheduleNext(remaining);
        } else {
          index = -1;
          advance();
        }
      }
    });
    watchWidth(root, render);
  }

  function phase(frame, id) {
    if (frame.running.includes(id) && frame.nextWaiting.includes(id)) return "抢占";
    if (frame.batch[id]) {
      if (!frame.nextRunning.includes(id) && !frame.nextWaiting.includes(id)) return "完成";
      return prefill[frame.step] ? "Prefill" : "Decode";
    }
    if (frame.waiting.includes(id)) return "排队";
    if (frame.running.includes(id)) return "暂停";
    return "";
  }

  function symbol(id, state, x, y, unit) {
    const paint = color(id);
    const radius = Math.min(5.3, unit * 0.3);
    switch (state) {
      case "Prefill": return box(x - unit * 0.38, y - 6, unit * 0.76, 12, paint, 3);
      case "Decode": return circle(x, y, radius, paint);
      case "排队": return `<circle cx="${x}" cy="${y}" r="${radius}" stroke="${paint}" stroke-width="1.8" fill="none"/>`;
      case "暂停": return box(x - 4, y - 5, 2.7, 10, paint, 1) + box(x + 1.3, y - 5, 2.7, 10, paint, 1);
      case "完成": return path(`M${x - 4} ${y}l3 3 6-7`, paint, 2);
      case "抢占": return path(`M${x} ${y + 6}v-12m-4 4l4-4 4 4m-8 8h8`, paint, 2);
    }
  }

  function timeline(width, selected) {
    const compact = width < 575;
    const left = compact ? 25 : 38;
    const unit = (width - left - 3) / frames.length;
    const xAt = index => left + (index + 0.5) * unit;
    const yAt = index => 38 + index * 25;
    const ids = ["A", "B", "C", "D"];
    const ticks = compact ? [1, 7, 11, 22, 80, 422] : [1, 3, 7, 10, 21, 22, 23, 35, 38, 80, 81, 82, 180, 323, 422];
    const positions = [xAt(selected)];
    let body = box(left, 24, width - left - 2, 105, faint, 8);
    body += box(xAt(selected) - unit * 0.46, 0, unit * 0.92, 129, track, Math.min(7, unit / 3));
    ids.forEach((id, index) => {
      body += request(left * 0.44, yAt(index), id, 10);
    });
    frames.forEach((frame, index) => {
      const x = xAt(index);
      const active = index === selected;
      const space = frame.step >= 100 ? 23 : 17;
      if (active || (ticks.includes(frame.step) && positions.every(p => Math.abs(p - x) > space))) {
        body += label(Math.min(width - 12, x), 11, frame.step, 11, active ? ink : quiet, active ? 750 : 450);
        positions.push(x);
      }
      ids.forEach((id, row) => {
        const state = phase(frame, id);
        if (!state) return;
        const count = frame.batch[id];
        const hint = count ? ` · ${format(count)} token` : "";
        body += `<g><title>第 ${frame.step} 步 · ${id} · ${state}${hint}</title>${symbol(id, state, x, yAt(row), unit)}</g>`;
      });
    });
    return svg(width, 130, body);
  }

  function queues(width, frame, animate) {
    const small = width < 480;
    const left = small ? 75 : Math.min(136, width * 0.2);
    const right = width - (small ? 22 : 54);
    const radius = small ? 11.5 : 13;
    const start = left + radius + 7;
    const end = right - radius - 8;
    const span = end - start;
    const ids = [...frame.waiting, ...frame.running];
    const isDone = id => phase(frame, id) === "完成";
    const finished = ids.some(isDone);
    function position(id, waiting, running) {
      if (waiting.includes(id)) return 43 + waiting.indexOf(id) * 32;
      return 124 + running.indexOf(id) * 32;
    }

    let body = box(0, 24, width, 71, faint, 10) + box(0, 105, width, 135, faint, 10);
    body += label(left, 10, "调度前") + label(right - (small ? 5 : 0), 10, "本轮结束");
    body += label(5, 59, "waiting", small ? 11 : 13, quiet, 550, "start");
    body += label(5, 172, "running", small ? 11 : 13, quiet, 550, "start");
    if (finished) body += label(5, 265, "finished", small ? 11 : 13, quiet, 550, "start");
    for (const x of [left, right]) {
      for (const y of [43, 75, 124, 156, 188, 220]) {
        body += circle(x, y, radius, track);
      }
    }

    // Draw the preempted sequence last so it stays visible at crossings.
    const layer = id => phase(frame, id) === "抢占" ? 2 : Number(Boolean(frame.batch[id]));
    let motion = "";
    for (const id of ids.sort((a, b) => layer(a) - layer(b))) {
      const from = position(id, frame.waiting, frame.running);
      const to = isDone(id) ? 265 : position(id, frame.nextWaiting, frame.nextRunning);
      const moves = from !== to;
      const active = moves || frame.batch[id];
      const paint = active ? color(id) : tint(color(id), 56);
      const stroke = moves ? 5 : active ? 3.2 : 1.7;
      const bend = frame.step === 10 ? (id === "C" ? 0.65 : 0.35) : 0.5;
      const control = start + span * bend;
      const route = moves
        ? `M${start} ${from} C${control + span * 0.07} ${from} ${control - span * 0.07} ${to} ${end} ${to}`
        : `M${start} ${from}H${end}`;
      body += path(route, "var(--bg)", stroke + 4);
      body += path(route, paint, stroke, active ? "none" : "4 6");
      body += path(`M${end - 8} ${to - 5}l8 5 -8 5`, paint, 2.4);
      body += request(left, from, id, radius);
      body += request(right, to, id, radius);
      if (isDone(id)) body += label(right - radius - 21, to - 12, "✓", 15, yes, 750);
      if (animate && active && !reducedMotion.matches) {
        motion += `<circle r="${moves ? 6 : 4.5}" fill="${paint}" stroke="var(--bg)" stroke-width="2" opacity="0">
          <animateMotion dur="1.05s" path="${route}"/>
          <animate attributeName="opacity" dur="1.05s" values="0;1;1;0" keyTimes="0;0.09;0.91;1"/>
        </circle>`;
      }
    }
    return svg(width, finished ? 281 : 241, body + motion);
  }

  function batch(frame) {
    const progress = prefill[frame.step];
    const members = Object.entries(frame.batch).map(([id, count]) => {
      const avatar = `<span class="nv-id" style="--request:${color(id)}">${id}</span>`;
      if (!progress) return `<span class="nv-member">${avatar} × ${count}</span>`;
      const [cached, total] = progress[id];
      const completed = cached + count;
      return `<div class="nv-chunk" style="--request:${color(id)}">
        ${avatar}
        <div class="nv-track" aria-hidden="true">
          <span class="nv-cached" style="width:${cached * 100 / total}%"></span>
          <span class="nv-compute" style="width:${count * 100 / total}%"></span>
        </div>
        <span>${format(completed)} / ${format(total)}</span>
        <div class="nv-key nv-counts">
          <span><i class="nv-cached"></i>已缓存 ${format(cached)}</span>
          <span><i class="nv-compute"></i>本轮 ${format(count)}</span>
          <span><i class="nv-left"></i>剩余 ${format(total - completed)}</span>
        </div>
      </div>`;
    }).join("");
    return progress
      ? `<strong>Prefill</strong><div class="nv-chunks">${members}</div>`
      : `<strong>Decode</strong>${members}<span class="nv-hint">token</span>`;
  }

  function initReplay(root) {
    root.innerHTML = `
      <div class="nv-title" data-caption aria-live="polite"></div>
      <div data-timeline role="img" aria-label="四个请求在各关键步的状态"></div>
      <div class="nv-key">
        <span><i class="nv-bar"></i>Prefill</span><span><i class="nv-dot"></i>Decode</span>
        <span><i class="nv-ring"></i>排队</span><span><i class="nv-pause"></i>暂停</span>
        <span><i>↥</i>抢占</span><span><i>✓</i>完成</span>
      </div>
      <div class="nv-controls">
        <button type="button" data-play>播放</button>
        <button type="button" data-back aria-label="上一个关键步">‹</button>
        <button type="button" data-next aria-label="下一个关键步">›</button>
        <label class="nv-scrub"><span data-step></span>
          <input type="range" min="0" max="${frames.length - 1}" step="1" aria-label="关键调度步">
        </label>
      </div>
      <div data-queues role="img"></div>
      <div class="nv-batch"></div>`;
    const play = root.querySelector("[data-play]");
    const prev = root.querySelector("[data-back]");
    const next = root.querySelector("[data-next]");
    const slider = root.querySelector("input");
    const board = root.querySelector("[data-queues]");
    const caption = root.querySelector("[data-caption]");
    let selected = 0;
    let timer;

    function render(animate) {
      const frame = frames[selected];
      const width = root.clientWidth;
      caption.textContent = `第 ${frame.step} 步 · ${frame.event}`;
      slider.value = selected;
      slider.setAttribute("aria-valuetext", caption.textContent);
      prev.disabled = selected === 0;
      next.disabled = selected === frames.length - 1;
      root.querySelector("[data-step]").textContent = `关键步 ${frame.step}`;
      root.querySelector("[data-timeline]").innerHTML = timeline(width, selected);
      board.innerHTML = queues(width, frame, animate);
      const describe = (wait, run) => `waiting ${wait || "空"}，running ${run || "空"}`;
      board.setAttribute("aria-label", `调度前 ${describe(frame.waiting, frame.running)}。本轮结束 ${describe(frame.nextWaiting, frame.nextRunning)}。`);
      root.querySelector(".nv-batch").innerHTML = batch(frame);
    }

    function stop() {
      clearInterval(timer);
      timer = null;
      play.textContent = "播放";
      caption.setAttribute("aria-live", "polite");
    }

    function seek(index) {
      stop();
      selected = index;
      render(true);
    }

    play.addEventListener("click", () => {
      if (timer) return stop();
      if (next.disabled) selected = 0;
      play.textContent = "暂停";
      caption.setAttribute("aria-live", "off");
      render(true);
      timer = setInterval(() => {
        selected++;
        if (selected === frames.length - 1) stop();
        render(true);
      }, 1750);
    });
    slider.addEventListener("input", () => seek(slider.valueAsNumber));
    prev.addEventListener("click", () => seek(selected - 1));
    next.addEventListener("click", () => seek(selected + 1));
    watchWidth(root, render);
  }

  // End of step 2. The block tables already cover the full prompts.
  function structure(width) {
    const small = width < 470;
    const size = small ? 12 : 14;
    const mid = width / 2;
    const span = Math.min(width, 710);
    const arm = span / 4;
    const cell = Math.min(39, (span / 2 - 14) / 5);
    const group = span / 3;
    const shared = tint(yes, 21);
    let body = label(mid, 15, "Scheduler", 16, ink, 650);
    body += path(`M${mid} 31v9`, quiet);

    // Each queue holds a Sequence. Its table indexes both shared and private blocks.
    for (const [id, queue, side, first, last] of [
      ["A", "running", -1, 2, 8], ["B", "waiting", 1, 9, 25],
    ]) {
      const x = mid + side * arm;
      const paint = color(id);
      const own = tint(paint, 26);
      body += path(`M${mid} 40H${x - side * 8}q${side * 8} 0 ${side * 8} 8v22m-4 -4l4 4 4-4`, quiet);
      body += label(x - side * 9, 55, queue, size, quiet, 500, side < 0 ? "start" : "end");
      body += request(x - 36, 94, id, 13) + label(x + 14, 94, "Sequence", 14, ink, 650);
      body += label(x, 122, "block_table", size);
      [0, 1, first, "…", last].forEach((value, i) => {
        const cx = x + (i - 2) * cell;
        body += box(cx - cell / 2 + 1, 136, cell - 2, 28, i < 2 ? shared : own);
        body += label(cx, 150, value, size, ink, 600);
      });
      // Both branches point to the same pair of physical blocks in the middle.
      for (const dst of [mid + side * group, mid + side * Math.min(21, group / 5)]) {
        body += path(`M${x} 173C${x} 199 ${dst} 186 ${dst} 213m-4 -4l4 4 4-4`, paint, 1.8);
      }
    }

    const pool = mid - span / 2;
    body += box(pool, 223, span, 155, faint, 10);
    const tile = Math.min(49, (group - 12) / 3);
    for (const [side, ids, fill, title] of [
      [-1, [2, "…", 8], tint(color("A"), 35), "A 独占 7 块"],
      [0, [0, 1], shared, "共享 2 块"],
      [1, [9, "…", 25], tint(color("B"), 35), "B 独占 17 块"],
    ]) {
      const x = mid + side * group;
      body += label(x, 244, title, size, ink, 600);
      ids.forEach((id, i) => {
        const cx = x + (i - (ids.length - 1) / 2) * tile;
        if (id !== "…") body += box(cx - tile / 2 + 1, 261, tile - 2, 34, fill, 4);
        body += label(cx, 278, id === "…" ? id : "#" + id, small ? 11 : 14, ink, 650);
      });
      body += label(x, 313, "ref_count = " + (side ? 1 : 2), small ? 11 : 13);
    }
    body += path(`M${pool + 14} 333h${span - 28}`, track, 1);
    body += label(pool + 14, 356, "BlockManager", size, ink, 650, "start");
    body += label(pool + span - 14, 356, "已用 26 / 83 个 Block", size, quiet, 500, "end");
    return svg(width, 380, body);
  }

  function blockHandoff(width) {
    const small = width < 495;
    const left = small ? 47 : 88;
    const right = small ? 31 : 64;
    const gap = small ? 5 : 12;
    const unit = (width - left - right - gap) / oldBlocks.length;
    const slot = Math.min(unit - (small ? 3 : 6), 88);
    const x = i => left + unit * (i + 0.5) + (i >= 2 ? gap : 0);
    const header = small ? 73 : 77;
    const height = small ? 38 : 46;
    const y = row => header + height / 2 + 18 + (height + 32) * row;
    const textSize = small ? 11 : 13;
    const topLeft = small ? 23 : 38;
    const blockWidth = (width - (small ? 66 : 120) - topLeft) / 10;
    const counter = width - right / 2;
    let body = request(small ? 10 : 14, 21, "A", small ? 9 : 12);
    for (let i = 0; i < 9; i++) {
      body += box(topLeft + i * blockWidth + 1.5, 12, blockWidth - 3, 18, color("A"), 3);
    }
    const newSlot = topLeft + blockWidth * 9 + 1.5;
    body += `<rect x="${newSlot}" y="12" width="${blockWidth - 3}" height="18" rx="3"
      stroke="var(--A)" stroke-width="1.4" stroke-dasharray="3 2" fill="${tint(color("A"), 9)}"/>`;
    body += label(newSlot + (blockWidth - 3) / 2, 21, "+", 14, ink, 600);
    body += label(width - 2, 21, small ? "2,305" : "2,305 token", textSize, ink, 550, "end");

    function brace(first, last, title) {
      const start = x(first) - slot / 2;
      const end = x(last) + slot / 2;
      return label((start + end) / 2, 53, title, textSize, ink, 600)
        + path(`M${start} 69v-4H${end}v4`, track);
    }
    body += brace(0, 1, "共享") + brace(2, 7, "D 独占");
    body += label(counter, header + 4, "空闲", textSize);
    oldBlocks.forEach((address, i) => {
      body += label(x(i), header + 4, "#" + address, textSize);
    });

    function block(i, row) {
      const cx = x(i);
      const cy = y(row);
      const sx = cx - slot / 2;
      const sy = cy - height / 2;
      let owners = row === 0 ? "D" : "";
      if (i < 2) owners = row === 0 ? "ABCD" : "ABC";
      if (row === 2 && i === 7) owners = "A";
      const hint = owners ? `${owners} · 引用 ${owners.length}` : "空闲";
      const fill = owners.length === 1 ? tint(color(owners), 48) : faint;
      let tile = box(sx, sy, slot, height, fill);
      if (!owners) {
        const inset = small ? 3 : 6;
        tile += `<rect x="${sx + inset}" y="${sy + inset}" width="${slot - 2 * inset}"
          height="${height - 2 * inset}" fill="none" stroke="${track}" stroke-dasharray="3 3" rx="2"/>`;
      } else if (owners.length === 1) {
        tile += label(cx, cy, owners, small ? 13 : 15, ink, 700);
      } else if (slot >= 37) {
        [...owners].forEach((id, k) => {
          const offset = Math.min(11, slot / 4);
          tile += request(cx + (k % 2 ? offset : -offset), cy + (k < 2 ? -10 : 10), id, 9);
        });
      } else {
        tile += label(cx, cy - 6, owners.length, 13, ink, 650);
        const stripe = (slot - 3) / 4;
        [...owners].forEach((id, k) => {
          tile += box(sx + 2 + k * stripe, cy + 4, stripe - 1, 8, color(id), 1);
        });
      }
      return `<g><title>#${oldBlocks[i]} · ${hint}</title>${tile}</g>`;
    }

    const free = [0, 6, 5];
    ["抢占前", "释放 D", "分给 A"].forEach((title, row) => {
      let cells = label(1, y(row), title, textSize, ink, 550, "start");
      cells += label(counter, y(row), free[row], small ? 16 : 21, ink, 650);
      for (let i = 0; i < oldBlocks.length; i++) {
        if (row > 0) {
          const moved = row === 1 || i === 7;
          const arrow = moved ? "m-4 -4l4 4 4-4" : "";
          const paint = row === 1 ? color("D") : color("A");
          cells += path(`M${x(i)} ${y(row) - height / 2 - 26}v20${arrow}`, moved ? paint : track);
        }
        cells += block(i, row);
      }
      body += `<g data-stage="${row}">${cells}</g>`;
    });
    return svg(width, y(2) + height / 2 + 16, body);
  }

  function initHandoff(root) {
    root.innerHTML = `
      <div role="img" aria-label="A 用满 9 块。D 释放 6 个独占块，A 取走 82 号块，剩余 5 个空闲块。"></div>
      <div class="nv-controls">
        <button type="button">重放抢占</button>
        <span class="nv-hint">每块 256 token</span>
      </div>`;
    const diagram = root.querySelector('[role="img"]');
    watchWidth(root, () => {
      diagram.innerHTML = blockHandoff(root.clientWidth);
    });
    root.querySelector("button").addEventListener("click", () => {
      diagram.querySelectorAll("[data-stage]").forEach((stage, i) => {
        if (i === 0) return;
        stage.getAnimations().forEach(animation => animation.cancel());
        stage.animate([
          { opacity: 0.07, transform: reducedMotion.matches ? "none" : "translateY(-9px)" },
          { opacity: 1, transform: "none" },
        ], {
          duration: reducedMotion.matches ? 1 : 460,
          delay: 350 + (i - 1) * 980,
          easing: "ease-out",
          fill: "backwards",
        });
      });
    });
  }

  // Each cell of the 8 × 8 pattern represents one bit of the prefix hash.
  function fingerprint(index, x, y, size, fill) {
    const bits = [...hashes[index]].map(digit => parseInt(digit, 16).toString(2).padStart(4, "0")).join("");
    const pixel = size / 8;
    let pixels = "";
    for (let i = 0; i < bits.length; i++) {
      if (bits[i] === "0") continue;
      const px = x - size / 2 + (i % 8) * pixel;
      const py = y - size / 2 + Math.floor(i / 8) * pixel;
      pixels += `M${px} ${py}h${pixel}v${pixel}h-${pixel}Z`;
    }
    return `<path d="${pixels}" shape-rendering="crispEdges" fill="${fill}"/>`;
  }

  function prefixDiagram(width, lookup) {
    const { hits, free, slots, owners } = lookup;
    const compact = width < 510;
    const font = compact ? 11 : 13;
    const left = compact ? 35 : 70;
    const unit = (width - left - 1) / oldBlocks.length;
    const x = i => left + unit * (i + 0.5);
    const side = Math.min(46, Math.floor(unit * 0.76));
    const size = 8 * Math.max(2, Math.floor((side - 6) / 8));
    const hashY = 22 + side / 2;
    const checkY = hashY + side / 2 + 16;
    const cacheY = hashY + side + 32;
    const addressY = cacheY + side / 2 + 13;
    const groupY = addressY + 21;
    const poolY = groupY + 46;
    const endY = poolY + 43;
    let body = label(2, hashY, "D", 15, ink, 700, "start")
      + label(2, cacheY, "旧块", font, ink, 600, "start");

    oldBlocks.forEach((address, i) => {
      const cx = x(i);
      const last = i === hashes.length;
      const tip = last ? "末块，232 / 256 token，跳过哈希匹配" : `逻辑块 ${i} · xxh64 ${hashes[i]}`;
      body += `<g><title>${tip}</title>` + label(cx, 9, last ? "末块" : i, 11);
      body += box(cx - side / 2, hashY - side / 2, side, side, tint(color("D"), 13), 5);
      if (last) {
        const tail = side - 8;
        const filled = tail * 232 / 256;
        body += box(cx - tail / 2, hashY - tail / 2, tail, tail, faint, 2);
        body += box(cx - tail / 2, hashY + tail / 2 - filled, tail, filled, tint(color("D"), 45), 2);
      } else {
        body += fingerprint(i, cx, hashY, size, "var(--nv-hash)");
      }
      body += "</g>";
      if (i < hashes.length - 1) {
        const length = Math.max(3, (unit - side) * 0.65);
        const mid = cx + unit / 2;
        const tip = Math.min(3, length * 0.38);
        body += path(`M${mid - length / 2} ${hashY}h${length}m-${tip} -${tip}l${tip} ${tip} -${tip} ${tip}`, quiet, 1.2);
      }

      const hit = i < hits;
      const miss = !last && i === hits;
      const state = hit ? "命中" : miss ? "未命中，停止扫描" : "未扫描";
      body += `<g data-probe><title>逻辑块 ${i} · ${state}</title>`;
      if (hit) {
        body += path(`M${cx - 5} ${checkY}l3.5 3.5 7-8`, yes, 2.3);
      } else if (miss) {
        body += path(`M${cx - 4} ${checkY - 4}l8 8m-8 0l8 -8`, no, 2.5);
      } else {
        body += label(cx, checkY, "–", 16);
      }
      const fill = hit ? tint(color("C"), 14) : miss ? tint(no, 10) : faint;
      body += box(cx - side / 2, cacheY - side / 2, side, side, fill, 5);
      if (hit) {
        body += fingerprint(i, cx, cacheY, size, yes);
      } else if (owners[i]) {
        body += request(cx, cacheY, owners[i], Math.min(13, side * 0.4));
      } else {
        body += label(cx, cacheY, "–", 13);
      }
      body += label(cx, addressY, "#" + address, 11) + "</g>";
    });

    function brace(first, last, title) {
      const start = x(first) - unit * 0.44;
      const end = x(last) + unit * 0.44;
      return path(`M${start} ${groupY - 9}v6H${end}v-6`, track)
        + label((start + end) / 2, groupY + 9, title, font, ink, 550);
    }

    // Only the two shared blocks are already in use. Cached free blocks also consume capacity.
    body += brace(0, 1, compact ? "共享 2" : "在用 · 共享 2 块") + brace(2, 7, "需 6 个空闲块");
    body += label(2, poolY + 1, "空闲 " + free, font, ink, 600, "start");
    for (let i = 0; i < 6; i++) {
      const cx = x(i + 2);
      const cellWidth = Math.min(54, unit * 0.78);
      if (i < free) {
        body += box(cx - cellWidth / 2, poolY - 10, cellWidth, 20, tint(color("C"), 52));
      } else {
        body += `<rect x="${cx - cellWidth / 2}" y="${poolY - 10}" width="${cellWidth}"
          height="20" rx="4" stroke="${no}" stroke-dasharray="3 3" fill="${tint(no, 6)}"/>`;
        body += label(cx, poolY, "×", 16, no, 650);
      }
    }
    body += label(1, endY, hits + " 块命中", font, ink, 600, "start");
    if (slots) {
      body += label(width - 2, endY, "✓  D 进入 Prefill", font, yes, 650, "end");
      body += label(2, endY + 31, "分配", font, ink, 600, "start");
      slots.forEach((address, i) => {
        const fill = i < hits ? color("C") : color("D");
        body += box(x(i) - unit * 0.46, endY + 19, unit * 0.92, 24, tint(fill, 40));
        body += label(x(i), endY + 31, "#" + address, compact ? 11 : 12, ink, 550);
      });
      body += label((x(0) + x(hits - 1)) / 2, endY + 58, "复用 1,280", font, ink, 550);
      body += label((x(hits) + x(7)) / 2, endY + 58, "Prefill 744", font, ink, 550);
    } else {
      body += label(width - 2, endY, `缺 ${6 - free} 块 · D 排队`, font, no, 650, "end");
    }
    return svg(width, endY + (slots ? 78 : 25), body);
  }

  function initPrefix(root) {
    const buttons = lookups.map(({ step }) => `<button type="button">第 ${step} 步</button>`);
    root.innerHTML = `
      <div class="nv-controls" role="group" aria-label="查看匹配过程">${buttons.join("")}</div>
      <div data-diagram role="img" aria-live="polite"></div>
      <div class="nv-key">
        <span><i class="nv-yes">✓</i> 命中</span>
        <span><i class="nv-no">×</i> 停止</span>
        <span>– 未查</span>
      </div>`;
    const diagram = root.querySelector("[data-diagram]");
    const controls = root.querySelectorAll("button");
    let selected = 0;
    function render(animate) {
      const lookup = lookups[selected];
      const outcome = lookup.slots ? "复用 1,280 个 token，重新处理 744 个。" : "空间不足，继续排队。";
      controls.forEach((button, index) => button.setAttribute("aria-pressed", index === selected));
      diagram.innerHTML = prefixDiagram(root.clientWidth, lookup);
      diagram.setAttribute("aria-label", `第 ${lookup.step} 步，D 命中 ${lookup.hits} 块，需 6 个空闲块，当前有 ${lookup.free} 个。${outcome}`);
      if (animate && !reducedMotion.matches) {
        diagram.querySelectorAll("[data-probe]").forEach((group, i) => {
          group.animate([{ opacity: 0.16 }, { opacity: 1 }], {
            delay: Math.min(i, lookup.hits + 1) * 115, duration: 155, fill: "backwards",
          });
        });
      }
    }
    controls.forEach((button, index) => button.addEventListener("click", () => {
      selected = index;
      render(true);
    }));
    watchWidth(root, render);
  }

  // Section 1.5 uses the same replay, sampled after schedule() and before postprocess().
  const blockSize = 256;
  const consecutive = (start, n) => Array.from({ length: n }, (_, i) => start + i);
  const initialTables = {
    A: consecutive(0, 9),
    B: [0, 1, ...consecutive(9, 17)],
    C: [0, 1, ...consecutive(26, 51)],
    D: oldBlocks,
  };

  function forwardBatch(step) {
    const { batch } = frames.find(frame => frame.step === step);
    const decodeStarts = {
      4: [2290, 4834], 11: [2293, 4837, 13544, 2012],
      21: [2303, 4847, 13554, 2022], 22: [2304, 4848, 13555],
      82: [2363, 4907, 2024],
    };
    return Object.entries(batch).map(([id, count], index) => {
      const [start, total] = prefill[step]?.[id] || [decodeStarts[step][index]];
      const end = start + count;
      let blocks = initialTables[id];
      if (id === "A" && step >= 22) blocks = [...blocks, 82];
      if (id === "B" && step >= 38) blocks = [...blocks, 80];
      if (id === "D" && step >= 81) blocks = lookups.at(-1).slots;
      return { id, start, count, end, total: total ?? end, blocks };
    });
  }

  function locate(blocks, pos) {
    const logical = Math.floor(pos / blockSize);
    const physical = blocks[logical];
    const offset = pos % blockSize;
    return { logical, physical, offset, slot: physical * blockSize + offset };
  }

  function flowDot(d, paint, animate) {
    if (!animate || reducedMotion.matches) return "";
    return `<circle r="5" fill="${paint}" stroke="var(--bg)" stroke-width="2" opacity="0">
      <animateMotion dur="0.85s" path="${d}"/>
      <animate attributeName="opacity" dur="0.85s" values="0;1;1;0" keyTimes="0;0.06;0.94;1"/>
    </circle>`;
  }

  function addressDiagram(width, pos, animate) {
    const small = width < 480;
    const size = small ? 12 : 14;
    const blocks = initialTables.B;
    const { logical, physical, offset, slot } = locate(blocks, pos);
    const paint = color("B"), shared = color("A");
    const pad = 6;
    const unit = (width - 2 * pad) / blocks.length;
    const cell = (width - 2 * pad) / 26;
    const bx = i => pad + (i + 0.5) * unit;
    const px = i => pad + (i + 0.5) * cell;
    const dest = px(physical);
    const phase = pos < 512 ? "与 A 共享" : pos < 4608 ? "上轮已写入" : "本轮写入";
    let body = request(14, 14, "B", 11) + label(34, 14, "block_table", size, ink, 650, "start")
      + label(width - 3, 14, `逻辑块 ${logical} → #${physical}`, size, ink, 600, "end");

    // The same colour travels from a logical block to a row in the physical pool.
    blocks.forEach((id, i) => {
      const x = bx(i);
      const active = i === logical;
      const fill = i < 2 ? shared : paint;
      if (!small || active || (Math.abs(i - logical) * unit > 17 && i % 3 === 0)) {
        body += label(x, 47, i, 11, active ? ink : quiet, active ? 750 : 450);
      }
      body += box(x - unit / 2 + 0.65, 60, unit - 1.3, 25, tint(fill, active ? 58 : 19), 3);
      body += label(x, 72, id, small ? 11 : 13, ink, active ? 750 : 500);
      if (active) body += path(`M${x - unit * 0.35} 88h${unit * 0.7}`, ink, 2);
    });
    let routes = "", motion = "";
    for (const i of [...blocks.keys()].filter(i => i !== logical).concat(logical)) {
      const d = `M${bx(i)} 94C${bx(i)} 123 ${px(blocks[i])} 113 ${px(blocks[i])} 142`;
      const stroke = i < 2 ? shared : paint;
      routes += path(d, i === logical ? stroke : tint(stroke, 22), i === logical ? 3 : 1.2);
      if (i === logical) motion = flowDot(d, stroke, animate);
    }
    body += routes + motion + path(`M${dest - 3} 138l3 5 3-5`, logical < 2 ? shared : paint, 2);
    for (let i = 0; i < 26; i++) {
      const x = px(i), w = cell - (small ? 1.4 : 3);
      const fill = i < 9 ? shared : paint;
      body += box(x - w / 2, 149, w, 23, tint(fill, i === physical ? 95 : 40), 2);
      if (i < 2) body += box(x - w / 2, 161, w, 11, tint(paint, i === physical ? 95 : 40), 2);
      if (i === physical) body += path(`M${x - w / 2} 176h${w}`, ink, 2);
      if (cell >= 23 || i === physical || ([0, 2, 8, 9, 16, 25].includes(i) && Math.abs(i - physical) * cell > 18 && (i !== 8 || cell > 15))) {
        body += label(x, 189, i, 11, i === physical ? ink : quiet, i === physical ? 750 : 450);
      }
    }
    body += label(pad, 216, "物理块 #0 – #25", size, ink, 600, "start")
      + label(width - pad, 216, "另有 57 块空闲", size, quiet, 500, "end");
    if (!small) {
      body += request(width / 2 - 85, 216, "A", 10) + label(width / 2 - 50, 216, "独占 7")
        + request(width / 2 + 35, 216, "B", 10) + label(width / 2 + 73, 216, "独占 17");
    }
    const left = 32, span = width - left - 13;
    body += box(0, 238, width, 174, faint, 10)
      + label(12, 258, `#${physical} · ${phase}`, size, ink, 650, "start")
      + label(width - 12, 258, "偏移 " + offset, size, ink, 600, "end");
    const cursor = left + (offset + 0.5) * span / blockSize;
    for (const [name, y] of [["K", 292], ["V", 319]]) {
      body += label(16, y, name, 13, ink, 650) + box(left, y - 8, span, 16, track);
      const occupied = physical === 25 ? 226 : 256;
      body += box(left, y - 8, span * occupied / blockSize, 16, physical === 25 ? paint : tint(paint, 40));
      for (let i = 1; i < 16; i++) body += path(`M${left + i * span / 16} ${y - 8}v16`, faint, 1);
    }
    body += path(`M${cursor} 280v51`, ink, 2.2)
      + circle(cursor, 280, 3.6, ink)
      + label(left, 342, "0", 11, quiet, 500, "start")
      + label(left + span, 342, "255", 11, quiet, 500, "end")
      + label(width / 2, 357, `slot = ${physical} × 256 + ${offset} = ${format(slot)}`, size, ink, 650);
    // K and V share the address, but each index selects its own [H, D] slice.
    for (const [i, name] of ["K", "V"].entries()) {
      const x = width * (0.25 + 0.5 * i);
      body += label(x, 391, `${name}[${physical}, ${offset}]  ·  H × D`, small ? 12 : 13, quiet, 550);
    }
    body += path(`M${width / 2} 381v19`, track, 1);
    return { body: svg(width, 414, body),
      description: `B 的位置 ${pos}，逻辑块 ${logical} 对应物理块 ${physical}，${phase}，偏移 ${offset}，槽号 ${slot}。` };
  }

  function packedRows(step) {
    let q = 0, k = 0;
    return forwardBatch(step).map(seq => {
      const qStart = q, kStart = k;
      q += seq.count;
      k += seq.end;
      return { ...seq, qStart, kStart, q, k };
    });
  }

  function prefillDiagram(width, step) {
    const rows = packedRows(step);
    const total = rows.at(-1);
    const small = width < 485;
    const size = small ? 12 : 14;
    const left = 5, span = width - 2 * left;
    const gap = rows.length > 1 ? 14 : 0;
    const lane = (span - gap) / rows.length;
    const qX = i => left + span * i / total.q;
    const kX = i => left + span * i / total.k;
    let body = "";
    rows.forEach((row, i) => {
      const x = left + i * (lane + gap);
      const paint = color(row.id);
      const start = x + lane * row.start / row.total;
      const end = x + lane * row.end / row.total;
      const a = qX(row.qStart), b = qX(row.q);
      const wedge = `M${start} 66C${start} 97 ${a} 93 ${a} 126H${b}C${b} 93 ${end} 97 ${end} 66Z`;
      body += request(x + 11, 15, row.id, 11)
        + label(x + 29, 15, `[${row.start}, ${row.end})`, size, ink, 600, "start")
        + box(x, 40, lane, 24, track)
        + box(x, 40, start - x, 24, tint(paint, 32))
        + box(start, 40, end - start, 24, paint, 2)
        + `<path d="${wedge}" fill="${tint(paint, 18)}"/>`;
      body += '<g data-fill>' + box(a + 1, 127, b - a - 2, 32, tint(paint, 55), 5)
        + label((a + b) / 2, 143, row.id + " × " + format(row.count), size, ink, 650) + "</g>";
      const ka = kX(row.kStart), kb = kX(row.k);
      const cached = (kb - ka) * row.start / row.end;
      body += '<g data-fill>' + box(ka + 1, 222, kb - ka - 2, 24, tint(paint, 32))
        + box(ka + Math.max(1, cached), 222, kb - ka - Math.max(1, cached) - 1, 24, paint, 2) + "</g>";
      body += label(Math.min(width - 31, (ka + kb) / 2), 260, row.id + " · " + format(row.end), 12, ink, 550);
    });
    function cumulative(y, kind, title) {
      const values = [0, ...rows.map(row => row[kind])];
      return label(left, y, title, size, ink, 600, "start")
        + label(width - left, y, "[" + values.join(", ") + "]", size, ink, 550, "end");
    }
    body += cumulative(177, "q", small ? "Q · cu_seqlens_q" : "模型输入 Q · cu_seqlens_q");
    body += label(left, 208, "Attention 可见 KV（含已缓存前缀）", 12, quiet, 600, "start");
    body += cumulative(286, "k", small ? "KV · cu_seqlens_k" : "可见 KV · cu_seqlens_k")
      + '<g data-probe-line></g>';
    return {
      body: svg(width, 302, body),
      description: rows.map(r => `${r.id} 输入位置 ${r.start} 至 ${r.end - 1}，本轮 ${r.count} 个 token，KV 长度 ${r.end}。`).join("")
        + `Q 累计长度 ${total.q}，K 累计长度 ${total.k}。`,
    };
  }

  function prefillProbe(step, index, width, animate) {
    const rows = packedRows(step);
    const row = rows.find(r => index < r.q);
    const pos = row.start + index - row.qStart;
    const { physical, offset, slot } = locate(row.blocks, pos);
    const totals = rows.at(-1);
    const span = width - 10;
    const lane = rows.length === 1 ? span : (span - 14) / 2;
    const src = 5 + rows.indexOf(row) * (lane + 14) + lane * (pos + 0.5) / row.total;
    const q = 5 + span * (index + 0.5) / totals.q;
    const k = 5 + span * (row.kStart + pos + 0.5) / totals.k;
    const route = `M${src} 65C${src} 97 ${q} 93 ${q} 126`;
    const markers = path(route, color(row.id), 2)
      + path(`M${src} 37v29M${q} 125v7m0 22v7M${k} 219v30`, ink, 1.8)
      + circle(src, 37, 3.5, ink) + circle(q, 125, 3.5, ink) + circle(k, 219, 3.5, ink)
      + flowDot(route, color(row.id), animate);
    const values = [
      ["input_ids", `${row.id}[${pos}]`], ["positions", String(pos)],
      ["物理块 + 偏移", `#${physical} + ${offset}`], ["slot_mapping", String(slot)],
    ];
    return { markers, values };
  }

  function decodeDiagram(width, step, animate) {
    const rows = forwardBatch(step);
    const max = Math.max(...rows.map(r => r.blocks.length));
    const small = width < 520;
    const size = small ? 12 : 14;
    const xs = [0.20, 0.40, 0.59, 0.84].map(t => width * t);
    const headers = ["input_ids", "positions", "context_lens", "slot_mapping"];
    let body = "";
    if (!small) {
      body += label(24, 14, "请求", 12, quiet, 600);
      headers.forEach((text, i) => { body += label(xs[i], 14, text, 13, ink, 600); });
    }
    const pitch = small ? 84 : 57;
    rows.forEach(({ id, blocks, start, end }, i) => {
      const y = (small ? 4 : 32) + i * pitch;
      const paint = color(id);
      const { physical, offset, slot } = locate(blocks, start);
      const h = small ? 76 : 50;
      body += '<g data-fill>'
        + box(0, y, width, h, tint(paint, 8), 8)
        + box(0, y, 4, h, paint, 2);
      if (small) {
        body += request(22, y + 21, id, 11)
          + label(42, y + 21, `${id}[${start}]`, 13, ink, 700, "start")
          + label(width - 10, y + 21, `slot ${format(slot)}`, 13, ink, 700, "end")
          + label(14, y + 53, `pos ${format(start)} · len ${format(end)}`, 12, quiet, 500, "start")
          + label(width - 10, y + 53, `#${physical} × 256 + ${offset}`, 11, quiet, 500, "end");
      } else {
        body += request(24, y + 25, id, 12)
          + label(xs[0], y + 25, `${id}[${start}]`, size, ink, 650)
          + label(xs[1], y + 25, format(start), size, ink, 600)
          + label(xs[2], y + 25, format(end), size, ink, 600)
          + label(xs[3], y + 17, format(slot), size, ink, 700)
          + label(xs[3], y + 35, `#${physical} × 256 + ${offset}`, 11, quiet, 500);
      }
      body += "</g>";
    });

    const y0 = (small ? 22 : 50) + pitch * rows.length;
    const tableLeft = 34;
    const rightCol = small ? 42 : 52;
    const matW = width - tableLeft - rightCol;
    const lastW = Math.min(44, Math.max(32, matW / max));
    body += label(0, y0, `block_tables  [${rows.length} × ${max}]`, size, ink, 650, "start")
      + label(width - 2, y0, small ? "短行补 −1" : "短行右侧补 −1 对齐", 12, quiet, 500, "end");

    rows.forEach(({ id, blocks, start }, i) => {
      const y = y0 + 34 + i * 38;
      const paint = color(id);
      const { physical, offset } = locate(blocks, start);
      const padCount = max - blocks.length;
      const minCached = blocks.length > 1 ? 24 : 0;
      const validW = padCount === 0
        ? matW
        : Math.min(matW - 18, Math.max(lastW + minCached, matW * blocks.length / max));
      const cachedW = Math.max(0, validW - lastW);
      const padW = matW - validW;
      const preview = blocks.length <= 2
        ? blocks.slice(0, -1).map(b => "#" + b).join(", ")
        : cachedW >= 150
          ? `#${blocks[0]}, #${blocks[1]}, …, #${blocks[blocks.length - 2]}`
          : cachedW >= 78
            ? `#${blocks[0]} … #${blocks[blocks.length - 2]}`
            : "…";

      body += request(14, y, id, 11);
      body += '<g data-fill>';
      if (cachedW > 2) {
        body += `<g><title>${id} 已有 ${blocks.length - 1} 个历史 KV 块：${blocks.slice(0, -1).map(b => "#" + b).join(", ")}</title>`
          + box(tableLeft, y - 12, cachedW - 2, 24, tint(paint, 26), 4);
        if (cachedW >= 24) body += label(tableLeft + (cachedW - 2) / 2, y, preview, 11, ink, 500);
        body += "</g>";
      }
      body += `<g><title>${id} 末块 block_table[-1] = #${physical}，本轮写入偏移 ${offset}</title>`
        + box(tableLeft + cachedW, y - 12, lastW, 24, paint, 4)
        + label(tableLeft + cachedW + lastW / 2, y, "#" + physical, small ? 11 : 12, "var(--bg)", 700)
        + "</g>";
      if (padCount > 0 && padW > 4) {
        body += `<g><title>填充 ${padCount} 个 −1 以对齐到 ${max} 列</title>`
          + box(tableLeft + validW + 2, y - 12, padW - 2, 24, track, 4);
        if (padW >= 62) body += label(tableLeft + validW + 1 + padW / 2, y, `−1 × ${padCount}`, 11, quiet, 500);
        else if (padW >= 24) body += label(tableLeft + validW + 1 + padW / 2, y, "−1", 11, quiet, 500);
        body += "</g>";
      }
      body += "</g>";
      body += label(width - 2, y, `${blocks.length} 块`, small ? 11 : 12, quiet, 550, "end");
    });

    return { body: svg(width, y0 + 22 + rows.length * 38, body),
      description: rows.map(r => `${r.id} 位置 ${r.start}，上下文长度 ${r.end}，槽号 ${locate(r.blocks, r.start).slot}。`).join("")
        + `块表 ${rows.length} 行 ${max} 列，短行以 -1 填充。` };
  }

  // Causal attention for B's last Prefill chunk. Widen the new columns for readability.
  function maskDiagram(width, i) {
    const small = width < 470;
    const { start, count, blocks } = forwardBatch(3)[0];
    const position = start + i;
    const { slot } = locate(blocks, position);
    const left = small ? 44 : 66;
    const right = width - 8;
    const gap = 12;
    const top = 64, height = Math.min(226, width * 0.43);
    const split = left + (right - left) * 0.48;
    const x = split + gap;
    const edge = x + (right - x) * (i + 1) / count;
    const y = top + height * (i + 0.5) / count;
    const paint = color("B"), size = small ? 12 : 14;
    let body = label((split + left) / 2, 13, "已有 4,608", size, ink, 600)
      + label((right + x) / 2, 13, "本轮 226", size, ink, 600)
      + label((split + left) / 2, 36, "#0–1 · #9–24", 12)
      + label((right + x) / 2, 36, "#25", 12)
      + label(left / 2, top - 17, "Q", size, ink, 600);
    for (let j = 0; j < 18; j++) {
      const unit = (split - left) / 18;
      body += box(left + j * unit, top, unit - 1, height, tint(paint, 23), 1);
    }
    body += box(x, top, right - x, height, track, 1)
      + `<path d="M${x} ${top}l${(right - x) / count} 0L${right} ${top+height}H${x}Z" fill="${tint(paint, 45)}"/>`
      + path(`M${left} ${y}H${split}M${x} ${y}H${edge}`, paint, 3.5)
      + circle(edge, y, 4.8, ink)
      + label(left / 2, y, i, size, ink, 650);
    const bottom = top + height;
    body += label((split + left) / 2, bottom + 19, "0 – 4,607", 12)
      + label((right + x) / 2, bottom + 19, "4,608 – 4,833", 12)
      + box(0, bottom + 43, width, 64, faint, 9)
      + label(width / 2, bottom + 62, `B[${position}]  →  slot ${slot}`, size, quiet, 550)
      + label(width / 2, bottom + 87, `可见 KV   4,608 + ${i + 1} = ${format(position + 1)}`, size, ink, 650);
    return { body: svg(width, bottom + 110, body),
      description: `Query ${i}，位置 ${position}，写入槽号 ${slot}，可以访问 ${position+1} 个 KV 位置。` };
  }

  // Discrete key frames for scheduling steps, or continuous inspection of one token.
  function initInputs(id, steps, current, draw) {
    const root = document.getElementById(id);
    if (!root) return;
    const address = draw === addressDiagram;
    const mask = draw === maskDiagram;
    const packed = draw === prefillDiagram;
    const decode = draw === decodeDiagram;
    const inspect = address || mask;
    const stops = mask && reducedMotion.matches ? [0, 56, 112, 168, 225] : steps;
    const max = mask ? steps.at(-1) : prefill[3].B[1] - 1;
    const title = mask ? "Query" : "position";
    const names = mask ? [] : address ? ["共享末位", "独占起点", "本轮起点", "输入末位"] : steps.map(s => `第 ${s} 步`);
    const slider = (name, limit) => `<label class="nv-scrub"><span>${name} <span data-value></span></span>
      <input type="range" aria-label="${name}" min="0" max="${limit}" step="1"></label>`;
    const legend = packed
      ? `<div class="nv-key" style="--request:var(--C)">
          <span><i class="nv-swatch nv-cached"></i>已缓存 KV</span>
          <span><i class="nv-swatch nv-compute"></i>本轮计算 (Q / 新 KV)</span>
          <span><i class="nv-swatch nv-left"></i>留待后续</span>
        </div>`
      : decode
        ? `<div class="nv-key" style="--request:var(--A)">
            <span><i class="nv-swatch nv-cached"></i>历史 KV 块</span>
            <span><i class="nv-swatch nv-compute"></i>本轮写入末块 (block_table[-1])</span>
            <span><i class="nv-swatch nv-left"></i>−1 填充对齐</span>
          </div>`
        : mask
          ? `<div class="nv-key" style="--request:var(--B)">
              <span><i class="nv-swatch nv-cached"></i>已有前缀 KV</span>
              <span><i class="nv-swatch nv-compute"></i>本轮可见 KV</span>
              <span><i class="nv-swatch nv-left"></i>因果掩码遮挡</span>
            </div>`
          : "";
    root.innerHTML = `
      <div class="nv-controls">
        <button type="button" data-play>播放</button>
        ${names.map((s, i) => `<button type="button" data-index="${i}">${s}</button>`).join("")}
        ${inspect ? slider(title, max) : ""}
      </div>
      <div data-input-view role="img"></div>
      ${legend}
      ${packed ? `<div class="nv-controls">
        ${slider("输入下标", 0)}
        <button type="button" aria-label="上一个 token" data-shift="-1">‹</button>
        <button type="button" aria-label="下一个 token" data-shift="1">›</button>
      </div><div class="nv-values"></div>` : ""}`;
    const board = root.querySelector("[data-input-view]");
    const play = root.querySelector("[data-play]");
    const buttons = root.querySelectorAll("[data-index]");
    const range = root.querySelector("input");
    const output = root.querySelector("[data-value]");
    const shifts = root.querySelectorAll("[data-shift]");
    let timer = null;
    let next = 0;

    function probe(animate) {
      const index = range.valueAsNumber;
      output.textContent = index;
      const { markers, values } = prefillProbe(current, index, board.clientWidth, animate);
      board.querySelector("[data-probe-line]").innerHTML = markers;
      shifts[0].disabled = index === 0;
      shifts[1].disabled = index === Number(range.max);
      root.querySelector(".nv-values").innerHTML = values.map(([field, value]) =>
        `<div><span>${field}</span><strong>${value}</strong></div>`).join("");
      range.setAttribute("aria-valuetext", `下标 ${index}，` + values.map(pair => pair.join(" ")).join("，"));
    }
    function render(animate, reset = false) {
      const { body, description } = draw(board.clientWidth, current, animate);
      board.innerHTML = body;
      board.setAttribute("aria-label", description);
      if (animate && !reducedMotion.matches) {
        board.querySelectorAll("[data-fill]").forEach((el, i) => {
          el.animate([{ clipPath: "inset(0 100% 0 0)" }, { clipPath: "inset(0)" }],
            { duration: 420, delay: i * 90, fill: "backwards", easing: "ease-out" });
        });
      }
      buttons.forEach((button, i) => button.setAttribute("aria-pressed", steps[i] === current));
      if (inspect) {
        output.textContent = range.value = current;
        range.setAttribute("aria-valuetext", description);
      }
      if (packed) {
        range.max = packedRows(current).at(-1).q - 1;
        if (reset) range.value = current === 10 ? 743 : current === 81 ? 255 : 0;
        probe(animate);
      }
    }
    function stop(reset = true) {
      clearInterval(timer);
      timer = null;
      if (reset) next = 0;
      play.textContent = next ? "继续" : "播放";
    }
    buttons.forEach((button, i) => button.addEventListener("click", () => {
      stop();
      current = steps[i];
      render(true, true);
    }));
    shifts.forEach(button => button.addEventListener("click", () => {
      stop();
      range.valueAsNumber += Number(button.dataset.shift);
      probe(true);
    }));
    range?.addEventListener("input", () => {
      stop();
      if (packed) return probe(false);
      current = range.valueAsNumber;
      render(false);
    });
    play.addEventListener("click", () => {
      if (timer !== null) return stop(false);
      play.textContent = "暂停";
      function tick() {
        current = stops[next++];
        render(true, true);
        if (next === stops.length) stop();
      }
      timer = setInterval(tick, mask ? (reducedMotion.matches ? 1250 : 38) : 2100);
      tick();
    });
    let first = true;
    watchWidth(root, () => {
      render(false, first);
      first = false;
    });
  }

  initInputs("nv-slots", [511, 512, 4608, 4833], 4608, addressDiagram);
  initInputs("nv-pack", [1, 2, 3, 10, 81], 10, prefillDiagram);
  initInputs("nv-decode", [4, 11, 21, 22, 82], 11, decodeDiagram);
  initInputs("nv-mask", consecutive(0, 226), 112, maskDiagram);

  initReplay(document.getElementById("nv-paths"));
  initHandoff(document.getElementById("nv-handoff"));
  initPrefix(document.getElementById("nv-hashes"));
  const lifecycleFigure = document.getElementById("nv-lifecycle");
  if (lifecycleFigure) initLifecycle(lifecycleFigure);
  for (const [id, draw] of [["nv-cycle", cycle], ["nv-tokens", tokenProgress], ["nv-structure", structure]]) {
    const diagram = document.getElementById(id);
    if (diagram) watchWidth(diagram, () => {
      diagram.innerHTML = draw(diagram.clientWidth);
    });
  }
})();
