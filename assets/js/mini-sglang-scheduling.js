// Interactive visualizations for Mini SGLang (normal_loop) on the same A/B/C/D replay.
(function () {
  const frames = [
    // Step, event, pending/running before and after, batch tokens, diff note vs Nano vLLM.
    [1, "A、B 到达，同批填满预算", "AB", "", "B", "A", { A: 2290, B: 1806 }, "A 用掉 2,290 后，剩余 1,806 预算直接分给 B（ChunkedReq），单步满载 4,096"],
    [2, "B 完成 Prefill 并去重 512 槽", "B", "A", "", "AB", { B: 3028 }, "B 算完剩下 3,028 进入 running；插树时释放与 A 重复的 512 个槽位"],
    [3, "A、B 开始 Decode", "", "AB", "", "AB", { A: 1, B: 1 }, "pending_list 为空，A、B 进入 Decode 阶段"],
    [6, "A、B 继续 Decode", "", "AB", "", "AB", { A: 1, B: 1 }, "第 6 步结束时，A、B 已各完成 4 轮 Decode"],
    [7, "C、D 到达，C 分块 Prefill", "CD", "AB", "CD", "AB", { C: 4096 }, "C 命中共享 512，消耗全部 4,096 预算，A、B 暂停"],
    [8, "C 分块 Prefill", "CD", "AB", "CD", "AB", { C: 4096 }, "C 继续分块计算，A、B 暂停"],
    [9, "C 分块 Prefill", "CD", "AB", "CD", "AB", { C: 4096 }, "C 累计已算 12,800 token，剩余 744"],
    [10, "C 进入 running，D 被保守预留拦下", "CD", "AB", "D", "ABC", { C: 744 }, "D 需 1,854 + 已预留 1,294 > 可用 2,340，留在 pending_list"],
    [11, "三路 Decode，D 排队等待", "D", "ABC", "D", "ABC", { A: 1, B: 1, C: 1 }, "A、B、C 三路并行 Decode，D 空间不足继续等待"],
    [21, "三路 Decode，A 跨过 2,304", "D", "ABC", "D", "ABC", { A: 1, B: 1, C: 1 }, "仍有 1,563 个空闲槽，按 token 分配"],
    [22, "三路稳步 Decode", "D", "ABC", "D", "ABC", { A: 1, B: 1, C: 1 }, "A、B、C 稳定推进，D 继续排队等待"],
    [80, "C 完成，13,102 槽转可驱逐", "D", "ABC", "D", "AB", { A: 1, B: 1, C: 1 }, "C 独占分支解锁，evictable_size 增至 13,102"],
    [81, "驱逐 C 叶子节点，D 完成 Prefill", "D", "AB", "", "ABD", { D: 1500 }, "触发 evict() 回收 C 的独占分支，D 复用 512 并算完 1,500 进入 running"],
    [82, "A、B、D 三路 Decode", "", "ABD", "", "ABD", { A: 1, B: 1, D: 1 }, "A、B、D 三路并行 Decode"],
    [179, "B 完成", "", "ABD", "", "AD", { A: 1, B: 1, D: 1 }, "B 完成并解锁，独占 4,494 槽转入可驱逐缓存"],
    [322, "A 完成", "", "AD", "", "D", { A: 1, D: 1 }, "A 完成并解锁，独占 2,093 槽转入可驱逐缓存"],
    [434, "D 完成", "", "D", "", "", { D: 1 }, "全部请求完成，共 434 步"],
  ].map(([step, event, waiting, running, nextWaiting, nextRunning, batch, diff]) => ({
    step, event, waiting, running, nextWaiting, nextRunning, batch, diff,
  }));

  // [cached_len before this step, total prompt length].
  const prefill = {
    1: { A: [0, 2290], B: [0, 4834] },
    2: { B: [1806, 4834] },
    7: { C: [512, 13544] },
    8: { C: [4608, 13544] },
    9: { C: [8704, 13544] },
    10: { C: [12800, 13544] },
    81: { D: [512, 2012] },
  };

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

  // 1. Progress field mapping: Nano vLLM Sequence vs Mini SGLang Req.
  function progressCompare(width) {
    const small = width < 540;
    const pad = 6;
    const span = Math.min(width - 2 * pad, 710);
    const left = (width - span) / 2;
    const paint = color("B");
    const outPaint = color("C");
    const font = small ? 11 : 13;

    // 14 units total: 4 cached, 4 extend, 2 pending prompt, 4 output_len (remain_len)
    const u = span / 14;
    const seg = (start, count, y, h, fill, title) => {
      const x = left + start * u;
      const w = count * u - 3;
      return box(x, y, w, h, fill, 4)
        + label(x + w / 2, y + h / 2, title, small ? 10 : 12, ink, 600);
    };
    const braceTop = (start, count, y, text) => {
      const x1 = left + start * u;
      const x2 = left + (start + count) * u - 3;
      return path(`M${x1} ${y + 6}v-6H${x2}v6`, quiet, 1.2)
        + label((x1 + x2) / 2, y - 10, text, small ? 11 : 12, ink, 600);
    };

    let body = "";
    // Top row: Nano vLLM Sequence
    body += label(left, 14, "Nano vLLM · Sequence（仅追踪已生成与当前输入）", font, ink, 650, "start");
    body += braceTop(0, 10, 42, "num_tokens");
    body += seg(0, 4, 52, 26, tint(paint, 32), small ? "cached" : "num_cached_tokens");
    body += seg(4, 4, 52, 26, paint, small ? "scheduled" : "num_scheduled_tokens");
    body += seg(8, 2, 52, 26, track, small ? "后续" : "留待后续");
    // Dashed future output area
    const fx = left + 10 * u;
    const fw = 4 * u - 3;
    body += `<rect x="${fx}" y="52" width="${fw}" height="26" rx="4" fill="none" stroke="${track}" stroke-dasharray="4 3" stroke-width="1.3"/>`;
    body += label(fx + fw / 2, 65, small ? "未预留" : "未来输出（未预留）", small ? 10 : 11, quiet, 500);

    // Alignment guides
    for (const col of [4, 8]) {
      const gx = left + col * u - 1.5;
      body += path(`M${gx} 81v36`, track, 1.2, "3 3");
    }

    // Bottom row: Mini SGLang Req (one chunk or full prefill)
    const y2 = 152;
    body += label(left, 104, "Mini SGLang · Req（额外引入 max_device_len 预留未来输出）", font, ink, 650, "start");
    body += braceTop(0, 8, 136, "device_len");
    body += braceTop(8, 6, 136, "remain_len（含未来输出）");
    body += seg(0, 4, y2, 26, tint(paint, 32), "cached_len");
    body += seg(4, 4, y2, 26, paint, "extend_len");
    body += seg(8, 2, y2, 26, track, small ? "待分块" : "待分块输入");
    body += seg(10, 4, y2, 26, tint(outPaint, 32), small ? "output_len" : "output_len（预留）");

    // Bottom full brace: max_device_len
    const bx1 = left, bx2 = left + 14 * u - 3;
    body += path(`M${bx1} ${y2 + 32}v6H${bx2}v-6`, quiet, 1.2);
    body += label((bx1 + bx2) / 2, y2 + 51, "max_device_len = input_len + output_len", small ? 11 : 12, ink, 600);

    return svg(width, y2 + 66, body);
  }

  // 2. Main replay (same visual language as Nano vLLM #nv-paths).
  function phase(frame, id) {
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
    }
  }

  function timeline(width, selected) {
    const compact = width < 575;
    const left = compact ? 25 : 38;
    const unit = (width - left - 3) / frames.length;
    const xAt = index => left + (index + 0.5) * unit;
    const yAt = index => 38 + index * 25;
    const ids = ["A", "B", "C", "D"];
    const ticks = compact ? [1, 7, 10, 22, 80, 434] : [1, 2, 3, 7, 10, 11, 22, 80, 81, 82, 179, 322, 434];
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
    const left = small ? 84 : Math.min(148, width * 0.22);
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
    body += label(5, 59, small ? "pending" : "pending_list", small ? 11 : 12.5, quiet, 550, "start");
    body += label(5, 172, small ? "running" : "running_reqs", small ? 11 : 12.5, quiet, 550, "start");
    if (finished) body += label(5, 265, "finished", small ? 11 : 12.5, quiet, 550, "start");
    for (const x of [left, right]) {
      for (const y of [43, 75, 124, 156, 188, 220]) {
        body += circle(x, y, radius, track);
      }
    }

    const layer = id => Number(Boolean(frame.batch[id]));
    let motion = "";
    for (const id of ids.sort((a, b) => layer(a) - layer(b))) {
      const from = position(id, frame.waiting, frame.running);
      const to = isDone(id) ? 265 : position(id, frame.nextWaiting, frame.nextRunning);
      const moves = from !== to;
      const active = moves || frame.batch[id];
      const paint = active ? color(id) : tint(color(id), 56);
      const stroke = moves ? 5 : active ? 3.2 : 1.7;
      const control = start + span * 0.5;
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

  function batchView(frame) {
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
    if (!root) return;
    root.innerHTML = `
      <div class="nv-title" data-caption aria-live="polite"></div>
      <div data-timeline role="img" aria-label="四个请求在 Mini SGLang 各关键步的状态"></div>
      <div class="nv-key">
        <span><i class="nv-bar"></i>Prefill</span><span><i class="nv-dot"></i>Decode</span>
        <span><i class="nv-ring"></i>排队</span><span><i class="nv-pause"></i>暂停</span>
        <span><i>✓</i>完成</span>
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
      const describe = (wait, run) => `pending_list ${wait || "空"}，running_reqs ${run || "空"}`;
      board.setAttribute("aria-label", `调度前 ${describe(frame.waiting, frame.running)}。本轮结束 ${describe(frame.nextWaiting, frame.nextRunning)}。`);
      root.querySelector(".nv-batch").innerHTML = batchView(frame);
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

  // 3. Admission budget & KV capacity breakdown (Steps 10, 22, 80, 81).
  const admissionStates = [
    {
      step: 10,
      label: "第 10 步 · 拦截 D",
      total: 21248,
      protected: 18908, // A+B+C(前3块) + 8 decode
      evictable: 0,
      free: 2340,
      reserved: 1294, // A(311)+B(168)+C(744+71)
      estimated: 1854, // D extend(1500)+output(354)
      pass: false,
      note: "C 刚完成末块排入，D 的 estimated(1,854) + reserved(1,294) = 3,148 > available(2,340)，拒绝准入。",
    },
    {
      step: 22,
      label: "第 22 步 · 稳定推进",
      total: 21248,
      protected: 19685,
      evictable: 0,
      free: 1563,
      reserved: 516, // A+B+C 剩余 decode
      estimated: 1854,
      pass: false,
      note: "仍有 1,563 个空闲槽，A、B、C 稳定推进 Decode；但 516 + 1,854 = 2,370 > 1,563，D 继续排队。",
    },
    {
      step: 80,
      label: "第 80 步末 · C 解锁",
      total: 21248,
      protected: 6760, // A+B 树上保护 + 各自尾段 decode
      evictable: 13102, // C 独占分支
      free: 1386,
      reserved: 339, // A(241)+B(98)
      estimated: 1854,
      pass: true,
      note: "C 完成并解锁，13,102 个独占槽转入 evictable_size。available_size 骤增至 14,488，D 满足准入条件。",
    },
    {
      step: 81,
      label: "第 81 步 · 驱逐并准入 D",
      total: 21248,
      protected: 8260, // A+B+D
      evictable: 0,
      free: 12988,
      reserved: 339,
      estimated: 1854,
      pass: true,
      note: "D 需分配 1,500 槽而 free 仅 1,386，触发 evict() 摘除 C 的 13,102 槽叶子节点，分配后余 12,988 空闲槽。",
    },
  ];

  function admissionDiagram(width, state) {
    const small = width < 480;
    const pad = 6;
    const span = width - 2 * pad;
    const font = small ? 11 : 13;
    const avail = state.free + state.evictable;
    const need = state.reserved + state.estimated;

    const toW = v => Math.max(0, span * v / state.total);
    const pW = toW(state.protected);
    const eW = toW(state.evictable);
    const fW = Math.max(0, span - pW - eW);

    const evictFill = tint(color("C"), 20);
    const evictBox = (x, y, w, h) =>
      box(x, y, w, h, evictFill, 4)
      + `<rect x="${x + 0.75}" y="${y + 0.75}" width="${Math.max(0, w - 1.5)}" height="${h - 1.5}" rx="3.5" fill="none" stroke="${color("C")}" stroke-width="1.3" stroke-dasharray="4 3"/>`;

    let body = label(pad, 14, "全局 KV 槽分布（总容量 21,248）", font, ink, 650, "start");
    body += box(pad, 30, span, 28, track, 5);
    if (pW > 0) body += box(pad, 30, pW, 28, tint(color("A"), 52), 4);
    if (eW > 0) body += evictBox(pad + pW, 30, eW, 28);
    if (fW > 0) body += box(pad + pW + eW, 30, fW, 28, tint(color("C"), 55), 4);

    if (pW > 65) body += label(pad + pW / 2, 44, `占用 ${format(state.protected)}`, 11, ink, 600);
    if (eW > 75) body += label(pad + pW + eW / 2, 44, `可驱逐 ${format(state.evictable)}`, 11, ink, 600);
    if (fW > 60) body += label(pad + pW + eW + fW / 2, 44, `空闲 ${format(state.free)}`, 11, ink, 600);

    // Admission inequality bars
    const y0 = 86;
    const maxVal = Math.max(avail, need, 4000);

    body += label(pad, y0, "准入核算：available_size  vs  reserved_size + estimated_len(D)", font, ink, 650, "start");

    // Bar 1: available_size
    const b1 = y0 + 22;
    body += label(pad, b1 + 12, "可用", 12, quiet, 600, "start");
    const bx = pad + 42;
    const bSpan = span - 42;
    const bScale = v => bSpan * v / maxVal;
    const freeW = bScale(state.free);
    const evW = bScale(state.evictable);
    body += box(bx, b1, bSpan, 24, faint, 4);
    if (freeW > 0) body += box(bx, b1, freeW, 24, tint(color("C"), 55), 4);
    if (evW > 0) body += evictBox(bx + freeW, b1, evW, 24);
    body += label(bx + bSpan - 6, b1 + 12, `${format(avail)}`, 12, ink, 700, "end");

    // Bar 2: needed
    const b2 = b1 + 34;
    const resW = bScale(state.reserved);
    const estW = bScale(state.estimated);
    body += label(pad, b2 + 12, "需预留", 12, quiet, 600, "start");
    body += box(bx, b2, bSpan, 24, faint, 4);
    if (resW > 0) body += box(bx, b2, resW, 24, tint(color("B"), 46), 4);
    if (estW > 0) body += box(bx + resW, b2, estW, 24, tint(color("D"), 68), 4);
    if (resW > 62) body += label(bx + resW / 2, b2 + 12, `已预留`, 11, ink, 600);
    if (estW > 62) body += label(bx + resW + estW / 2, b2 + 12, `D 需求`, 11, ink, 600);
    body += label(bx + bSpan - 6, b2 + 12, `${format(state.reserved)} + ${format(state.estimated)} = ${format(need)}`, 12, state.pass ? yes : no, 700, "end");

    // Verdict
    const vy = b2 + 42;
    const verdict = state.pass
      ? (state.step === 81 ? "✓ 已通过并触发驱逐分配" : "✓ 满足准入（下步准入 D）")
      : `× 差 ${format(need - avail)} 槽 · 拦下 D`;
    body += label(pad, vy, `free ${format(state.free)} + evictable ${format(state.evictable)} = ${format(avail)}`, small ? 11 : 12, quiet, 500, "start");
    body += label(width - pad, vy, verdict, font, state.pass ? yes : no, 700, "end");

    return svg(width, vy + 22, body);
  }

  function initAdmission(root) {
    if (!root) return;
    const buttons = admissionStates.map((s, i) => `<button type="button" data-idx="${i}">${s.label}</button>`).join("");
    root.innerHTML = `
      <div class="nv-controls" role="group" aria-label="查看准入核算">${buttons}</div>
      <div data-diagram role="img" aria-live="polite"></div>
      <div class="nv-key">
        <span><i class="nv-swatch" style="background:${tint(color("A"), 52)}"></i>在用/保护</span>
        <span><i class="nv-swatch" style="background:${tint(color("C"), 55)}"></i>空闲槽</span>
        <span><i class="nv-swatch" style="background:${tint(color("C"), 20)};border:1px dashed ${color("C")}"></i>可驱逐缓存</span>
        <span><i class="nv-swatch" style="background:${tint(color("B"), 46)}"></i>已预留空间</span>
        <span><i class="nv-swatch" style="background:${tint(color("D"), 68)}"></i>D 预估需求</span>
      </div>`;
    const diagram = root.querySelector("[data-diagram]");
    const ctrls = root.querySelectorAll("button");
    let selected = 0;

    function render() {
      const state = admissionStates[selected];
      ctrls.forEach((b, i) => b.setAttribute("aria-pressed", i === selected));
      diagram.innerHTML = admissionDiagram(root.clientWidth, state);
      diagram.setAttribute("aria-label", state.note);
    }
    ctrls.forEach((b, i) => b.addEventListener("click", () => {
      selected = i;
      render();
    }));
    watchWidth(root, render);
  }

  // 4. Radix Prefix Tree evolution (Steps 1, 2, 10, 80, 81).
  const radixStates = [
    {
      step: 1,
      title: "第 1 步末",
      note: "A 完成 Prefill 并插入 Radix 树（2,290 槽，ref=1）。B 仍是 ChunkedReq，尚未入树。",
      shared: null,
      branches: [
        { id: "A", len: "2,290", ref: 1, evictable: false, ghost: false },
      ],
    },
    {
      step: 2,
      title: "第 2 步末",
      note: "B 完成 Prefill 入树：命中前 512 触发原节点分裂，共享前缀 ref=2；B 释放自己重复分配的 512 槽并重写 page_table。",
      shared: { len: "512", ref: 2 },
      branches: [
        { id: "A", len: "1,778", ref: 1, evictable: false, ghost: false },
        { id: "B", len: "4,322", ref: 1, evictable: false, ghost: false },
      ],
    },
    {
      step: 10,
      title: "第 10 步末",
      note: "C 复用共享 512 后挂入独占尾支（13,032 槽），共享前缀 ref 增至 3。",
      shared: { len: "512", ref: 3 },
      branches: [
        { id: "A", len: "1,778", ref: 1, evictable: false, ghost: false },
        { id: "B", len: "4,322", ref: 1, evictable: false, ghost: false },
        { id: "C", len: "13,032", ref: 1, evictable: false, ghost: false },
      ],
    },
    {
      step: 80,
      title: "第 80 步末",
      note: "C 完成并解锁：共享节点 ref 降为 2，C 的整条独占分支（含 Decode 新增共 13,102 槽）ref=0，进入可驱逐池。",
      shared: { len: "512", ref: 2 },
      branches: [
        { id: "A", len: "1,778", ref: 1, evictable: false, ghost: false },
        { id: "B", len: "4,322", ref: 1, evictable: false, ghost: false },
        { id: "C", len: "13,102", ref: 0, evictable: true, ghost: false },
      ],
    },
    {
      step: 81,
      title: "第 81 步末",
      note: "D 分配空间时触发 evict() 摘除 C 的叶子节点，回收 13,102 槽；D 复用共享 512 并挂入新分支（1,500 槽）。",
      shared: { len: "512", ref: 3 },
      branches: [
        { id: "A", len: "1,778", ref: 1, evictable: false, ghost: false },
        { id: "B", len: "4,322", ref: 1, evictable: false, ghost: false },
        { id: "D", len: "1,500", ref: 1, evictable: false, ghost: false },
      ],
    },
  ];

  function radixDiagram(width, state) {
    const small = width < 480;
    const mid = width / 2;
    const font = small ? 11 : 13;
    const rootY = 24;
    let body = "";

    // Root node
    body += box(mid - 58, rootY - 15, 116, 30, faint, 8);
    body += label(mid, rootY, "Root · ref=1", font, ink, 650);

    const branchY = state.shared ? 176 : 112;
    const parentY = state.shared ? 100 : rootY;

    if (state.shared) {
      body += path(`M${mid} ${rootY + 15}V${parentY - 22}`, quiet, 1.8);
      body += box(mid - 92, parentY - 22, 184, 44, tint(yes, 20), 8);
      body += `<rect x="${mid - 92}" y="${parentY - 22}" width="184" height="44" rx="8" fill="none" stroke="${yes}" stroke-width="1.5"/>`;
      body += label(mid, parentY - 6, `共享前缀 · ${state.shared.len} token`, font, ink, 650);
      body += label(mid, parentY + 11, `ref_count = ${state.shared.ref}（锁定）`, 11, quiet, 500);
    }

    const n = state.branches.length;
    const span = Math.min(width - 16, 680);
    const cardW = Math.min(185, (span - (n - 1) * 14) / n);
    const totalW = n * cardW + (n - 1) * 14;
    const startX = mid - totalW / 2;

    state.branches.forEach((b, i) => {
      const cx = startX + i * (cardW + 14) + cardW / 2;
      const paint = color(b.id);
      const topY = parentY + (state.shared ? 22 : 15);
      const d = `M${mid} ${topY}C${mid} ${(topY + branchY - 28) / 2} ${cx} ${(topY + branchY - 28) / 2} ${cx} ${branchY - 28}`;
      body += path(d, b.evictable ? no : paint, 1.8, b.evictable ? "5 4" : "none");

      const fill = b.evictable ? tint(no, 10) : tint(paint, 18);
      body += box(cx - cardW / 2, branchY - 28, cardW, 56, fill, 8);
      if (b.evictable) {
        body += `<rect x="${cx - cardW / 2}" y="${branchY - 28}" width="${cardW}" height="56" rx="8" fill="none" stroke="${no}" stroke-dasharray="5 3" stroke-width="1.5"/>`;
      } else {
        body += `<rect x="${cx - cardW / 2}" y="${branchY - 28}" width="${cardW}" height="56" rx="8" fill="none" stroke="${paint}" stroke-width="1.4"/>`;
      }
      body += request(cx - cardW / 2 + 20, branchY - 8, b.id, 11);
      body += label(cx + 12, branchY - 8, `${b.len} token`, small ? 11 : 12.5, ink, 650);
      body += label(cx, branchY + 14, b.evictable ? "ref = 0 · 可驱逐" : `ref = ${b.ref} · 锁定`, 11, b.evictable ? no : quiet, b.evictable ? 650 : 500);
    });

    return svg(width, branchY + 42, body);
  }

  function initRadix(root) {
    if (!root) return;
    const buttons = radixStates.map((s, i) => `<button type="button" data-idx="${i}">${s.title}</button>`).join("");
    root.innerHTML = `
      <div class="nv-controls" role="group" aria-label="查看 Radix 树变化">${buttons}</div>
      <div data-diagram role="img" aria-live="polite"></div>`;
    const diagram = root.querySelector("[data-diagram]");
    const ctrls = root.querySelectorAll("button");
    let selected = 1; // Default to Step 2 (split & dedup)

    function render() {
      const state = radixStates[selected];
      ctrls.forEach((b, i) => b.setAttribute("aria-pressed", i === selected));
      diagram.innerHTML = radixDiagram(root.clientWidth, state);
      diagram.setAttribute("aria-label", state.note);
    }
    ctrls.forEach((b, i) => b.addEventListener("click", () => {
      selected = i;
      render();
    }));
    watchWidth(root, render);
  }

  // 5. Unified 2D table indexing (Prefill Step 1 vs Decode Step 11).
  const inputStates = [
    {
      label: "第 1 步 · Prefill（A + B）",
      phase: "prefill",
      cuQ: "[0, 2290, 4096]",
      cuK: "[0, 2290, 4096]",
      rows: [
        { id: "A", tidx: 15, cached: 0, extend: 2290, dev: 2290, posText: "0 … 2,289", slotText: "0 … 2,289", writePos: "2,290", canWrite: true },
        { id: "B", tidx: 14, cached: 0, extend: 1806, dev: 1806, posText: "0 … 1,805", slotText: "2,290 … 4,095", writePos: "−1（分块）", canWrite: false },
      ],
    },
    {
      label: "第 11 步 · Decode（A + B + C）",
      phase: "decode",
      cuQ: "[0, 1, 2, 3]",
      cuK: "[0, 2295, 7134, 20679]",
      rows: [
        { id: "A", tidx: 15, cached: 2294, extend: 1, dev: 2295, posText: "2,294", slotText: "20,164", writePos: "2,295", canWrite: true },
        { id: "B", tidx: 14, cached: 4838, extend: 1, dev: 4839, posText: "4,838", slotText: "20,165", writePos: "4,839", canWrite: true },
        { id: "C", tidx: 13, cached: 13544, extend: 1, dev: 13545, posText: "13,544", slotText: "20,166", writePos: "13,545", canWrite: true },
      ],
    },
  ];

  function inputsDiagram(width, state) {
    const small = width < 520;
    const font = small ? 11 : 12.5;
    const pad = 4;
    const span = width - 2 * pad;
    const rowH = small ? 68 : 48;
    const gap = 8;
    const xs = [0.16, 0.37, 0.59, 0.84].map(t => pad + span * t);
    let body = "";

    if (!small) {
      body += label(pad + 22, 12, "请求", 12, quiet, 600);
      body += label(xs[0], 12, "table_idx", 12, ink, 600);
      body += label(xs[1], 12, "positions（算什么）", 12, ink, 600);
      body += label(xs[2], 12, "out_loc（写到哪）", 12, ink, 600);
      body += label(xs[3], 12, "write_mapping（采样写回）", 12, ink, 600);
    }

    const startY = small ? 6 : 28;
    state.rows.forEach((r, i) => {
      const y = startY + i * (rowH + gap);
      const paint = color(r.id);
      body += box(pad, y, span, rowH, tint(paint, 8), 8);
      body += box(pad, y, 4, rowH, paint, 2);
      if (small) {
        body += request(pad + 20, y + 20, r.id, 11)
          + label(pad + 38, y + 20, `row ${r.tidx} · pos [${r.posText}]`, 12, ink, 650, "start")
          + label(width - pad - 8, y + 20, `× ${format(r.extend)}`, 11, quiet, 600, "end")
          + label(pad + 14, y + 48, `out_loc: ${r.slotText}`, 11, quiet, 500, "start")
          + label(width - pad - 8, y + 48, `写回: ${r.writePos}`, 11, r.canWrite ? ink : quiet, 550, "end");
      } else {
        body += request(pad + 22, y + rowH / 2, r.id, 12)
          + label(xs[0], y + rowH / 2, `row ${r.tidx}`, font, ink, 650)
          + label(xs[1], y + 16, r.posText, font, ink, 650)
          + label(xs[1], y + 34, `extend_len = ${format(r.extend)}`, 11, quiet, 500)
          + label(xs[2], y + 16, r.slotText, font, ink, 650)
          + label(xs[2], y + 34, `page_table[${r.tidx}, pos]`, 11, quiet, 500)
          + label(xs[3], y + 16, r.canWrite ? `(${r.tidx}, ${r.writePos})` : r.writePos, font, r.canWrite ? ink : quiet, 600)
          + label(xs[3], y + 34, r.canWrite ? "写回 token_pool" : "ChunkedReq 不采样", 11, quiet, 500);
      }
    });

    // Bottom summary card: three tensor outputs
    const y0 = startY + state.rows.length * (rowH + gap) + 10;
    const cardH = small ? 86 : 58;
    body += box(pad, y0, span, cardH, faint, 8);
    if (small) {
      body += label(pad + 10, y0 + 18, "input_mapping = (table_idx, positions)", 11.5, ink, 650, "start")
        + label(pad + 10, y0 + 42, "→ token_pool[…] 得 input_ids · page_table[…] 得 out_loc", 11, quiet, 500, "start")
        + label(pad + 10, y0 + 66, `cu_seqlens_q ${state.cuQ} · cu_seqlens_k ${state.cuK}`, 11, ink, 550, "start");
    } else {
      const colW = span / 3;
      const cols = [
        ["算什么 · token_pool[input_mapping]", `cu_seqlens_q = ${state.cuQ}`],
        ["新 KV 写到哪 · page_table[input_mapping]", `out_loc 长度 = ${format(state.rows.reduce((s, r) => s + r.extend, 0))}`],
        ["历史 KV 从哪读 · attn_metadata", `cu_seqlens_k = ${state.cuK}`],
      ];
      cols.forEach(([title, val], i) => {
        const cx = pad + (i + 0.5) * colW;
        if (i > 0) body += path(`M${pad + i * colW} ${y0 + 10}v${cardH - 20}`, track, 1);
        body += label(cx, y0 + 20, title, 11.5, quiet, 600);
        body += label(cx, y0 + 40, val, 12, ink, 650);
      });
    }

    return svg(width, y0 + cardH + 6, body);
  }

  function initInputsDiagram(root) {
    if (!root) return;
    const buttons = inputStates.map((s, i) => `<button type="button" data-idx="${i}">${s.label}</button>`).join("");
    root.innerHTML = `
      <div class="nv-controls" role="group" aria-label="切换 Prefill 与 Decode 批次">${buttons}</div>
      <div data-diagram role="img" aria-live="polite"></div>`;
    const diagram = root.querySelector("[data-diagram]");
    const ctrls = root.querySelectorAll("button");
    let selected = 0;

    function render() {
      const state = inputStates[selected];
      ctrls.forEach((b, i) => b.setAttribute("aria-pressed", i === selected));
      diagram.innerHTML = inputsDiagram(root.clientWidth, state);
      diagram.setAttribute("aria-label", `${state.label}，cu_seqlens_q ${state.cuQ}，cu_seqlens_k ${state.cuK}`);
    }
    ctrls.forEach((b, i) => b.addEventListener("click", () => {
      selected = i;
      render();
    }));
    watchWidth(root, render);
  }

  const progEl = document.getElementById("ms-progress");
  if (progEl) watchWidth(progEl, () => {
    progEl.innerHTML = progressCompare(progEl.clientWidth);
  });
  initReplay(document.getElementById("ms-paths"));
  initAdmission(document.getElementById("ms-admission"));
  initRadix(document.getElementById("ms-radix"));
  initInputsDiagram(document.getElementById("ms-inputs"));
})();
