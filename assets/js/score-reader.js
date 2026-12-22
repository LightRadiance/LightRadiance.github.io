(function () {
  const reader = document.getElementById("score-reader");
  if (typeof reader.showModal !== "function") return;

  const content = document.getElementById("article-content");
  const screen = reader.querySelector(".score-reader-screen");
  const viewport = reader.querySelector(".score-reader-pages");
  const status = reader.querySelector(".score-reader-status");
  const previous = reader.querySelector(".score-reader-previous");
  const next = reader.querySelector(".score-reader-next");
  const mode = reader.querySelector(".score-reader-mode");

  let pages = [];
  let firstPage = 0;
  let pagesPerView = 2;
  let openedBy;

  function renderPages() {
    const end = Math.min(firstPage + pagesPerView, pages.length);
    const images = pages.slice(firstPage, end).map(function (page) {
      const image = new Image();
      image.alt = page.alt;
      image.src = page.currentSrc || page.src;
      return image;
    });
    viewport.replaceChildren(...images);

    const range = end === firstPage + 1 ? end : `${firstPage + 1}–${end}`;
    status.textContent = `${range} / ${pages.length}`;
    previous.setAttribute("aria-disabled", String(firstPage === 0));
    next.setAttribute("aria-disabled", String(end === pages.length));
    mode.textContent = pagesPerView === 2 ? "单页" : "双页";
    mode.hidden = pages.length < 2;
  }

  function turnPage(direction) {
    const target = firstPage + direction * pagesPerView;
    if (target < 0 || target >= pages.length) return;
    firstPage = target;
    renderPages();
  }

  previous.addEventListener("click", function () { turnPage(-1); });
  next.addEventListener("click", function () { turnPage(1); });
  mode.addEventListener("click", function () {
    pagesPerView = pagesPerView === 2 ? 1 : 2;
    firstPage -= firstPage % pagesPerView;
    renderPages();
  });

  reader.addEventListener("keydown", function (event) {
    if (event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) return;

    const directions = { ArrowLeft: -1, PageUp: -1, ArrowRight: 1, PageDown: 1 };
    const direction = directions[event.key];
    if (!direction) return;
    event.preventDefault();
    turnPage(direction);
  });

  screen.addEventListener("fullscreenchange", function () {
    if (reader.open && !document.fullscreenElement) reader.close();
  });
  reader.addEventListener("close", async function () {
    if (reader.open) return;
    viewport.replaceChildren();
    if (document.fullscreenElement === screen) await document.exitFullscreen().catch(() => {});
    if (!reader.open) openedBy.focus({ preventScroll: true });
  });

  // 同一个二级标题下的图片按正文顺序组成一首曲谱。
  for (const heading of content.querySelectorAll(":scope > h2")) {
    const scorePages = [];
    let block = heading.nextElementSibling;
    while (block && block.tagName !== "H2") {
      if (block.matches("img")) scorePages.push(block);
      else scorePages.push(...block.querySelectorAll("img"));
      block = block.nextElementSibling;
    }
    if (scorePages.length === 0) continue;

    const title = heading.textContent.trim();
    const headingRow = document.createElement("div");
    headingRow.className = "score-reader-heading";
    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.className = "score-reader-trigger";
    trigger.textContent = "全屏阅读";
    trigger.setAttribute("aria-label", `全屏阅读 ${title}`);
    trigger.setAttribute("aria-haspopup", "dialog");
    trigger.setAttribute("aria-controls", reader.id);
    heading.before(headingRow);
    headingRow.append(heading, trigger);

    trigger.addEventListener("click", function () {
      openedBy = trigger;
      pages = scorePages;
      firstPage = 0;
      pagesPerView = 2;
      reader.setAttribute("aria-label", `${title} 曲谱阅读模式`);
      renderPages();
      reader.showModal();
      screen.requestFullscreen?.().catch(() => {});
    });
  }
})();
