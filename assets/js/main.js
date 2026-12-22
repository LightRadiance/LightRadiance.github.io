(function () {
  const content = document.getElementById("article-content");
  initImageViewer();
  initCodeCopy();

  const toggle = document.querySelector(".article-aside-toggle");
  const aside = document.getElementById(toggle.getAttribute("aria-controls"));

  toggle.addEventListener("click", function () {
    const collapsed = toggle.getAttribute("aria-expanded") === "true";
    const label = collapsed ? "展开文章边栏" : "收起文章边栏";

    aside.inert = collapsed;
    toggle.setAttribute("aria-expanded", String(!collapsed));
    toggle.setAttribute("aria-label", label);
    toggle.title = label;
  });
  toggle.hidden = false;

  // 根据正文标题生成目录，并标出当前小节。
  const headings = Array.from(content.querySelectorAll("h2, h3, h4, h5, h6"));
  if (headings.length < 2) return;

  const tocNav = document.getElementById("toc-nav");
  const links = [];
  const parentLinks = [];

  // 构建标题层级树，h2/h3 默认展示，h4 及更次级默认折叠可展开。
  const root = { level: 1, children: [] };
  const stack = [root];
  headings.forEach(function (heading, index) {
    if (!heading.id) heading.id = "section-" + (index + 1);
    const level = Number(heading.tagName.slice(1));
    const node = { heading, index, level, children: [] };
    while (stack.length > 1 && stack[stack.length - 1].level >= level) {
      stack.pop();
    }
    stack[stack.length - 1].children.push(node);
    stack.push(node);
  });

  function renderNodes(nodes, container, parentLink) {
    nodes.forEach(function (node) {
      const row = document.createElement("div");
      row.className = "toc-row";

      const link = document.createElement("a");
      link.className = "toc-link";
      if (node.level >= 3) link.classList.add("toc-h" + node.level);
      link.href = "#" + node.heading.id;
      link.textContent = node.heading.textContent;
      row.appendChild(link);

      links[node.index] = link;
      parentLinks[node.index] = parentLink;

      // h2 下的 h3 默认直接展示；h4 及更深层级放入可折叠分组。
      const visibleChildren =
        node.level === 2
          ? node.children.filter((child) => child.level === 3)
          : [];
      const collapsibleChildren =
        node.level === 2
          ? node.children.filter((child) => child.level >= 4)
          : node.children;

      let group = null;
      if (collapsibleChildren.length > 0) {
        const subToggle = document.createElement("button");
        subToggle.type = "button";
        subToggle.className = "toc-subtoggle";
        subToggle.setAttribute("aria-expanded", "false");
        subToggle.setAttribute("aria-label", "展开子目录");
        subToggle.title = "展开子目录";
        subToggle.innerHTML = '<span aria-hidden="true">›</span>';
        row.appendChild(subToggle);

        group = document.createElement("div");
        group.className = "toc-children";
        group.hidden = true;

        subToggle.addEventListener("click", function () {
          const expanded = subToggle.getAttribute("aria-expanded") === "true";
          const nextExpanded = !expanded;
          const label = nextExpanded ? "收起子目录" : "展开子目录";
          group.hidden = !nextExpanded;
          subToggle.setAttribute("aria-expanded", String(nextExpanded));
          subToggle.setAttribute("aria-label", label);
          subToggle.title = label;
          setActiveSection();
        });
      }

      container.appendChild(row);
      if (group) {
        renderNodes(collapsibleChildren, group, link);
        container.appendChild(group);
      }
      if (visibleChildren.length > 0) {
        renderNodes(visibleChildren, container, link);
      }
    });
  }

  renderNodes(root.children, tocNav, null);
  document.getElementById("toc").hidden = false;

  let activeLink;
  function getVisibleLink(index) {
    let link = links[index];
    while (link && link.closest(".toc-children[hidden]")) {
      const idx = links.indexOf(link);
      link = idx >= 0 ? parentLinks[idx] : null;
    }
    return link;
  }

  function setActiveSection() {
    const atBottom =
      window.scrollY > 0 &&
      window.innerHeight + window.scrollY >=
        document.documentElement.scrollHeight - 4;
    const activeIndex = atBottom
      ? headings.length - 1
      : headings.findLastIndex((heading) => heading.getBoundingClientRect().top <= 140);
    const nextLink = activeIndex >= 0 ? getVisibleLink(activeIndex) : undefined;

    if (nextLink === activeLink) return;
    activeLink?.removeAttribute("aria-current");
    nextLink?.setAttribute("aria-current", "location");
    activeLink = nextLink;
  }

  let frame = 0;
  function scheduleUpdate() {
    if (frame) return;
    frame = window.requestAnimationFrame(function () {
      frame = 0;
      setActiveSection();
    });
  }

  window.addEventListener("scroll", scheduleUpdate, { passive: true });
  window.addEventListener("resize", scheduleUpdate);
  new ResizeObserver(scheduleUpdate).observe(content);
  setActiveSection();

  function initImageViewer() {
    const viewer = document.getElementById("image-viewer");
    if (!viewer || typeof viewer.showModal !== "function") return;

    const viewport = viewer.querySelector(".image-viewer-viewport");
    const sizeButton = viewer.querySelector(".image-viewer-size");

    sizeButton.addEventListener("click", function () {
      const original = sizeButton.getAttribute("aria-pressed") === "true";
      sizeButton.setAttribute("aria-pressed", String(!original));
      viewport.scrollTo(0, 0);
    });

    viewport.addEventListener("click", function (event) {
      if (event.target === viewport) viewer.close();
    });

    for (const image of content.querySelectorAll("img")) {
      const media = image.closest("picture") || image;
      if (media.closest("a, button")) continue;

      const caption = image.closest("figure")?.querySelector("figcaption");
      const description = image.alt.trim() || caption?.textContent.trim() || "";
      const trigger = document.createElement("button");
      trigger.type = "button";
      trigger.className = "image-viewer-trigger";
      trigger.setAttribute("aria-haspopup", "dialog");
      trigger.setAttribute("aria-label", description ? `放大图片 ${description}` : "放大图片");
      media.before(trigger);
      trigger.append(media);

      trigger.addEventListener("click", function () {
        const preview = new Image();
        preview.alt = description;
        preview.src = image.currentSrc || image.src;
        viewport.replaceChildren(preview);
        sizeButton.setAttribute("aria-pressed", "false");
        trigger.focus({ preventScroll: true });
        viewer.showModal();
        viewport.scrollTo(0, 0);
      });
    }
  }

  function initCodeCopy() {
    if (!content) return;

    function copyText(text) {
      if (navigator.clipboard && window.isSecureContext) {
        return navigator.clipboard.writeText(text);
      }
      return new Promise(function (resolve, reject) {
        const area = document.createElement("textarea");
        area.value = text;
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.appendChild(area);
        area.select();
        try {
          document.execCommand("copy");
          resolve();
        } catch (err) {
          reject(err);
        } finally {
          area.remove();
        }
      });
    }

    for (const pre of content.querySelectorAll("pre")) {
      const code = pre.querySelector("code") || pre;
      let host = pre.closest("div.highlighter-rouge");
      if (!host) {
        host = document.createElement("div");
        host.className = "code-block";
        pre.before(host);
        host.append(pre);
      } else {
        host.classList.add("code-block");
      }

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "copy-btn";
      btn.textContent = "复制";
      btn.setAttribute("aria-label", "复制内容");

      let timer;
      btn.addEventListener("click", function () {
        const text = (code.textContent || "").replace(/\n$/, "");
        copyText(text).then(function () {
          clearTimeout(timer);
          btn.textContent = "已复制";
          btn.dataset.copied = "true";
          timer = setTimeout(function () {
            btn.textContent = "复制";
            delete btn.dataset.copied;
          }, 1600);
        });
      });

      host.append(btn);
    }
  }
})();
