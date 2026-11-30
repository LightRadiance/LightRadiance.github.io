(function () {
  const content = document.getElementById("article-content");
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
  const headings = Array.from(content.querySelectorAll("h2, h3"));
  if (headings.length < 2) return;

  const tocNav = document.getElementById("toc-nav");
  const links = headings.map(function (heading, index) {
    if (!heading.id) heading.id = "section-" + (index + 1);

    const link = document.createElement("a");
    link.className = "toc-link";
    if (heading.tagName === "H3") link.classList.add("toc-h3");
    link.href = "#" + heading.id;
    link.textContent = heading.textContent;
    tocNav.appendChild(link);
    return link;
  });

  document.getElementById("toc").hidden = false;

  let activeLink;
  function setActiveSection() {
    const atBottom =
      window.scrollY > 0 &&
      window.innerHeight + window.scrollY >=
        document.documentElement.scrollHeight - 4;
    const activeIndex = atBottom
      ? headings.length - 1
      : headings.findLastIndex((heading) => heading.getBoundingClientRect().top <= 140);
    const nextLink = links[activeIndex];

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
})();
