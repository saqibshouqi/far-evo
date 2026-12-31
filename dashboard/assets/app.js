/* The dashboard's script. Everything works without it; it adds the theme switch, hover texts, the run picker and presenting mode. */
(() => {
  "use strict";
  const root = document.documentElement;
  const $ = (selector, scope = document) => scope.querySelector(selector);
  const $$ = (selector, scope = document) => Array.from(scope.querySelectorAll(selector));
  const slides = $$("main > section.slide");
  let present = false;
  let index = 0;

  /* light or dark: follows the system until the person chooses */
  const THEME_KEY = "farevo-dashboard-theme";
  const themeButton = $("#theme");
  const systemDark = window.matchMedia("(prefers-color-scheme: dark)");
  const isDark = () => (root.dataset.theme ? root.dataset.theme === "dark" : systemDark.matches);
  const syncTheme = () => {
    if (themeButton) themeButton.setAttribute("aria-pressed", String(isDark()));
  };
  try {
    const saved = window.localStorage.getItem(THEME_KEY);
    if (saved === "light" || saved === "dark") root.dataset.theme = saved;
  } catch (error) {
    /* storage is blocked: keep following the system */
  }
  syncTheme();
  systemDark.addEventListener("change", syncTheme);
  if (themeButton) {
    themeButton.addEventListener("click", () => {
      const next = isDark() ? "light" : "dark";
      root.dataset.theme = next;
      try {
        window.localStorage.setItem(THEME_KEY, next);
      } catch (error) {
        /* not saved; the choice lasts until the page is closed */
      }
      syncTheme();
    });
  }

  /* hover texts: any element with a data-tip attribute */
  const tip = document.createElement("div");
  tip.id = "tip";
  tip.setAttribute("role", "tooltip");
  tip.hidden = true;
  document.body.appendChild(tip);
  let current = null;
  const place = (event) => {
    const gap = 14;
    const box = tip.getBoundingClientRect();
    let x = event.clientX + gap;
    let y = event.clientY + gap;
    if (x + box.width > window.innerWidth - 8) x = event.clientX - box.width - gap;
    if (y + box.height > window.innerHeight - 8) y = event.clientY - box.height - gap;
    tip.style.transform = "translate(" + Math.max(8, x) + "px," + Math.max(8, y) + "px)";
  };
  document.addEventListener("pointermove", (event) => {
    const target = event.target instanceof Element ? event.target.closest("[data-tip]") : null;
    if (!target) {
      tip.hidden = true;
      current = null;
      return;
    }
    if (target !== current) {
      tip.textContent = target.getAttribute("data-tip");
      current = target;
    }
    tip.hidden = false;
    place(event);
  });
  document.addEventListener(
    "scroll",
    () => {
      tip.hidden = true;
      current = null;
    },
    true
  );

  /* the recorded-run picker */
  const picker = $("#run-pick");
  if (picker) {
    picker.addEventListener("change", () => {
      $$(".run").forEach((run) => {
        run.hidden = run.getAttribute("data-run") !== picker.value;
      });
    });
  }

  /* which section is in view */
  const links = $$("nav.tabs a");
  const mark = (id) => {
    links.forEach((link) => {
      if (link.getAttribute("href") === "#" + id) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    });
  };
  let waiting = false;
  const spy = () => {
    waiting = false;
    if (present || slides.length === 0) return;
    let id = slides[0].id;
    slides.forEach((section) => {
      if (section.getBoundingClientRect().top <= 120) id = section.id;
    });
    mark(id);
  };
  window.addEventListener(
    "scroll",
    () => {
      if (!waiting) {
        waiting = true;
        window.requestAnimationFrame(spy);
      }
    },
    { passive: true }
  );
  spy();

  /* presenting: one section at a time */
  const hud = $("#hud");
  const where = $("#hud-pos");
  const presentButton = $("#present");
  const show = (target) => {
    index = Math.max(0, Math.min(slides.length - 1, target));
    slides.forEach((section, k) => section.classList.toggle("active", k === index));
    const heading = slides[index].querySelector("h1, h2");
    where.textContent = index + 1 + " / " + slides.length + "  ·  " + (heading ? heading.textContent : "");
    window.scrollTo(0, 0);
  };
  /* a slide taller than the screen is paged: forward and back scroll it before moving to the next or previous slide */
  const roomBelow = () => document.documentElement.scrollHeight - window.innerHeight - window.scrollY;
  const page = () => Math.max(200, window.innerHeight - 150);
  const forward = () => {
    if (roomBelow() > 24) window.scrollBy(0, Math.min(page(), roomBelow()));
    else show(index + 1);
  };
  const backward = () => {
    if (window.scrollY > 24) window.scrollBy(0, -page());
    else show(index - 1);
  };
  const enter = () => {
    let start = 0;
    slides.forEach((section, k) => {
      if (section.getBoundingClientRect().top <= 120) start = k;
    });
    present = true;
    /* the button that was clicked must not keep the focus: Space would press it again and end the talk */
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    document.body.classList.add("present");
    root.classList.add("present");
    hud.hidden = false;
    presentButton.setAttribute("aria-pressed", "true");
    presentButton.textContent = "Leave";
    show(start);
  };
  const leave = () => {
    const id = slides[index].id;
    present = false;
    document.body.classList.remove("present");
    root.classList.remove("present");
    slides.forEach((section) => section.classList.remove("active"));
    hud.hidden = true;
    presentButton.setAttribute("aria-pressed", "false");
    presentButton.textContent = "Present";
    const section = document.getElementById(id);
    if (section) section.scrollIntoView();
  };
  presentButton.addEventListener("click", () => (present ? leave() : enter()));
  document.addEventListener("keydown", (event) => {
    const target = event.target;
    if (target instanceof Element && target.closest("select, input, textarea")) return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === "p" || event.key === "P") {
      event.preventDefault();
      if (present) leave();
      else enter();
      return;
    }
    if (!present) return;
    const free = target === document.body;
    if (event.key === "ArrowRight" || (event.key === " " && free)) {
      event.preventDefault();
      forward();
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      backward();
    } else if (event.key === "Home") {
      event.preventDefault();
      show(0);
    } else if (event.key === "End") {
      event.preventDefault();
      show(slides.length - 1);
    } else if (/^[1-9]$/.test(event.key) && free) {
      show(Number(event.key) - 1);
    } else if (event.key === "Escape") {
      leave();
    }
  });
  document.addEventListener("click", (event) => {
    if (!present) return;
    const link = event.target instanceof Element ? event.target.closest('a[href^="#"]') : null;
    if (!link) return;
    const k = slides.findIndex((section) => "#" + section.id === link.getAttribute("href"));
    if (k >= 0) {
      event.preventDefault();
      show(k);
    }
  });
})();
