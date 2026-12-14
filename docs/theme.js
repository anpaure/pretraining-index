(() => {
  const key = "anpi-theme";
  const root = document.documentElement;
  const systemDark = window.matchMedia("(prefers-color-scheme: dark)");
  const site = new URL("./", location.href);
  const pagePath = /^(?:(?:index|v1|v2|v3|writeup|anpaure_pretraining_index)(?:\.html)?)?$/;
  const valid = value => value === "light" || value === "dark";

  function savedTheme() {
    try { return localStorage.getItem(key); } catch { return null; }
  }

  function remember(theme) {
    const url = new URL(location.href);
    try {
      localStorage.setItem(key, theme);
      url.searchParams.delete("theme");
    } catch {
      // Keep the current page reloadable even if the browser denies storage.
      url.searchParams.set("theme", theme);
    }
    if (url.href !== location.href) history.replaceState(history.state, "", url);
  }

  function updateLinks() {
    const preferred = new URL(location.href).searchParams.get("theme") || savedTheme();
    if (!valid(preferred)) return;
    for (const link of document.querySelectorAll("a[href]")) {
      const href = link.getAttribute("href");
      if (href.startsWith("#")) continue;
      const url = new URL(link.href, location.href);
      if (url.origin !== site.origin || !url.pathname.startsWith(site.pathname)) continue;
      if (!pagePath.test(url.pathname.slice(site.pathname.length))) continue;
      url.searchParams.set("theme", root.dataset.theme);
      link.href = url.href;
    }
  }

  function restore() {
    const incoming = new URL(location.href).searchParams.get("theme");
    const saved = savedTheme();
    if (valid(incoming)) {
      root.dataset.theme = incoming;
      remember(incoming);
    } else {
      root.dataset.theme = valid(saved) ? saved : (systemDark.matches ? "dark" : "light");
    }
  }

  restore();
  document.addEventListener("DOMContentLoaded", () => {
    updateLinks();
    document.getElementById("themeBtn").addEventListener("click", () => {
      root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
      remember(root.dataset.theme);
      updateLinks();
    });
  });
  window.addEventListener("pageshow", event => {
    if (event.persisted) {
      restore();
      updateLinks();
    }
  });
})();
