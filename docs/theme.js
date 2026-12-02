(() => {
  const key = "anpi-theme";
  const root = document.documentElement;

  function restore() {
    try {
      const saved = localStorage.getItem(key);
      if (saved === "light" || saved === "dark") root.dataset.theme = saved;
    } catch {
      // Storage can be unavailable in a restricted browser.
    }
  }

  restore();
  window.addEventListener("pageshow", event => {
    if (event.persisted) restore();
  });
  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("themeBtn").addEventListener("click", () => {
      const next = root.dataset.theme === "dark" ? "light" : "dark";
      root.dataset.theme = next;
      try {
        localStorage.setItem(key, next);
      } catch {
        // The toggle still works for the current page.
      }
    });
  });
})();
