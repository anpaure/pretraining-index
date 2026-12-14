(() => {
  const picker = document.getElementById("versionPicker");
  const versionBtn = document.getElementById("versionBtn");
  const versionList = document.getElementById("versionList");
  function showVersions(open) {
    versionBtn.setAttribute("aria-expanded", String(open));
    versionList.hidden = !open;
  }
  versionBtn.addEventListener("click", () => showVersions(versionList.hidden));
  picker.addEventListener("keydown", event => {
    if (event.key === "Escape") {
      showVersions(false);
      versionBtn.focus();
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      showVersions(true);
      const links = Array.from(versionList.children);
      const index = links.indexOf(document.activeElement);
      const next = event.key === "ArrowDown" ? index + 1 : (index <= 0 ? links.length - 1 : index - 1);
      links[next % links.length].focus();
    }
  });
  document.addEventListener("click", event => { if (!picker.contains(event.target)) showVersions(false); });
  document.addEventListener("focusin", event => { if (!picker.contains(event.target)) showVersions(false); });
  window.addEventListener("pageshow", () => showVersions(false));
})();
