document.addEventListener("DOMContentLoaded", () => {
  const saved = localStorage.getItem("medisense_theme") || "light";
  document.documentElement.setAttribute("data-theme", saved);
  syncThemeButtons(saved);
});

function toggleTheme() {
  const curr = document.documentElement.getAttribute("data-theme") || "light";
  const next = curr === "light" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("medisense_theme", next);
  syncThemeButtons(next);
}

function syncThemeButtons(theme) {
  document.querySelectorAll(".theme-btn").forEach(btn => {
    btn.textContent = theme === "light" ? "Mode Gelap" : "Mode Terang";
  });
}