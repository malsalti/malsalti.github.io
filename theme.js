(() => {
  const root = document.documentElement;
  const preference = window.matchMedia("(prefers-color-scheme: dark)");
  let savedTheme = null;

  try {
    savedTheme = localStorage.getItem("theme");
  } catch {
    // Switching still works if browser storage is unavailable.
  }

  if (savedTheme !== "light" && savedTheme !== "dark") {
    savedTheme = null;
  }

  function applyTheme(theme) {
  root.dataset.theme = theme;
  const isDark = theme === "dark";

  document.querySelectorAll(".theme-toggle").forEach(button => {
    button.hidden = false;
    button.setAttribute("aria-checked", String(isDark));
    button.querySelector(".theme-label").textContent =
      isDark ? "Dark" : "Light";
  });
}

  // Set the theme before the page is displayed.
  applyTheme(savedTheme || (preference.matches ? "dark" : "light"));

  document.addEventListener("DOMContentLoaded", () => {
    applyTheme(root.dataset.theme);

    document.querySelectorAll(".theme-toggle").forEach(button => {
      button.addEventListener("click", () => {
        savedTheme = root.dataset.theme === "dark" ? "light" : "dark";
        applyTheme(savedTheme);

        try {
          localStorage.setItem("theme", savedTheme);
        } catch {
          // The selected theme remains active on this page.
        }
      });
    });
  });

  // Follow system changes until the visitor chooses a theme.
  preference.addEventListener("change", event => {
    if (!savedTheme) {
      applyTheme(event.matches ? "dark" : "light");
    }
  });
})();
