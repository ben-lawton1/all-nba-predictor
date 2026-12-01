// Switch between tabs: show the chosen panel and hide the others.
document.querySelectorAll("[data-tabs]").forEach((group) => {
  const tabs = [...group.querySelectorAll('[role="tab"]')];

  // Mark one tab as selected and show only its panel.
  function select(chosen) {
    tabs.forEach((tab) => {
      const active = tab === chosen;
      tab.setAttribute("aria-selected", active);
      tab.tabIndex = active ? 0 : -1;
      document.getElementById(tab.getAttribute("aria-controls")).hidden = !active;
    });
  }

  tabs.forEach((tab, index) => {
    // Click selects a tab.
    tab.addEventListener("click", () => select(tab));

    // Left and right arrow keys move between tabs.
    tab.addEventListener("keydown", (event) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!step) return;
      event.preventDefault();
      const next = tabs[(index + step + tabs.length) % tabs.length];
      select(next);
      next.focus();
    });
  });
});
