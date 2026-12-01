// Highlight the sidebar link for the section currently on screen.
const links = [...document.querySelectorAll('.sidebar a[href^="#"]')];
const targets = links.map((link) => document.getElementById(link.hash.slice(1)));

function highlight() {
  // The current section is the last one whose heading reached the top area.
  const line = 120; // pixels from the top; a little below where links jump to
  let current = 0;
  targets.forEach((target, index) => {
    if (target.getBoundingClientRect().top <= line) current = index;
  });

  // At the very bottom, pick the last section even if it is short.
  const page = document.documentElement;
  if (window.scrollY > 0 && window.scrollY + page.clientHeight >= page.scrollHeight - 2) {
    current = links.length - 1;
  }

  // Mark only the current link.
  links.forEach((link, index) => {
    if (index === current) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  });
}

// Update while scrolling and resizing, and once on load.
window.addEventListener("scroll", highlight, { passive: true });
window.addEventListener("resize", highlight);
highlight();
