// Full-screen viewer for the graphs under "Other Findings".
const viewer = document.getElementById("viewer");
const viewerTitle = document.getElementById("viewer-title");
const viewerImage = document.getElementById("viewer-image");
const viewerNotes = document.getElementById("viewer-notes");

// Clicking a graph opens it in the viewer instead of following the link.
document.querySelectorAll('[aria-labelledby="findings-title"] figure').forEach((figure) => {
  figure.querySelector("a").addEventListener("click", (event) => {
    // Let Ctrl/Cmd/Shift clicks still open the image in a new tab.
    if (event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();

    const image = figure.querySelector("img");
    viewerTitle.textContent = figure.querySelector("figcaption").textContent;
    viewerImage.src = image.src;
    viewerImage.alt = image.alt;
    viewerNotes.innerHTML = figure.querySelector(".graph-notes").innerHTML; // the three descriptions
    viewer.showModal(); // dims the page, keeps focus inside, closes on Esc
  });
});

// The X button and a click on the dimmed background both close the viewer.
document.getElementById("viewer-close").addEventListener("click", () => viewer.close());
viewer.addEventListener("click", (event) => {
  if (event.target === viewer) viewer.close();
});
