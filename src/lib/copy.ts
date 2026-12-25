// Copy buttons on code blocks.
for (const pre of document.querySelectorAll("article pre")) {
  const wrap = document.createElement("div");
  wrap.className = "code-wrap";
  pre.replaceWith(wrap);
  wrap.append(pre);
  const btn = Object.assign(document.createElement("button"), { className: "copy", textContent: "copy", type: "button" });
  btn.addEventListener("click", async () => {
    await navigator.clipboard.writeText(pre.textContent ?? "");
    btn.textContent = "copied";
    btn.dataset.done = "";
    setTimeout(() => { btn.textContent = "copy"; delete btn.dataset.done; }, 1500);
  });
  wrap.append(btn);
}
