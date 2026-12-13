"use strict";

const one = (selector) => document.querySelector(selector);
const all = (selector) => [...document.querySelectorAll(selector)];
const url = (item) => "./images/" + item.image;
const viewer = one("#viewer");
const promptDialog = one("#prompt");
let lang = navigator.language.toLowerCase().startsWith("zh") ? "zh" : "en";
try {
  const saved = localStorage.getItem("inkverse-language") || localStorage.getItem("portfolio-language");
  if (["en", "zh"].includes(saved)) lang = saved;
} catch { /* Preferences are optional. */ }

const localize = (zh, en) => lang === "zh" ? zh : en;
const translations = all("[data-en]").map(el => [el, el.textContent, el.dataset.en]);
const labels = all("[data-label]").map(el => [el, el.ariaLabel, el.dataset.label]);

function translate() {
  document.documentElement.lang = localize("zh-CN", "en");
  document.title = localize("诗入墨 · InkVerse — 望庐山瀑布", "InkVerse — Watching the Waterfall at Mount Lu");
  for (const [el, zh, en] of translations) el.textContent = localize(zh, en);
  for (const [el, zh, en] of labels) el.setAttribute("aria-label", localize(zh, en));
  one("#language").textContent = localize("EN", "中文");
  one("#language").lang = localize("en", "zh-CN");
}

function button(className, handler) {
  const el = document.createElement("button");
  el.type = "button";
  el.className = className;
  el.addEventListener("click", handler);
  return el;
}

function span(className, text) {
  const el = document.createElement("span");
  el.className = className;
  el.textContent = text;
  return el;
}

function mount({scenes, negative, settings}) {
  let selected = 1;
  let study = null;
  const settingName = item => item.steps + localize(" 步", " steps") + "  ·  CFG " + item.cfg.toFixed(1);
  const makeImage = (item, alt = "") => {
    const img = new Image(512, 512);
    img.alt = alt;
    img.src = url(item);
    return img;
  };

  function select(index) {
    selected = (index + scenes.length) % scenes.length;
    const scene = scenes[selected];
    one("#art").src = url(scene);
    one("#art").alt = scene.alt[lang];
    one("#save").href = url(scene);
    one("#live").textContent = localize(scene.line, scene.translation);
    for (const selector of [".verse", ".thumb"]) {
      all(selector).forEach((el, i) => el.setAttribute("aria-pressed", i === selected));
    }
  }

  function enlarge(index) {
    study = index;
    const isPainting = study === null;
    const item = isPainting ? scenes[selected] : settings[study];
    one("#full").src = url(item);
    one("#full").alt = isPainting ? item.alt[lang] : settingName(item);
    one("#caption").textContent = isPainting
      ? localize(item.line, item.translation)
      : settingName(item) + "  ·  " + item.seconds.toFixed(2) + " s";
    if (!viewer.open) viewer.showModal();
  }

  function move(direction) {
    if (viewer.open && study !== null) {
      enlarge((study + direction + settings.length) % settings.length);
    } else {
      select(selected + direction);
      if (viewer.open) enlarge(null);
    }
  }

  function draw() {
    translate();
    one("#lines").replaceChildren();
    one("#thumbnails").replaceChildren();
    one("#studies").replaceChildren();
    scenes.forEach((scene, i) => {
      const line = button("verse", () => select(i));
      const han = span("han", scene.line);
      han.lang = "zh-CN";
      line.append(span("n", String(i+1).padStart(2, "0")), han, one(".next svg").cloneNode(true));
      if (lang === "en") line.append(span("meaning", scene.translation));
      one("#lines").append(line);
      const thumb = button("thumb", () => select(i));
      thumb.setAttribute("aria-label", localize(scene.line, scene.translation));
      thumb.append(makeImage(scene));
      one("#thumbnails").append(thumb);
    });
    settings.forEach((item, i) => {
      const card = button("study", () => enlarge(i));
      const img = makeImage(item);
      img.loading = "lazy";
      card.append(img, span("setting", settingName(item)), span("time", item.seconds.toFixed(2) + " s"));
      one("#studies").append(card);
    });
    select(selected);
  }

  one("#language").addEventListener("click", () => {
    lang = localize("en", "zh");
    try { localStorage.setItem("inkverse-language", lang); } catch { /* Storage is optional. */ }
    draw();
  });
  one("#zoom").addEventListener("click", () => enlarge(null));
  for (const btn of all(".prev,.next")) {
    btn.addEventListener("click", () => move(btn.classList.contains("prev") ? -1 : 1));
  }
  document.addEventListener("keydown", e => {
    if (e.metaKey || e.ctrlKey || e.altKey || promptDialog.open) return;
    if (!viewer.open && one(".exhibit").getBoundingClientRect().bottom < 0) return;
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    move(e.key === "ArrowLeft" ? -1 : 1);
    if (e.target.matches(".thumb,.verse")) {
      all(e.target.matches(".thumb") ? ".thumb" : ".verse")[selected].focus({preventScroll:true});
    }
  });
  for (const img of all("#art,#full")) {
    let start;
    img.addEventListener("touchstart", e => { start = e.touches.length === 1 ? e.touches[0] : null; }, {passive:true});
    img.addEventListener("touchend", e => {
      if (!start) return;
      const end = e.changedTouches[0];
      const delta = end.clientX - start.clientX;
      if (Math.abs(delta) > Math.max(45, Math.abs(end.clientY - start.clientY) * 1.5)) move(delta < 0 ? 1 : -1);
      start = null;
    }, {passive:true});
  }
  one("#show-prompt").addEventListener("click", () => {
    one("#prompt-line").textContent = scenes[selected].line;
    one("#positive").textContent = scenes[selected].prompt;
    one("#negative").textContent = negative;
    one("#status").textContent = "";
    promptDialog.showModal();
  });
  one("#copy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(scenes[selected].prompt);
      one("#status").textContent = localize("已复制", "Copied");
    } catch {
      window.getSelection().selectAllChildren(one("#positive"));
      one("#status").textContent = localize("已选中，请手动复制", "Selected for manual copy");
    }
  });
  for (const dialog of [promptDialog, viewer]) {
    dialog.querySelector(".close").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", e => {
      if (e.target !== dialog) return;
      const r = dialog.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
    });
  }
  draw();
}

fetch("./collection.json")
  .then(response => {
    if (!response.ok) throw new Error("Unable to load collection");
    return response.json();
  })
  .then(mount)
  .catch(error => {
    console.error(error);
    one("#lines").textContent = localize("画卷载入失败，请刷新重试。", "Could not load the gallery. Please reload.");
  });
