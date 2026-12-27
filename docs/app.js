const $ = id => document.getElementById(id);
const COLOUR = { ponds: "#ffe14d", unmapped: "#ff7bdc", matched: "#4fe3f5", homes: "#f0502f" };
const HERO = { area: "Banshkhali", x: 1500, y: 1500, metres: 1100 };
const CLOSE = { area: "Banshkhali", x: 2050, y: 1880, metres: 330 };
const BLOCK_M = 500;
const number = n => n.toLocaleString("en");
const percent = v => Math.round(100 * v) + "%";

/* Data: each area is a script that calls NearWater.add, so the page also works when opened as a file. */

const loaded = {}, waiting = {};

function outline(list) {
  const path = new Path2D();
  for (const r of list) {
    path.moveTo(r[0], r[1]);
    for (let i = 2; i < r.length; i += 2) path.lineTo(r[i], r[i + 1]);
    path.closePath();
  }
  return path;
}

const NearWater = {
  add(name, data) {
    data.name = name;
    for (const layer of ["ponds", "unmapped", "matched"]) data[layer] = outline(data[layer]);
    data.image = new Image();
    data.image.onload = () => waiting[name].resolve(data);
    data.image.onerror = () => waiting[name].reject(new Error("image"));
    data.image.src = `data/${name}.png`;
  }
};

function get(name) {
  if (loaded[name]) return loaded[name];
  return loaded[name] = new Promise((resolve, reject) => {
    waiting[name] = { resolve, reject };
    const script = document.createElement("script");
    script.src = `data/${name}.js`;
    script.onerror = () => { delete loaded[name]; reject(new Error("data")); };
    document.head.append(script);
  });
}

/* Drawing: view holds the metres at the top-left corner and the pixels per metre. */

function prepare(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return [ctx, ratio];
}

function paint(ctx, ratio, area, view, { layers = [], within = 0, smooth = view.k < 0.4 } = {}) {
  const k = view.k * ratio;
  ctx.setTransform(k, 0, 0, k, -view.x * k, -view.y * k);
  ctx.imageSmoothingEnabled = smooth;
  ctx.drawImage(area.image, 0, 0, area.width, area.height);
  for (const layer of layers) {
    ctx.lineWidth = (layer === "unmapped" ? 2.4 : 1.8) / view.k;
    ctx.strokeStyle = COLOUR[layer];
    ctx.stroke(area[layer]);
  }
  if (!within) return;
  const size = Math.max(1.9 / view.k, 2.2), h = area.homes;
  const right = view.x + ctx.canvas.width / k, bottom = view.y + ctx.canvas.height / k;
  ctx.fillStyle = COLOUR.homes;
  for (let i = 0; i < h.length; i += 3) {
    if (h[i + 2] <= within && h[i] > view.x && h[i] < right && h[i + 1] > view.y && h[i + 1] < bottom)
      ctx.fillRect(h[i] - size, h[i + 1] - size, 2 * size, 2 * size);
  }
}

const around = (canvas, spot) => {
  const k = Math.max(canvas.clientWidth, canvas.clientHeight) / spot.metres;
  return { k, x: spot.x - canvas.clientWidth / k / 2, y: spot.y - canvas.clientHeight / k / 2 };
};

/* Opening comparison */

async function startReveal() {
  const canvas = $("reveal"), area = await get(HERO.area);
  const draw = () => {
    const [ctx, ratio] = prepare(canvas), view = around(canvas, HERO), edge = canvas.width * $("split").value / 100;
    paint(ctx, ratio, area, view, { smooth: false });
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.save();
    ctx.beginPath();
    ctx.rect(edge, 0, canvas.width, canvas.height);
    ctx.clip();
    paint(ctx, ratio, area, view, { layers: ["ponds"], within: 20, smooth: false });
    ctx.restore();
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const x = edge / ratio, y = canvas.clientHeight / 2;
    ctx.fillStyle = "#fff";
    ctx.fillRect(x - 1.5, 0, 3, canvas.clientHeight);
    ctx.beginPath();
    ctx.arc(x, y, 22, 0, 7);
    ctx.fill();
    ctx.strokeStyle = "#0d3b42";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (const s of [-1, 1]) { ctx.moveTo(x + 6 * s, y - 6); ctx.lineTo(x + 12 * s, y); ctx.lineTo(x + 6 * s, y + 6); }
    ctx.stroke();
  };
  $("split").addEventListener("input", draw);
  new ResizeObserver(draw).observe(canvas);
}

/* Close views in the method section */

async function startSteps() {
  const area = await get(CLOSE.area);
  const options = [{}, { layers: ["ponds"] }, { layers: ["matched", "unmapped"] }, { layers: ["ponds"], within: 20 }];
  for (const canvas of document.querySelectorAll("[data-step]")) {
    const draw = () => paint(...prepare(canvas), area, around(canvas, CLOSE), { smooth: false, ...options[canvas.dataset.step] });
    new ResizeObserver(draw).observe(canvas);
  }
}

/* Main map */

const map = $("map");
let area = null, view = { x: 0, y: 0, k: 0.2 }, chosen = null, queued = false, moving = 0;
const limit = () => +$("distance").value;

function draw() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    const [ctx, ratio] = prepare(map);
    if (!area) return;
    const layers = ["matched", "ponds", "unmapped"].filter(l => $("show-" + l).checked);
    paint(ctx, ratio, area, view, { layers, within: $("show-homes").checked ? limit() : 0 });
    if (chosen) {
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 3 / view.k;
      ctx.strokeRect(chosen.x, chosen.y, BLOCK_M, BLOCK_M);
    }
    const metres = [50, 100, 200, 500, 1000, 2000].find(m => m * view.k > 60) || 2000;
    $("scale").style.width = metres * view.k + "px";
    $("scale").textContent = metres >= 1000 ? metres / 1000 + " km" : metres + " m";
  });
}

function clamp() {
  const w = map.clientWidth / view.k, h = map.clientHeight / view.k;
  view.x = w > area.width ? (area.width - w) / 2 : Math.min(Math.max(view.x, 0), area.width - w);
  view.y = h > area.height ? (area.height - h) / 2 : Math.min(Math.max(view.y, 0), area.height - h);
  draw();
}

const whole = () => Math.min(map.clientWidth / area.width, map.clientHeight / area.height);

function zoom(factor, px = map.clientWidth / 2, py = map.clientHeight / 2) {
  if (!area) return;
  cancelAnimationFrame(moving);
  const k = Math.min(Math.max(view.k * factor, whole()), 4);
  view.x += px / view.k - px / k;
  view.y += py / view.k - py / k;
  view.k = k;
  clamp();
}

function pan(dx, dy) {
  if (!area) return;
  cancelAnimationFrame(moving);
  view.x -= dx / view.k;
  view.y -= dy / view.k;
  clamp();
}

function goTo(target) {
  cancelAnimationFrame(moving);
  const from = { ...view }, start = performance.now();
  const time = matchMedia("(prefers-reduced-motion: reduce)").matches ? 1 : 500;
  const step = now => {
    const t = Math.min(Math.max((now - start) / time, 0), 1), e = 1 - (1 - t) ** 3;
    for (const key of ["x", "y", "k"]) view[key] = from[key] + (target[key] - from[key]) * e;
    clamp();
    if (t < 1) moving = requestAnimationFrame(step);
  };
  moving = requestAnimationFrame(step);
}

function count() {
  if (!area) return;
  const h = area.homes, total = h.length / 3;
  let near = 0;
  for (let i = 2; i < h.length; i += 3) if (h[i] <= limit()) near++;
  $("metres").textContent = limit() + " m";
  $("answer").innerHTML = `<strong>${percent(near / total)}</strong> of buildings are within ${limit()} m of a mapped pond. That is ${number(near)} of ${number(total)}.`;
  draw();
}

function listBlocks() {
  $("blocks").replaceChildren(...area.blocks.map((block, i) => {
    const item = document.createElement("li"), button = document.createElement("button");
    button.innerHTML = `<span>${i + 1}</span><span><b>${number(block.near)} buildings</b>, ${block.ponds} ${block.ponds === 1 ? "pond" : "ponds"}</span><span>Show</span>`;
    button.setAttribute("aria-pressed", "false");
    button.onclick = () => {
      chosen = block;
      for (const b of $("blocks").querySelectorAll("button")) b.setAttribute("aria-pressed", b === button);
      const k = Math.min(map.clientWidth, map.clientHeight) / (BLOCK_M * 1.25);
      goTo({ k, x: block.x + BLOCK_M / 2 - map.clientWidth / k / 2, y: block.y + BLOCK_M / 2 - map.clientHeight / k / 2 });
      if (map.getBoundingClientRect().bottom < 200 || map.getBoundingClientRect().top > innerHeight - 200)
        map.scrollIntoView({ block: "center" });
    };
    item.append(button);
    return item;
  }));
}

async function choose(name) {
  for (const b of $("areas").children) b.setAttribute("aria-pressed", b.textContent === name);
  $("answer").textContent = "Loading the map…";
  let data;
  try {
    data = await get(name);
  } catch {
    $("answer").textContent = "This area could not be loaded. Check your connection, then choose it again.";
    return;
  }
  if ($("areas").querySelector("[aria-pressed=true]").textContent !== name) return;
  area = data;
  chosen = null;
  cancelAnimationFrame(moving);
  const k = Math.max(map.clientWidth / area.width, map.clientHeight / area.height) * 1.6;
  view = { k, x: (area.width - map.clientWidth / k) / 2, y: (area.height - map.clientHeight / k) / 2 };
  listBlocks();
  count();
}

function saveList() {
  if (!area) return;
  const rows = [["rank", "area", "latitude", "longitude", "buildings_within_20m_of_a_mapped_pond", "mapped_ponds"],
    ...area.blocks.map((b, i) => [i + 1, area.name, b.lat, b.lon, b.near, b.ponds])];
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([rows.map(r => r.join(",")).join("\n") + "\n"], { type: "text/csv" }));
  link.download = `nearwater-${area.name.toLowerCase()}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

/* On touch screens one finger scrolls the page, and two fingers move and zoom the map. */
const fingers = new Map();
const middle = () => {
  const p = [...fingers.values()], n = p.length;
  return { x: p.reduce((s, q) => s + q.x, 0) / n, y: p.reduce((s, q) => s + q.y, 0) / n, d: n > 1 ? Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y) : 0 };
};
map.addEventListener("pointerdown", e => {
  map.setPointerCapture(e.pointerId);
  fingers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
});
map.addEventListener("pointermove", e => {
  if (!fingers.has(e.pointerId)) return;
  const before = middle();
  fingers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
  const after = middle();
  pan(after.x - before.x, after.y - before.y);
  if (before.d) zoom(after.d / before.d, after.x, after.y);
});
for (const type of ["pointerup", "pointercancel"]) map.addEventListener(type, e => fingers.delete(e.pointerId));
/* The wheel zooms only after a click on the map, so the page can still be scrolled past it. */
map.addEventListener("wheel", e => {
  if (document.activeElement !== map && !e.ctrlKey) return;
  e.preventDefault();
  zoom(Math.exp(-e.deltaY * 0.0015), e.offsetX, e.offsetY);
}, { passive: false });
map.addEventListener("keydown", e => {
  const step = { ArrowLeft: [80, 0], ArrowRight: [-80, 0], ArrowUp: [0, 80], ArrowDown: [0, -80] }[e.key];
  if (step) pan(...step);
  else if (e.key === "+" || e.key === "=") zoom(1.4);
  else if (e.key === "-") zoom(1 / 1.4);
  else return;
  e.preventDefault();
});
$("hint").textContent = matchMedia("(pointer: coarse)").matches ? "Use two fingers to move the map" : "Click the map, then scroll to zoom";
map.addEventListener("focus", () => { $("hint").hidden = true; });
map.addEventListener("pointerdown", () => { $("hint").hidden = true; });

/* Results, written from the test scores so the page cannot disagree with them. */

function bars(target, rows) {
  $(target).innerHTML = rows.map(r => `<div class="row"><span>${r.name}<small>${number(r.ponds)} ponds</small></span>
    <div class="bar" style="--v:${r.model}"><i></i>${percent(r.model)}</div>
    <div class="bar them" style="--v:${r.simple}"><i></i>${percent(r.simple)}</div></div>`).join("");
}

function showResults() {
  const results = SUMMARY.results, sizes = Object.keys(results[0].model.by_size);
  const total = (method, size, key) => results.reduce((s, r) => s + r[method].by_size[size][key], 0);
  const all = (method, key) => sizes.reduce((s, size) => s + total(method, size, key), 0);
  const count = sizes.map(size => {
    const [lo, hi] = size.split("-").map(Number), ponds = total("model", size, "ponds");
    return { name: `${number(lo)}–${number(hi)} m²`, ponds, model: total("model", size, "found") / ponds, simple: total("simple", size, "found") / ponds };
  });
  bars("by-size", count);
  bars("by-area", results.map(r => ({ name: r.area, ponds: sizes.reduce((s, z) => s + r.model.by_size[z].ponds, 0), model: r.model.ponds_found, simple: r.simple.ponds_found })));
  const { summary, places } = SUMMARY.final, spots = places.map(p => p.right).sort((a, b) => a - b);
  const range = m => `${Math.round(100 * summary[m].interval[0])}–${percent(summary[m].interval[1])}`;
  bars("by-place", places.map((p, i) => ({ name: `Place ${i + 1}`, ...p })));
  $("final-text").textContent = `In ten places it had never seen, NearWater found ${percent(summary.network.ponds_found)} of ${number(places.reduce((s, p) => s + p.ponds, 0))} mapped ponds (95% interval ${range("network")}). A standard water index found ${percent(summary.ndwi.ponds_found)}, and a common machine learning method found ${percent(summary.trees.ponds_found)}. It also marks many places that are not on the open map: depending on the place, ${percent(spots[0])} to ${percent(spots.at(-1))} of the marked spots were mapped water.`;
  const found = all("model", "found") / all("model", "ponds"), simple = all("simple", "found") / all("simple", "ponds");
  const right = results.map(r => r.model.spots_right).sort((a, b) => a - b);
  $("headline").textContent = `Across the five test areas, NearWater found ${percent(found)} of ${number(all("model", "ponds"))} mapped ponds. A standard water index found ${percent(simple)}, and a common machine learning method trained on the same data found ${percent(SUMMARY.check.trees_found)}. Depending on the area, ${percent(right[0])} to ${percent(right.at(-1))} of the places NearWater marked were water on the open map.`;
  const near = SUMMARY.check["familiar, marked"], far = SUMMARY.check["unfamiliar, marked"];
  $("by-check").innerHTML = [["Pond", "pond"], ["River, canal or lake", "open water"], ["Marsh, wet or salt field", "wet land"], ["Not water", "not water"], ["Unsure", "unsure"]]
    .map(([name, key]) => `<div class="row"><span>${name}</span>` + [near, far].map((c, i) =>
      `<div class="bar${i ? " them" : ""}" style="--v:${c[key] / c.pictures}"><i></i>${percent(c[key] / c.pictures)}</div>`).join("") + "</div>").join("");
  $("check-text").textContent = `${near.pictures + far.pictures} marked spots in seven new areas were compared with images about 30 times finer. On land like the training areas, ${near.pond_percent}% were ponds, and ${near.ponds_not_on_map} of those ${near.pond} ponds are missing from the open map. On unfamiliar land only ${far.pond_percent}% were ponds, so NearWater should not be used there. The first version, which had not been trained on marshes, salt fields and crop fields, scored ${SUMMARY.check.before["familiar, marked"].pond_percent}% and ${SUMMARY.check.before["unfamiliar, marked"].pond_percent}%.`;
  const worst = results.reduce((a, b) => a.model.pond_f1 < b.model.pond_f1 ? a : b);
  $("limits").innerHTML = [
    `Small ponds are the hardest. NearWater found ${percent(count[0].model)} of ponds under 300 m², which cover three satellite pixels or fewer.`,
    `Results change from place to place. ${worst.area} had the weakest balance of ponds found and false alarms.`,
    ...results.filter(r => r.ap_model < r.ap_simple).map(r => `In ${r.area}, the standard water index still separates water from land better than NearWater does.`),
    "The open map misses some real ponds. A place marked by the model but not on the map may be a new pond or a mistake.",
    "NearWater should only be used on land like its training areas. In marshes and salt fields most marked spots are still wrong.",
    "Nobody has checked these ponds on the ground."
  ].map(t => `<li>${t}</li>`).join("");
}

for (const { name } of SUMMARY.areas) {
  const button = document.createElement("button");
  button.textContent = name;
  button.setAttribute("aria-pressed", "false");
  button.onclick = () => choose(name);
  $("areas").append(button);
}
$("in").onclick = () => zoom(1.5);
$("out").onclick = () => zoom(1 / 1.5);
$("all").onclick = () => area && zoom(whole() / view.k);
$("distance").oninput = count;
$("download").onclick = saveList;
for (const layer of ["ponds", "homes", "unmapped", "matched"]) $("show-" + layer).onchange = draw;
new ResizeObserver(() => area ? clamp() : draw()).observe(map);
showResults();
startReveal();
startSteps();
choose(SUMMARY.areas.some(a => a.name === HERO.area) ? HERO.area : SUMMARY.areas[0].name);
