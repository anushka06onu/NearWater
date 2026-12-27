/* Runs the NearWater network in the visitor's browser, without any library or server. */

const Demo = {
  net: null, waiting: {}, places: {},
  network(data) { Demo.net = data; },
  place(i, data) { Demo.waiting[i](data); }
};

const bytes = text => Uint8Array.from(atob(text), c => c.charCodeAt(0));

function script(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error(src));
    document.head.append(s);
  });
}

/* This function is copied into a worker, so it must not use anything outside itself. */
function engine() {
  let layers;

  function half(raw) {
    const h = new Uint16Array(raw.buffer), out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const e = h[i] >> 10 & 31, m = h[i] & 1023;
      out[i] = (h[i] >> 15 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * m / 1024);
    }
    return out;
  }

  /* One convolution on x = {c, n, v}: c channels of n by n values, edges padded with zeros. */
  function conv(x, k, relu = true) {
    const [out, inn, size] = k.shape, n = x.n, pad = size >> 1, wide = n + 2 * pad;
    const src = new Float32Array(inn * wide * wide), res = new Float32Array(out * n * n), sum = new Float32Array(n * n);
    for (let c = 0; c < inn; c++) for (let r = 0; r < n; r++)
      src.set(x.v.subarray((c * n + r) * n, (c * n + r + 1) * n), (c * wide + r + pad) * wide + pad);
    for (let o = 0; o < out; o++) {
      sum.fill(k.b[o]);
      for (let c = 0; c < inn; c++) {
        const at = (o * inn + c) * size * size, base = c * wide * wide;
        if (size === 1) {
          const w = k.w[at];
          for (let i = 0; i < sum.length; i++) sum[i] += w * src[base + i];
          continue;
        }
        const a = k.w[at], b = k.w[at + 1], d = k.w[at + 2], e = k.w[at + 3], f = k.w[at + 4], g = k.w[at + 5],
          h = k.w[at + 6], p = k.w[at + 7], q = k.w[at + 8];
        for (let r = 0, i = 0; r < n; r++) {
          let u = base + r * wide, v = u + wide, w = v + wide;
          for (const end = i + n; i < end; i++, u++, v++, w++)
            sum[i] += a * src[u] + b * src[u + 1] + d * src[u + 2] + e * src[v] + f * src[v + 1] + g * src[v + 2]
              + h * src[w] + p * src[w + 1] + q * src[w + 2];
        }
      }
      if (relu) for (let i = 0; i < sum.length; i++) if (sum[i] < 0) sum[i] = 0;
      res.set(sum, o * n * n);
    }
    return { c: out, n, v: res };
  }

  function shrink({ c, n, v }) {
    const m = n / 2, out = new Float32Array(c * m * m);
    for (let k = 0, i = 0; k < c; k++) for (let r = 0; r < m; r++) for (let s = 0; s < m; s++, i++) {
      const p = (k * n + 2 * r) * n + 2 * s;
      out[i] = Math.max(v[p], v[p + 1], v[p + n], v[p + n + 1]);
    }
    return { c, n: m, v: out };
  }

  function grow({ c, n, v }) {
    const m = 2 * n, out = new Float32Array(c * m * m), last = n - 1;
    for (let k = 0, i = 0; k < c; k++) for (let r = 0; r < m; r++) {
      const y = Math.min(Math.max(r / 2 - 0.25, 0), last), y0 = Math.floor(y), y1 = Math.min(y0 + 1, last), fy = y - y0;
      for (let s = 0; s < m; s++, i++) {
        const x = Math.min(Math.max(s / 2 - 0.25, 0), last), x0 = Math.floor(x), x1 = Math.min(x0 + 1, last), fx = x - x0;
        const a = (k * n + y0) * n, b = (k * n + y1) * n;
        out[i] = (v[a + x0] * (1 - fx) + v[a + x1] * fx) * (1 - fy) + (v[b + x0] * (1 - fx) + v[b + x1] * fx) * fy;
      }
    }
    return { c, n: m, v: out };
  }

  function join(a, b) {
    const v = new Float32Array(a.v.length + b.v.length);
    v.set(a.v);
    v.set(b.v, a.v.length);
    return { c: a.c + b.c, n: a.n, v };
  }

  /* Turns every group of four channels into one channel on a grid twice as fine. */
  function shuffle({ c, n, v }) {
    const m = 2 * n, out = new Float32Array(c * n * n);
    for (let k = 0; k < c; k++) for (let r = 0; r < n; r++) for (let s = 0; s < n; s++)
      out[((k >> 2) * m + 2 * r + (k >> 1 & 1)) * m + 2 * s + (k & 1)] = Math.max(v[(k * n + r) * n + s], 0);
    return { c: c / 4, n: m, v: out };
  }

  function run(x) {
    const L = layers, two = (y, i) => conv(conv(y, L[i]), L[i + 1]);
    const a = two(x, 0), b = two(shrink(a), 2), c = two(shrink(b), 4);
    const d = two(join(grow(c), b), 6), e = two(join(grow(d), a), 8);
    const out = conv(conv(shuffle(conv(e, L[10], false)), L[11]), L[12], false);
    return out.v.map(t => 1 / (1 + Math.exp(-t)));
  }

  onmessage = ({ data }) => {
    if (data.layers) {
      layers = data.layers.map(l => ({ shape: l.shape, w: half(l.w), b: new Float32Array(l.b.buffer) }));
      return;
    }
    const start = performance.now(), v = Float32Array.from(data.input, t => t * 5 / 127);
    const map = run({ c: v.length / data.size ** 2, n: data.size, v });
    postMessage({ map, id: data.id, ms: performance.now() - start }, [map.buffer]);
  };
}

async function startDemo() {
  await script("data/network.js");
  const { show, edge, cut, places, layers } = Demo.net, size = show + 2 * edge, fine = 2 * show, metres = show * 10;
  const worker = new Worker(URL.createObjectURL(new Blob([`(${engine})()`], { type: "text/javascript" })));
  worker.postMessage({ layers: layers.map(l => ({ shape: l.shape, w: bytes(l.w), b: bytes(l.b) })) });
  const canvas = $("demo"), tint = document.createElement("canvas");
  tint.width = tint.height = fine;
  let now = null, chosen = 0;

  const get = i => Demo.places[i] ??= new Promise((resolve, reject) => {
    Demo.waiting[i] = resolve;
    script(`data/place${i + 1}.js`).catch(e => { delete Demo.places[i]; reject(e); });
  }).then(raw => {
    const image = document.createElement("canvas"), rgb = bytes(raw.image);
    image.width = image.height = show;
    const data = image.getContext("2d").createImageData(show, show);
    for (let p = 0; p < show * show; p++) {
      for (let k = 0; k < 3; k++) data.data[4 * p + k] = rgb[3 * p + k];
      data.data[4 * p + 3] = 255;
    }
    image.getContext("2d").putImageData(data, 0, 0);
    return { image, input: new Int8Array(bytes(raw.input).buffer), ponds: outline(raw.ponds) };
  });

  function draw() {
    if (!now) return;
    const [ctx] = prepare(canvas), k = canvas.width / metres, limit = +$("demo-cut").value / 100;
    ctx.setTransform(k, 0, 0, k, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(now.image, 0, 0, metres, metres);
    $("demo-cut-value").textContent = Math.round(100 * limit) + "%";
    if (now.map) {
      const t = tint.getContext("2d"), data = t.createImageData(fine, fine);
      for (let r = 0, i = 0; r < fine; r++) for (let c = 0; c < fine; c++, i += 4)
        if (now.map[(r + 2 * edge) * 2 * size + c + 2 * edge] > limit) data.data.set([79, 227, 245, 190], i);
      t.putImageData(data, 0, 0);
      ctx.drawImage(tint, 0, 0, metres, metres);
    }
    if ($("demo-ponds").checked) {
      ctx.strokeStyle = COLOUR.ponds;
      ctx.lineWidth = 1.6 / k * (window.devicePixelRatio || 1);
      ctx.stroke(now.ponds);
    }
  }

  async function choose(i) {
    chosen = i;
    now = null;
    $("demo-run").disabled = true;
    for (const [j, b] of [...$("demo-places").children].entries()) b.setAttribute("aria-pressed", j === i);
    $("demo-status").textContent = "Loading the satellite data…";
    try {
      const place = await get(i);
      if (chosen !== i) return;
      now = { ...place, map: null };
      $("demo-run").disabled = false;
      $("demo-status").textContent = "Ready. Nothing has been marked yet.";
      draw();
    } catch {
      $("demo-status").textContent = "This place did not load. Check your connection and choose it again.";
    }
  }

  worker.onmessage = ({ data }) => {
    if (data.id !== chosen || !now) return;
    now.map = data.map;
    $("demo-run").disabled = false;
    $("demo-status").textContent = `Done in ${(data.ms / 1000).toFixed(1)} seconds on your device.`;
    draw();
  };
  $("demo-run").onclick = () => {
    $("demo-run").disabled = true;
    $("demo-status").textContent = "Running…";
    worker.postMessage({ input: now.input, size, id: chosen });
  };
  $("demo-cut").value = Math.round(100 * cut);
  $("demo-cut").oninput = $("demo-ponds").onchange = draw;
  places.forEach((p, i) => {
    const b = document.createElement("button");
    b.textContent = `Place ${i + 1}`;
    b.title = `${p.lat}° N, ${p.lon}° E`;
    b.onclick = () => choose(i);
    $("demo-places").append(b);
  });
  new ResizeObserver(draw).observe(canvas);
  Demo.current = () => now;
  choose(0);
}

/* The data is only fetched when the visitor comes near the demo. */
new IntersectionObserver((seen, watch) => {
  if (!seen.some(e => e.isIntersecting)) return;
  watch.disconnect();
  startDemo().catch(() => { $("demo-status").textContent = "The demo did not load. Reload the page to try again."; });
}, { rootMargin: "600px" }).observe($("try"));
