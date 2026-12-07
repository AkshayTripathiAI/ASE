/* ASE research console - vanilla JS + SVG. All data comes from the Python server;
   nothing about the agent is simulated in the browser. */
"use strict";

const $ = (s) => document.querySelector(s);
const SVGNS = "http://www.w3.org/2000/svg";
const CTX_VARS = ["--ctx-0", "--ctx-1", "--ctx-2"];

function svg(tag, attrs = {}, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function svgText(parent, x, y, text, attrs = {}) {
  const t = svg("text", { x, y, ...attrs }, parent);
  t.textContent = text;
  return t;
}
function el(tag, attrs = {}, parent, text) {
  const e = document.createElement(tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
const css = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const fmt = (v, d = 3) => (isNum(v) ? v.toFixed(d) : "–");
const signed = (v, d = 3) => (isNum(v) ? (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d) : "–");
const pct = (v, d = 1) => (isNum(v) ? (v * 100).toFixed(d) + "%" : "–");
const niceMax = (v, floor) => {
  const m = Math.max(floor, v);
  const step = m <= 0.5 ? 0.1 : m <= 1 ? 0.25 : m <= 5 ? 1 : 5;
  return Math.ceil(m / step) * step;
};

/* Functional labels - mirror of ase/valence.py describe(). Shorthand, not feelings. */
function describe(v, a) {
  if (v > 0.1) return a > 0.35 ? "engaged" : "content";
  if (v < -0.1) return a > 0.35 ? "frustration-like" : "disappointment-like";
  return a > 0.35 ? "unsettled" : "settled";
}
const DESCRIBE_LONG = {
  "engaged": "outcomes better than expected, world volatile",
  "content": "things going as hoped",
  "frustration-like": "unexpected losses",
  "disappointment-like": "mildly worse than expected",
  "unsettled": "volatile but balanced",
  "settled": "predictable",
};

/* ------------------------------------------------------------------ state */
const URLP = new URLSearchParams(location.search);
if (["light", "dark"].includes(URLP.get("theme"))) document.documentElement.dataset.theme = URLP.get("theme");
const S = { run: null, d: null, t: 0, playing: false, mode: "sandbox", tl: null, lab: null };

/* ------------------------------------------------------------------ tooltip */
const tip = $("#tooltip");
function showTip(evt, head, rows) {
  tip.textContent = "";
  el("div", { class: "tt-head" }, tip, head);
  for (const r of rows) {
    const row = el("div", { class: "tt-row" }, tip);
    const key = el("span", { class: r.kind === "dot" ? "tt-dot" : r.kind === "line" ? "tt-key" : "" }, row);
    if (r.color) key.style.background = r.color;
    el("span", { class: "tt-name" }, row, r.name);
    el("b", {}, row, r.value);
  }
  tip.hidden = false;
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + w > innerWidth - 8) x = evt.clientX - w - pad;
  if (y + h > innerHeight - 8) y = evt.clientY - h - pad;
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}
const hideTip = () => { tip.hidden = true; };

/* ------------------------------------------------------------------ derive */
function derive(run) {
  const tr = run.trace, N = tr.length, win = 20;
  const rolling = [];
  let acc = 0;
  for (let i = 0; i < N; i++) {
    acc += tr[i].action === tr[i].best_arm ? 1 : 0;
    if (i >= win) acc -= tr[i - win].action === tr[i - win].best_arm ? 1 : 0;
    rolling.push(acc / Math.min(i + 1, win));
  }
  const blocks = [];
  for (let i = 0; i < N; i++) {
    const last = blocks[blocks.length - 1];
    if (last && last.context === tr[i].context && !tr[i].switched) last.end = i;
    else blocks.push({ start: i, end: i, context: tr[i].context, best: tr[i].best_arm });
  }
  const maxAbsV = Math.max(...tr.map((r) => Math.abs(r.valence)));
  const maxA = Math.max(...tr.map((r) => r.arousal));
  const hnorm = tr.map((r) => Math.sqrt(r.h.reduce((s, v) => s + v * v, 0)));
  return { N, rolling, blocks, maxAbsV, maxA, hnorm, nArms: run.config.n_arms, cue: run.config.cue_steps };
}

/* ------------------------------------------------------------------ tiles */
function renderTiles() {
  const root = $("#tiles");
  root.textContent = "";
  const s = S.run ? S.run.summary : null;
  const tiles = [
    ["Mean reward", s && fmt(s.mean_reward, 3), "best possible ≈ 0.80"],
    ["Chose best arm", s && pct(s.optimal_rate), "chance 25%"],
    ["Post-switch adaptation", s && pct(s.adaptation), "best arm, first 10 steps of a block"],
    ["Perturbation horizon", s && (isNum(s.perturbation_horizon) ? s.perturbation_horizon.toFixed(1) + " steps" : "–"), "0 = no persistent state"],
    ["Context held after cue", s && pct(s.context_decodability), "linear readout · chance 33%"],
    ["Self-model skill", s && signed(s.self_state_skill, 3), "vs “nothing changes” · > 0 = learned"],
  ];
  for (const [label, value, note] of tiles) {
    const t = el("div", { class: "tile" }, root);
    el("div", { class: "tile-label" }, t, label);
    el("div", { class: "tile-value" }, t, value || "–");
    el("div", { class: "tile-note" }, t, note);
  }
}

/* ------------------------------------------------------------------ timeline */
function buildTimeline() {
  const root = $("#timeline");
  root.textContent = "";
  if (!S.run) {
    el("p", { class: "sub" }, root, "Press Run to start the agent.");
    S.tl = null;
    return;
  }
  const tr = S.run.trace, d = S.d, N = d.N;
  const W = Math.max(480, root.clientWidth), L = 150, R = 12, pw = W - L - R;
  const bw = pw / N;
  const x = (t) => L + t * bw;                     // left edge of step t
  const xc = (t) => L + (t + 0.5) * bw;            // centre of step t
  const gap = 18;
  const rows = [];
  let y = 4;
  const addRow = (key, title, height, sub) => { rows.push({ key, title, sub, y, h: height }); y += height + gap; };
  addRow("ctx", "Hidden context", 26, "cue ticks below");
  addRow("act", "Choices", 4 * 10, "faint = no reward");
  addRow("val", "Valence", 72, "vs expectation");
  addRow("aro", "Arousal", 56, "recent surprise");
  addRow("rate", "Best-arm rate", 56, "rolling 20 · rule = chance");
  addRow("h", "Internal state h", 16 * 5, "red −1 · blue +1");
  const H = y + 14;
  const s = svg("svg", { width: W, height: H, role: "img",
    "aria-label": "Timeline of context, choices, valence, arousal, best-arm rate and internal state" }, root);
  const defs = svg("defs", {}, s);
  const clip = svg("clipPath", { id: "clipPlay" }, defs);
  const clipRect = svg("rect", { x: L, y: 0, width: 0, height: H }, clip);
  const g = svg("g", { "clip-path": "url(#clipPlay)" }, s);
  const ctxColor = CTX_VARS.map(css);
  const R_ = Object.fromEntries(rows.map((r) => [r.key, r]));

  // row titles (always visible)
  for (const r of rows) {
    svgText(s, 0, r.y + 12, r.title, { class: "row-title" });
    svgText(s, 0, r.y + 26, r.sub);
  }

  // context strip + cue ticks
  {
    const r = R_.ctx;
    for (const b of d.blocks) {
      const x0 = x(b.start), w = x(b.end + 1) - x0;
      svg("rect", { x: x0 + (b.start ? 1 : 0), y: r.y, width: Math.max(0.5, w - (b.start ? 1 : 0)), height: r.h - 6,
        rx: 3, fill: ctxColor[b.context] }, g);
      if (w > 30) svgText(g, x0 + 6, r.y + 14, "C" + b.context, { fill: "#ffffff", "font-weight": 600 });
    }
    tr.forEach((row, i) => {
      if (row.t_in_block < d.cue) svg("rect", { x: x(i), y: r.y + r.h - 4, width: Math.max(1, bw), height: 3, fill: css("--text-primary") }, g);
    });
  }

  // choices: 4 lanes, best-arm lane shaded per block, marks at chosen arm (full = rewarded)
  {
    const r = R_.act, lane = 10;
    for (let a = 0; a < d.nArms; a++) {
      svgText(s, L - 6, r.y + a * lane + 8, "arm " + a, { "font-size": 9, "text-anchor": "end" });
    }
    for (const b of d.blocks) {
      svg("rect", { x: x(b.start), y: r.y + b.best * lane, width: x(b.end + 1) - x(b.start), height: lane - 1, fill: css("--grid") }, g);
    }
    const mw = Math.max(1.2, bw * 0.7), series = css("--series");
    tr.forEach((row, i) => {
      svg("rect", { x: xc(i) - mw / 2, y: r.y + row.action * lane + 1, width: mw, height: lane - 3,
        fill: series, opacity: row.reward ? 1 : 0.3 }, g);
    });
  }

  // line rows
  const lineRow = (r, values, lo, hi, ticks, color) => {
    const yv = (v) => r.y + r.h - ((v - lo) / (hi - lo)) * r.h;
    for (const tv of ticks) {
      svg("line", { x1: L, x2: L + pw, y1: yv(tv), y2: yv(tv), class: tv === 0 && lo < 0 ? "axisline" : "gridline" }, s);
      svgText(s, L - 6, yv(tv) + 3, (tv > 0 && lo < 0 ? "+" : "") + tv, { "text-anchor": "end", "font-size": 10 });
    }
    let dpath = "";
    values.forEach((v, i) => { dpath += (i ? "L" : "M") + xc(i).toFixed(1) + "," + yv(v).toFixed(1); });
    svg("path", { d: dpath, class: "line", stroke: color }, g);
    return yv;
  };
  const vm = niceMax(d.maxAbsV * 1.1, 0.2);
  lineRow(R_.val, tr.map((r) => r.valence), -vm, vm, [-vm, 0, vm], css("--series"));
  const am = niceMax(d.maxA * 1.1, 0.5);
  lineRow(R_.aro, tr.map((r) => r.arousal), 0, am, [0, am], css("--series"));
  const yRate = lineRow(R_.rate, d.rolling, 0, 1, [0, 1], css("--series"));
  svg("line", { x1: L, x2: L + pw, y1: yRate(0.25), y2: yRate(0.25), class: "axisline", "stroke-dasharray": "0" }, s);

  // internal-state heatmap: one pixel per step, scaled into the row (diverging red-gray-blue)
  {
    const r = R_.h, dims = tr[0].h.length;
    const cv = document.createElement("canvas");
    cv.width = N; cv.height = dims;
    const cx = cv.getContext("2d"), img = cx.createImageData(N, dims);
    const neg = hexRgb(css("--div-neg")), mid = hexRgb(css("--div-mid")), pos = hexRgb(css("--div-pos"));
    for (let t = 0; t < N; t++) {
      for (let j = 0; j < dims; j++) {
        const v = Math.max(-1, Math.min(1, tr[t].h[j]));
        const c = v < 0 ? mix(mid, neg, -v) : mix(mid, pos, v);
        const k = (j * N + t) * 4;
        img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
      }
    }
    cx.putImageData(img, 0, 0);
    svg("image", { href: cv.toDataURL(), x: L, y: r.y, width: pw, height: r.h, preserveAspectRatio: "none",
      style: "image-rendering: pixelated" }, g);
  }

  const playhead = svg("line", { y1: 0, y2: H - 10, class: "playhead" }, s);
  const cross = svg("line", { y1: 0, y2: H - 10, class: "crosshair", visibility: "hidden" }, s);
  const hit = svg("rect", { x: L, y: 0, width: pw, height: H, fill: "transparent" }, s);
  hit.addEventListener("pointermove", (evt) => {
    const bb = s.getBoundingClientRect();
    const t = Math.max(0, Math.min(N - 1, Math.floor((evt.clientX - bb.left - L) / bw)));
    if (t > S.t) { cross.setAttribute("visibility", "hidden"); hideTip(); return; }
    cross.setAttribute("x1", xc(t)); cross.setAttribute("x2", xc(t));
    cross.setAttribute("visibility", "visible");
    timelineTip(evt, t);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  hit.addEventListener("click", (evt) => {
    const bb = s.getBoundingClientRect();
    setT(Math.max(0, Math.min(N - 1, Math.floor((evt.clientX - bb.left - L) / bw))));
  });
  S.tl = { clipRect, playhead, xc, x, L, bw };
}

function timelineTip(evt, t) {
  const r = S.run.trace[t], ctx = css(CTX_VARS[r.context]), series = css("--series");
  const ok = r.action === r.best_arm;
  showTip(evt, `Step ${t}${r.t_in_block < S.d.cue ? " · cue visible" : ""}`, [
    { kind: "dot", color: ctx, name: "Hidden context", value: "C" + r.context },
    { kind: "", name: "Chose arm", value: `${r.action} ${ok ? "✓ best" : "✗ best is " + r.best_arm}` },
    { kind: "", name: "Reward", value: String(r.reward) },
    { kind: "line", color: series, name: "Valence", value: signed(r.valence) },
    { kind: "line", color: series, name: "Arousal", value: fmt(r.arousal) },
    { kind: "line", color: series, name: "Best-arm rate", value: pct(S.d.rolling[t], 0) },
    { kind: "", name: "Temperature", value: fmt(r.temperature, 2) },
    { kind: "", name: "|h|", value: fmt(S.d.hnorm[t], 2) },
    { kind: "", name: "Functional label", value: describe(r.valence, r.arousal) },
  ]);
}

function hexRgb(hex) {
  const h = hex.replace("#", "");
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
}
const mix = (a, b, f) => a.map((v, i) => Math.round(v + (b[i] - v) * f));

/* ------------------------------------------------------------------ affect plane */
function renderAffect() {
  const root = $("#affect");
  root.textContent = "";
  if (!S.run) return;
  const tr = S.run.trace, d = S.d;
  const W = Math.max(260, root.clientWidth), H = 250, L = 36, B = 30, T = 8, R = 8;
  const pw = W - L - R, ph = H - T - B;
  const vm = niceMax(d.maxAbsV * 1.1, 0.3), am = niceMax(d.maxA * 1.1, 0.6);
  const X = (v) => L + ((v + vm) / (2 * vm)) * pw;
  const Y = (a) => T + ph - (a / am) * ph;
  const s = svg("svg", { width: W, height: H, role: "img", "aria-label": "Affect plane: valence by arousal" }, root);
  // frame + thresholds used by the functional labels
  for (const a of [0, am]) svg("line", { x1: L, x2: L + pw, y1: Y(a), y2: Y(a), class: a ? "gridline" : "axisline" }, s);
  svg("line", { x1: X(0), x2: X(0), y1: T, y2: T + ph, class: "gridline" }, s);
  for (const v of [-0.1, 0.1]) svg("line", { x1: X(v), x2: X(v), y1: T, y2: T + ph, class: "gridline" }, s);
  svg("line", { x1: L, x2: L + pw, y1: Y(0.35), y2: Y(0.35), class: "gridline" }, s);
  svgText(s, L + 4, T + 12, "frustration-like");
  svgText(s, L + pw - 4, T + 12, "engaged", { "text-anchor": "end" });
  svgText(s, L + 4, T + ph - 6, "disappointment-like");
  svgText(s, L + pw - 4, T + ph - 6, "content", { "text-anchor": "end" });
  svgText(s, X(-vm), H - 10, "−" + vm, { "font-size": 10 });
  svgText(s, X(0), H - 10, "valence", { "text-anchor": "middle" });
  svgText(s, X(vm), H - 10, "+" + vm, { "text-anchor": "end", "font-size": 10 });
  svgText(s, L - 6, Y(0) + 3, "0", { "text-anchor": "end", "font-size": 10 });
  svgText(s, L - 6, Y(am) + 3, String(am), { "text-anchor": "end", "font-size": 10 });
  svgText(s, 10, T + ph / 2, "arousal", { transform: `rotate(-90 10 ${T + ph / 2})`, "text-anchor": "middle" });

  const lo = Math.max(0, S.t - 79), pts = [];
  for (let i = lo; i <= S.t; i++) pts.push(i);
  let dpath = "";
  pts.forEach((i, k) => { dpath += (k ? "L" : "M") + X(tr[i].valence).toFixed(1) + "," + Y(tr[i].arousal).toFixed(1); });
  svg("path", { d: dpath, fill: "none", stroke: css("--axis"), "stroke-width": 1 }, s);
  const surface = css("--surface-1");
  pts.forEach((i, k) => {
    const last = i === S.t;
    svg("circle", { cx: X(tr[i].valence), cy: Y(tr[i].arousal), r: last ? 6 : 3,
      fill: css(CTX_VARS[tr[i].context]), opacity: last ? 1 : 0.25 + 0.6 * (k / pts.length),
      stroke: last ? surface : "none", "stroke-width": 2 }, s);
  });
  // nearest-point hover
  const hit = svg("rect", { x: L, y: T, width: pw, height: ph, fill: "transparent" }, s);
  hit.addEventListener("pointermove", (evt) => {
    const bb = s.getBoundingClientRect(), mx = evt.clientX - bb.left, my = evt.clientY - bb.top;
    let best = null, bd = 24 * 24;
    for (const i of pts) {
      const dx = X(tr[i].valence) - mx, dy = Y(tr[i].arousal) - my, dd = dx * dx + dy * dy;
      if (dd <= bd) { bd = dd; best = i; }
    }
    if (best == null) return hideTip();
    const r = tr[best];
    showTip(evt, `Step ${best}`, [
      { kind: "dot", color: css(CTX_VARS[r.context]), name: "Context", value: "C" + r.context },
      { kind: "", name: "Valence", value: signed(r.valence) },
      { kind: "", name: "Arousal", value: fmt(r.arousal) },
      { kind: "", name: "Label", value: describe(r.valence, r.arousal) },
    ]);
  });
  hit.addEventListener("pointerleave", hideTip);

  const leg = $("#affectLegend");
  leg.textContent = "";
  [0, 1, 2].forEach((c) => {
    const k = el("span", { class: "key" }, leg);
    el("span", { class: "dot" }, k).style.background = css(CTX_VARS[c]);
    k.appendChild(document.createTextNode("Context C" + c));
  });
  const k = el("span", { class: "key" }, leg);
  k.appendChild(document.createTextNode("Large dot = playhead"));
}

/* ------------------------------------------------------------------ self-report */
function renderReport() {
  const root = $("#report");
  root.textContent = "";
  if (!S.run) { el("p", { class: "sub" }, root, "No run yet."); return; }
  const r = S.run.trace[S.t];
  const add = (k, label, nums) => {
    const row = el("div", { class: "row" }, root);
    el("div", { class: "k" }, row, k);
    const v = el("div", {}, row);
    el("div", { class: "label" }, v, label);
    el("div", { class: "nums" }, v, nums);
  };
  const m = describe(r.valence, r.arousal);
  add("Measured state", `${m}`, `valence ${signed(r.valence)} · arousal ${fmt(r.arousal)} · ${DESCRIBE_LONG[m]}`);
  if (r.self_pred && S.run.config.self_model) {
    const [pv, pa] = r.self_pred, f = describe(pv, Math.max(0, pa));
    add("Self-model said", f, `forecast a step earlier: valence ${signed(pv)} · arousal ${fmt(Math.max(0, pa))} · error ${fmt(Math.abs(pv - r.valence), 3)}`);
  } else {
    add("Self-model said", "–", S.run.config.self_model ? "no forecast yet (first step)" : "self-model ablated");
  }
  add("Preferring", `arm ${r.action}`, r.action === r.best_arm ? "the best arm for this context" : `best arm is ${r.best_arm}`);
  el("p", { class: "caveat" }, root,
    "Labels are shorthand for regions of the valence/arousal plane, produced by fixed rules. They describe variables, not feelings.");
}

/* ------------------------------------------------------------------ line chart (perturbation) */
function lineChart(root, series, { xLabel, yLabel, yMax = 1, legendEl } = {}) {
  root.textContent = "";
  if (legendEl) legendEl.textContent = "";
  if (!series.length || !series[0].values.length) { el("p", { class: "sub" }, root, "No data."); return; }
  const W = Math.max(240, root.clientWidth), H = 170, L = 34, R = 14, T = 8, B = 28;
  const pw = W - L - R, ph = H - T - B, n = series[0].values.length;
  const X = (i) => L + (i / (n - 1)) * pw, Y = (v) => T + ph - (Math.min(v, yMax) / yMax) * ph;
  const s = svg("svg", { width: W, height: H, role: "img", "aria-label": yLabel + " by " + xLabel }, root);
  for (const v of [0, yMax / 2, yMax]) {
    svg("line", { x1: L, x2: L + pw, y1: Y(v), y2: Y(v), class: v ? "gridline" : "axisline" }, s);
    svgText(s, L - 6, Y(v) + 3, String(v), { "text-anchor": "end", "font-size": 10 });
  }
  for (const i of [0, Math.floor((n - 1) / 2), n - 1]) svgText(s, X(i), H - 12, "t+" + (i + 1), { "text-anchor": "middle", "font-size": 10 });
  svgText(s, L + pw / 2, H, xLabel, { "text-anchor": "middle", "font-size": 10 });
  for (const se of series) {
    let d = "";
    se.values.forEach((v, i) => { d += (i ? "L" : "M") + X(i).toFixed(1) + "," + Y(v ?? 0).toFixed(1); });
    svg("path", { d, class: "line", stroke: se.color }, s);
    if (series.length > 1) {
      // first series labelled at its start, second at its end (curves converge near 0)
      const first = se === series[0], i = first ? 0 : n - 1, v = se.values[i] ?? 0;
      svgText(s, X(i) + (first ? 6 : 0), Y(v) - 6, se.name,
        { class: "t-primary", "font-size": 11, "text-anchor": first ? "start" : "end" });
    }
  }
  const cross = svg("line", { y1: T, y2: T + ph, class: "crosshair", visibility: "hidden" }, s);
  const hit = svg("rect", { x: L, y: T, width: pw, height: ph, fill: "transparent" }, s);
  hit.addEventListener("pointermove", (evt) => {
    const bb = s.getBoundingClientRect();
    const i = Math.max(0, Math.min(n - 1, Math.round(((evt.clientX - bb.left - L) / pw) * (n - 1))));
    cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i)); cross.setAttribute("visibility", "visible");
    showTip(evt, `${i + 1} step${i ? "s" : ""} after the nudge`,
      series.map((se) => ({ kind: "line", color: se.color, name: se.name, value: fmt(se.values[i], 4) })));
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  if (legendEl && series.length > 1) {
    for (const se of series) {
      const k = el("span", { class: "key" }, legendEl);
      el("span", { class: "lkey" }, k).style.background = se.color;
      k.appendChild(document.createTextNode(se.name));
    }
  }
}

function renderPert() {
  if (!S.run) { $("#pert").textContent = ""; return; }
  const p = S.run.perturbation;
  lineChart($("#pert"), [{ name: "distance remaining", values: p.curve || [], color: css("--series") }],
    { xLabel: "steps after nudge (1.0 = undiminished)", yLabel: "distance remaining" });
  const note = el("p", { class: "sub" }, $("#pert"),
    isNum(p.horizon) ? `Horizon ${p.horizon.toFixed(1)} steps until under 1% of the nudge.` : "Run too short to measure.");
  note.style.marginTop = "6px";
}

/* ------------------------------------------------------------------ identity */
async function renderIdentity() {
  const root = $("#identity");
  root.textContent = "";
  const kv = (k, v) => { el("div", { class: "k" }, root, k); el("div", { class: "v" }, root, v); };
  if (S.mode === "sandbox") {
    kv("Mode", "Sandbox");
    kv("Persistence", "none: each run is a new agent");
    if (S.run && S.run.halted) kv("Welfare", "HALTED: " + S.run.halted);
    return;
  }
  try {
    const info = await (await fetch("/api/agent")).json();
    kv("Mode", "Persistent agent");
    if (!info.exists) { kv("Agent", "none yet: Run creates one"); return; }
    kv("Agent id", info.identity.agent_id);
    kv("Born", new Date(info.identity.created_at * 1000).toLocaleString());
    kv("Sessions lived", String(info.identity.sessions));
    kv("Lifetime episodes", String(info.episodes));
    if (S.run && S.run.persistent) kv("This session", S.run.resumed ? "resumed previous state" : "first session");
    if (S.run && S.run.halted) kv("Welfare", "HALTED: " + S.run.halted);
  } catch (e) { kv("Agent", "unavailable"); }
}

/* ------------------------------------------------------------------ data table */
function renderStepTable() {
  const tb = $("#stepTable");
  tb.textContent = "";
  if (!S.run) return;
  const head = el("tr", {}, el("thead", {}, tb));
  const cols = ["t", "context", "cue", "best arm", "action", "reward", "valence", "arousal", "label", "temp", "self-model valence"];
  cols.forEach((c) => el("th", {}, head, c));
  const body = el("tbody", {}, tb);
  for (const r of S.run.trace) {
    const tr = el("tr", {}, body);
    [r.t, "C" + r.context, r.t_in_block < S.d.cue ? "yes" : "", r.best_arm, r.action, r.reward,
      signed(r.valence), fmt(r.arousal), describe(r.valence, r.arousal), fmt(r.temperature, 2),
      r.self_pred ? signed(r.self_pred[0]) : "–"].forEach((v) => el("td", {}, tr, String(v)));
  }
}

/* ------------------------------------------------------------------ playback */
function setT(t, fromScrub = false) {
  if (!S.run) return;
  S.t = Math.max(0, Math.min(S.d.N - 1, t));
  if (!fromScrub) $("#scrub").value = S.t;
  $("#tLabel").textContent = `t = ${S.t} / ${S.d.N - 1}`;
  if (S.tl) {
    S.tl.clipRect.setAttribute("width", S.tl.x(S.t + 1) - S.tl.L);
    S.tl.playhead.setAttribute("x1", S.tl.xc(S.t));
    S.tl.playhead.setAttribute("x2", S.tl.xc(S.t));
  }
  renderAffect();
  renderReport();
}

let lastFrame = 0, carry = 0;
function frame(ts) {
  if (!S.playing) return;
  const dt = lastFrame ? (ts - lastFrame) / 1000 : 0;
  lastFrame = ts;
  carry += dt * Number($("#speed").value);
  const adv = Math.floor(carry);
  if (adv > 0) {
    carry -= adv;
    if (S.t + adv >= S.d.N - 1) { setT(S.d.N - 1); setPlaying(false); return; }
    setT(S.t + adv);
  }
  requestAnimationFrame(frame);
}
function setPlaying(on) {
  if (!S.run) return;
  if (on && S.t >= S.d.N - 1) setT(0);
  S.playing = on;
  $("#playBtn").textContent = on ? "❚❚" : "▶";
  $("#playBtn").setAttribute("aria-label", on ? "Pause" : "Play");
  if (on) { lastFrame = 0; carry = 0; requestAnimationFrame(frame); }
}

/* ------------------------------------------------------------------ run */
function renderAllRun() {
  renderTiles();
  buildTimeline();
  renderPert();
  setT(S.t);
}

async function doRun() {
  const btn = $("#runBtn"), status = $("#status");
  const payload = { steps: +$("#steps").value, seed: +$("#seed").value, persistent: S.mode === "persistent" };
  document.querySelectorAll("[data-comp]").forEach((c) => { payload[c.dataset.comp] = c.checked; });
  btn.disabled = true;
  setPlaying(false);
  status.className = "status";
  status.textContent = "Running the agent…";
  document.querySelector("#tab-run .grid").style.opacity = S.run ? 0.5 : 1;
  try {
    const res = await fetch("/api/run", { method: "POST", body: JSON.stringify(payload) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    S.run = data;
    S.d = derive(data);
    S.t = 0;
    $("#scrub").max = S.d.N - 1;
    const off = ["recurrence", "memory", "valence", "self_model"].filter((c) => !data.config[c]);
    status.textContent = `${S.d.N} steps · seed ${data.config.seed} · ablated: ${off.join(", ").replace("_", "-") || "none"}` +
      (data.persistent ? ` · persistent agent, ${data.resumed ? "resumed" : "new"}` : " · sandbox") +
      (data.halted ? " · WELFARE HALT: " + data.halted : "");
    renderAllRun();
    renderStepTable();
    renderIdentity();
    if (URLP.get("t") === "end") setT(S.d.N - 1); else setPlaying(true);
  } catch (e) {
    status.className = "status error";
    status.textContent = "Run failed: " + e.message;
  } finally {
    btn.disabled = false;
    document.querySelector("#tab-run .grid").style.opacity = 1;
  }
}

/* ------------------------------------------------------------------ ablation lab */
const METRICS = {
  mean_reward: { label: "Mean reward", f: (v) => fmt(v, 3) },
  optimal_rate: { label: "Chose best arm", f: (v) => pct(v) },
  adaptation: { label: "Post-switch adaptation", f: (v) => pct(v) },
  perturbation_horizon: { label: "Perturbation horizon (steps)", f: (v) => fmt(v, 1) },
  context_decodability: { label: "Context held after cue", f: (v) => pct(v) },
  integration_proxy: { label: "Integration proxy (not IIT Φ)", f: (v) => fmt(v, 3) },
  self_state_skill: { label: "Self-model skill: state", f: (v) => signed(v, 3) },
  self_valence_skill: { label: "Self-model skill: affect", f: (v) => signed(v, 3) },
};
function verdict(m) {
  if (m.diff == null) return { text: "reference", cls: "none" };
  const up = m.higher >= m.lower, p = up ? m.p_higher : m.p_lower, dir = up ? "higher" : "lower";
  const arrow = up ? "▲" : "▼";
  const counts = `${up ? m.higher : m.lower}/${m.higher + m.lower + m.ties} seeds ${dir}`;
  if (m.higher === m.lower) return { text: "no difference", cls: "none", counts, p: 1 };
  if (p < 0.05) return { text: `${arrow} clearly ${dir}`, cls: "sig", counts, p };
  if (p < 0.2) return { text: `${arrow} trend ${dir}`, cls: "trend", counts, p };
  return { text: "no clear difference", cls: "none", counts, p };
}

function renderLabBars() {
  const root = $("#labBars");
  root.textContent = "";
  if (!S.lab) { el("p", { class: "sub" }, root, "No results yet."); return; }
  const key = $("#labMetric").value, M = METRICS[key];
  $("#labTitle").textContent = M.label + ", by ablation";
  $("#labSub").textContent = `Mean across ${S.lab.seeds} seeds × ${S.lab.steps} steps; whiskers ±1 SD. Hover a bar for per-seed detail.`;
  const rows = S.lab.conditions.map((c) => ({ name: c.name, m: c.metrics[key] }));
  const vals = rows.flatMap((r) => [(r.m.mean ?? 0) - r.m.sd, (r.m.mean ?? 0) + r.m.sd, 0]);
  const lo = Math.min(...vals), hi = Math.max(...vals), span = hi - lo || 1;
  const W = Math.max(400, root.clientWidth), L = 120, R = 70, rowH = 38, barH = 20, T = 6;
  const H = T + rows.length * rowH + 22, pw = W - L - R;
  const X = (v) => L + ((v - lo) / span) * pw;
  const s = svg("svg", { width: W, height: H, role: "img", "aria-label": M.label + " by ablation" }, root);
  svg("line", { x1: X(0), x2: X(0), y1: T, y2: H - 22, class: "axisline" }, s);
  svgText(s, X(lo), H - 6, M.f(lo), { "font-size": 10 });
  svgText(s, X(hi), H - 6, M.f(hi), { "text-anchor": "end", "font-size": 10 });
  const color = css("--series"), ink = css("--text-primary");
  rows.forEach((r, i) => {
    const yc = T + i * rowH + rowH / 2, mean = r.m.mean ?? 0;
    svgText(s, 0, yc + 4, r.name, { class: "t-primary", "font-size": 12 });
    const x0 = X(0), x1 = X(mean), left = Math.min(x0, x1), w = Math.abs(x1 - x0);
    const g = svg("g", {}, s);
    if (w > 0) {
      svg("rect", { x: left, y: yc - barH / 2, width: w, height: barH, rx: Math.min(4, w / 2), fill: color }, g);
      // square the baseline end so only the data end is rounded
      const sq = Math.min(4, w);
      svg("rect", { x: mean >= 0 ? x0 : x0 - sq, y: yc - barH / 2, width: sq, height: barH, fill: color }, g);
    }
    svg("line", { x1: X(mean - r.m.sd), x2: X(mean + r.m.sd), y1: yc, y2: yc, stroke: ink, "stroke-width": 1 }, g);
    for (const e of [mean - r.m.sd, mean + r.m.sd]) svg("line", { x1: X(e), x2: X(e), y1: yc - 5, y2: yc + 5, stroke: ink, "stroke-width": 1 }, g);
    const lx = Math.max(X(mean + r.m.sd), x1) + 6;
    svgText(s, lx, yc + 4, M.f(r.m.mean), { class: "t-primary", "font-size": 11 });
    const hit = svg("rect", { x: 0, y: yc - rowH / 2, width: W, height: rowH, fill: "transparent", tabindex: 0 }, s);
    const tipFor = (evt) => {
      const v = verdict(r.m);
      const items = [{ kind: "", name: "Mean", value: M.f(r.m.mean) }, { kind: "", name: "SD", value: fmt(r.m.sd, 3) }];
      if (r.m.diff != null) {
        items.push({ kind: "", name: "vs full", value: signed(r.m.diff, 3) });
        items.push({ kind: "", name: "Verdict", value: v.text });
        items.push({ kind: "", name: "Seeds", value: v.counts });
        items.push({ kind: "", name: "Sign test p", value: fmt(v.p, 3) });
      }
      items.push({ kind: "", name: "Per seed", value: r.m.per_seed.map((x) => (isNum(x) ? x.toFixed(2) : "–")).join(" ") });
      showTip(evt, r.name, items);
      g.style.opacity = 0.8;
    };
    hit.addEventListener("pointermove", tipFor);
    hit.addEventListener("focus", () => { const bb = hit.getBoundingClientRect(); tipFor({ clientX: bb.left + L, clientY: bb.top }); });
    const leave = () => { hideTip(); g.style.opacity = 1; };
    hit.addEventListener("pointerleave", leave);
    hit.addEventListener("blur", leave);
  });
}

function renderLabTable() {
  const tb = $("#labTable");
  tb.textContent = "";
  if (!S.lab) return;
  const head = el("tr", {}, el("thead", {}, tb));
  el("th", {}, head, "condition");
  Object.values(METRICS).forEach((m) => el("th", {}, head, m.label));
  const body = el("tbody", {}, tb);
  for (const c of S.lab.conditions) {
    const tr = el("tr", {}, body);
    el("td", {}, tr, c.name);
    for (const k of Object.keys(METRICS)) {
      const m = c.metrics[k], td = el("td", {}, tr);
      el("div", {}, td, `${METRICS[k].f(m.mean)} ± ${fmt(m.sd, 3)}`);
      if (m.diff != null) {
        const v = verdict(m);
        el("div", { class: "verdict " + v.cls }, td, `${v.text}${v.p != null && v.p < 0.2 ? " · p=" + fmt(v.p, 3) : ""}`);
      }
    }
  }
}

function renderLabPert() {
  if (!S.lab) { $("#labPert").textContent = ""; return; }
  lineChart($("#labPert"), [
    { name: "recurrent", values: S.lab.curves.recurrent, color: css("--series") },
    { name: "feed-forward", values: S.lab.curves["feed-forward"], color: css("--series-2") },
  ], { xLabel: "steps after nudge", yLabel: "distance remaining", legendEl: $("#labPertLegend") });
}

function renderLab() { renderLabBars(); renderLabTable(); renderLabPert(); }

async function doLab() {
  const btn = $("#labRun"), status = $("#labStatus");
  const seeds = +$("#labSeeds").value, steps = +$("#labSteps").value;
  btn.disabled = true;
  status.className = "status";
  const est = Math.round(seeds * 6 * steps / 800 * 0.9 + 2);
  status.textContent = `Running 6 conditions × ${seeds} seeds × ${steps} steps (about ${est}s)…`;
  document.querySelector("#tab-lab .grid").style.opacity = S.lab ? 0.5 : 1;
  const t0 = performance.now();
  try {
    const res = await fetch("/api/ablation", { method: "POST", body: JSON.stringify({ seeds, steps }) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    S.lab = data;
    status.textContent = `Done in ${((performance.now() - t0) / 1000).toFixed(1)}s · ${data.seeds} seeds × ${data.steps} steps · exploratory`;
    renderLab();
  } catch (e) {
    status.className = "status error";
    status.textContent = "Ablation failed: " + e.message;
  } finally {
    btn.disabled = false;
    document.querySelector("#tab-lab .grid").style.opacity = 1;
  }
}

/* ------------------------------------------------------------------ wiring */
function init() {
  const sel = $("#labMetric");
  for (const [k, m] of Object.entries(METRICS)) el("option", { value: k }, sel, m.label);
  sel.addEventListener("change", renderLabBars);

  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => { x.classList.toggle("is-active", x === b); x.setAttribute("aria-selected", x === b); });
    $("#tab-run").hidden = b.dataset.tab !== "run";
    $("#tab-lab").hidden = b.dataset.tab !== "lab";
    hideTip();
    if (b.dataset.tab === "lab") renderLab(); else if (S.run) renderAllRun();
  }));

  document.querySelectorAll("#mode button").forEach((b) => b.addEventListener("click", () => {
    S.mode = b.dataset.mode;
    document.querySelectorAll("#mode button").forEach((x) => x.classList.toggle("is-on", x === b));
    $("#resetBtn").hidden = S.mode !== "persistent";
    renderIdentity();
  }));
  $("#resetBtn").addEventListener("click", async () => {
    if (!confirm("Erase the persistent agent's identity, state and memories? This cannot be undone.")) return;
    await fetch("/api/reset", { method: "POST", body: "{}" });
    $("#status").textContent = "Persistent agent erased.";
    renderIdentity();
  });

  $("#runBtn").addEventListener("click", doRun);
  $("#labRun").addEventListener("click", doLab);
  $("#playBtn").addEventListener("click", () => setPlaying(!S.playing));
  $("#scrub").addEventListener("input", (e) => { setPlaying(false); setT(+e.target.value, true); });

  $("#themeToggle").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    rerender();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rerender);

  let rt, lastW = document.body.clientWidth;
  new ResizeObserver(() => {
    const w = document.body.clientWidth;
    if (w === lastW) return;  // only width changes need a re-layout
    lastW = w;
    clearTimeout(rt);
    rt = setTimeout(rerender, 120);
  }).observe(document.body);

  renderTiles();
  buildTimeline();
  renderReport();
  renderIdentity();
  renderLab();
  doRun();
  if (URLP.get("tab") === "lab") {
    document.querySelector('.tab[data-tab="lab"]').click();
    if (URLP.get("seeds")) { $("#labSeeds").value = URLP.get("seeds"); doLab(); }
  }
}

function rerender() {
  if (!$("#tab-run").hidden) { if (S.run) renderAllRun(); }
  else renderLab();
}

init();
