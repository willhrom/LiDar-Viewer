// The live range chart: beams, alarm, movement and statistics.
import * as session from "./session.js";
import * as zones from "./watch.js";
import { $, app, download, fit, long, parseLength, readout, send, small, speed, toast } from "./util.js";

const COLORS = ["#a3195b", "#b06a00", "#1c6f8c"], GLOWS = ["#ff7db4", "#ffc05c", "#6fd3ee"];
const RINGS = { m: [0.25, 0.5, 1, 2, 3], ft: [0.3048, 0.6096, 1.2192, 1.8288, 3.048] };
const wrap = d => ((d + 540) % 360) - 180, rad = Math.PI / 180;
const median = v => { const s = [...v].sort((a, b) => a - b); return s.length ? s[s.length >> 1] : NaN; };

let turns = [], now = null, frozen = false, reach = 4, dirty = true, beams = [], auto = true;
let still = null, clear = null, learning = null, movers = [], nextMover = 1, beepAt = 0, sound = null;
export const isFrozen = () => frozen;

export function reset() { turns = []; now = null; frozen = false; auto = true; $("freeze").textContent = "Freeze"; forget(); dirty = true; }
function forget() { still = null; learning = []; movers = []; zones.forget(); }

function across(turn, bearing, width = 0.8) {   // the distance in one direction
  const d = [];
  for (let i = 0; i < turn.n; i++) if (Math.abs(wrap(turn.a[i] - bearing)) <= width) d.push(turn.d[i]);
  return median(d);
}
export function take(bytes, when = performance.now()) {
  if (frozen) return;
  const v = new Uint16Array(bytes.buffer, 0, bytes.length >> 1), n = v.length >> 1;
  const t = { n, a: new Float32Array(n), d: new Float32Array(n), at: when };
  for (let i = 0; i < n; i++) { t.a[i] = v[2 * i] / 64; t.d[i] = v[2 * i + 1] / 1000; }
  if (!n) return;
  now = t; turns.push(t); if (turns.length > 40) turns.shift();
  t.near = 0; t.far = 0;
  for (let i = 0; i < n; i++) { if (t.d[i] < t.d[t.near]) t.near = i; if (t.d[i] > t.d[t.far]) t.far = i; }
  if (auto) {
    const sorted = Float32Array.from(t.d).sort(), want = Math.min(13, Math.max(1, sorted[Math.floor(n * 0.98)] * 1.12));
    reach = turns.length < 3 ? want : reach + (want - reach) * 0.08;
  }
  for (const b of beams) {
    const d = across(t, b.bearing);
    b.now = d; b.behind = across(t, b.bearing + 180);
    if (isFinite(d)) { b.log.push([t.at, d]); if (b.log.length > 200) b.log.shift(); }
  }
  watch(t); alarm(t); dirty = true;
}

function stats(b) {
  const v = b.log.slice(-50).map(p => p[1]); if (v.length < 3) return null;
  const mean = v.reduce((s, x) => s + x, 0) / v.length;
  const recent = b.log.slice(-10), t0 = recent[0][0]; let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const [t, d] of recent) { const x = (t - t0) / 1000; sx += x; sy += d; sxx += x * x; sxy += x * d; }
  const bottom = recent.length * sxx - sx * sx;
  return { mean, spread: Math.sqrt(v.reduce((s, x) => s + (x - mean) ** 2, 0) / (v.length - 1)),
    low: Math.min(...v), high: Math.max(...v), rate: bottom > 1e-6 ? (recent.length * sxy - sx * sy) / bottom : 0 };
}

// Movement: learn how far each direction normally reaches, then flag anything nearer.
function watch(t) {
  if (!$("motion").checked) return;
  if (!still) {
    learning.push(t);
    if (learning.length >= 25) {
      still = new Float32Array(360).fill(NaN);
      const bins = Array.from({ length: 360 }, () => []);
      for (const turn of learning) for (let i = 0; i < turn.n; i++) bins[Math.floor(turn.a[i]) % 360].push(turn.d[i]);
      bins.forEach((b, i) => { if (b.length > 5) still[i] = b.sort((x, y) => x - y)[Math.floor(b.length * 0.25)]; });
      learning = []; clear = new Uint8Array(360);
    }
    return;
  }
  // Someone who stood still while it was learning becomes part of the room. Once they
  // leave, that direction keeps reading farther, so believe it after two seconds.
  const nearest = new Float32Array(360).fill(Infinity);
  for (let i = 0; i < t.n; i++) { const b = Math.floor(t.a[i]) % 360; nearest[b] = Math.min(nearest[b], t.d[i]); }
  for (let b = 0; b < 360; b++) if (isFinite(nearest[b])) {
    clear[b] = !(nearest[b] <= still[b] + 0.25) ? clear[b] + 1 : 0; if (clear[b] > 20) { still[b] = nearest[b]; clear[b] = 0; }
  }
  const hits = [];
  for (let i = 0; i < t.n; i++) {
    const b = Math.floor(t.a[i]) % 360, usual = Math.min(...[-1, 0, 1].map(k => still[(b + k + 360) % 360]).filter(isFinite));
    if (isFinite(usual) && t.d[i] < usual - Math.max(0.12, usual * 0.03)) hits.push([t.d[i] * Math.sin(t.a[i] * rad), t.d[i] * Math.cos(t.a[i] * rad)]);
  }
  const groups = [];
  for (const h of hits) {
    const near = groups.filter(g => g.some(p => Math.hypot(p[0] - h[0], p[1] - h[1]) < 0.3));
    const joined = [h, ...near.flat()];
    for (const g of near) groups.splice(groups.indexOf(g), 1);
    groups.push(joined);
  }
  const seen = groups.filter(g => g.length >= 3).map(g => ({ x: g.reduce((s, p) => s + p[0], 0) / g.length, y: g.reduce((s, p) => s + p[1], 0) / g.length }));
  for (const m of movers) m.found = false;
  for (const s of seen) {
    let best = null, gap = 0.7;
    for (const m of movers) { const d = Math.hypot(m.x - s.x, m.y - s.y); if (!m.found && d < gap) { gap = d; best = m; } }
    if (!best) { best = { id: nextMover++, trail: [], vx: 0, vy: 0, x: s.x, y: s.y, at: t.at, count: 0 }; movers.push(best); }
    const dt = Math.max(0.03, (t.at - best.at) / 1000);
    if (best.count) { best.vx += ((s.x - best.x) / dt - best.vx) * 0.25; best.vy += ((s.y - best.y) / dt - best.vy) * 0.25; }
    Object.assign(best, { x: s.x, y: s.y, at: t.at, found: true, count: best.count + 1 });
    best.trail.push([s.x, s.y]); if (best.trail.length > 60) best.trail.shift();
  }
  movers = movers.filter(m => t.at - m.at < 900);
  zones.follow(shownMovers(), t.at);
}
const shownMovers = () => movers.filter(m => m.count > 3);

function alarm(t) {
  const limit = +$("alarmAt").value, d = t.d[t.near];
  t.alarm = $("alarm").checked && d < limit;
  if (!t.alarm || !$("sound").checked || document.body.dataset.stage !== "chart" || !sound) return;
  const wait = 90 + 700 * Math.max(0, d / limit);       // faster as things get closer
  if (t.at - beepAt < wait) return;
  beepAt = t.at;
  const o = sound.createOscillator(), g = sound.createGain(), s = sound.currentTime;
  o.frequency.value = 880; g.gain.setValueAtTime(0.12, s); g.gain.exponentialRampToValueAtTime(0.001, s + 0.07);
  o.connect(g).connect(sound.destination); o.start(s); o.stop(s + 0.08);
}

// Drawing ----------------------------------------------------------------
function view(w, h) { return { x: w / 2, y: (h - 60) / 2, k: Math.min(w, h - 60) / 2 / reach * 0.94 }; }

export function draw(slice) {
  if (!dirty) return;
  dirty = false;
  const [c, w, h] = fit($("chart")), v = view(w, h);
  c.fillStyle = "#12304a"; c.fillRect(0, 0, w, h);
  const at = (a, d) => [v.x + Math.sin(a * rad) * d * v.k, v.y - Math.cos(a * rad) * d * v.k];
  if (now) {                                            // open water: what the beam passed through
    c.beginPath(); c.moveTo(v.x, v.y); let last = null;
    for (let i = 0; i < now.n; i++) {
      if (last !== null && now.a[i] - last > 6) c.lineTo(v.x, v.y);
      c.lineTo(...at(now.a[i], now.d[i])); last = now.a[i];
    }
    c.closePath(); c.fillStyle = "#1b4866"; c.fill();
  }
  const step = RINGS[app.units].find(s => reach / s <= 6) || RINGS[app.units].at(-1);
  c.lineWidth = 1; c.font = "13px Barlow"; c.textBaseline = "middle";
  for (let r = step; r < Math.hypot(w, h) / v.k; r += step) {
    c.strokeStyle = "#7fa9b338"; c.beginPath(); c.arc(v.x, v.y, r * v.k, 0, 7); c.stroke();
    if (r * v.k < h / 2 - 20) { c.fillStyle = "#a9c3cc"; c.textAlign = "left"; c.fillText(app.units === "ft" ? `${Math.round(r / 0.3048)} ft` : `${r} m`, v.x + 5, v.y - r * v.k + 10); }
  }
  c.strokeStyle = "#7fa9b340";
  for (let a = 0; a < 360; a += 30) { c.beginPath(); c.moveTo(...at(a, step)); c.lineTo(...at(a, 40)); c.stroke(); }
  c.fillStyle = "#a9c3cc"; c.textAlign = "center";
  const edge = Math.min(w, h - 60) / 2 - 12;
  for (let a = 0; a < 360; a += 30) c.fillText(a + "°", v.x + Math.sin(a * rad) * edge, v.y - Math.cos(a * rad) * edge);

  if ($("trails").checked && !slice) {
    c.fillStyle = "#7fd0c055";
    for (const t of turns.slice(0, -1)) for (let i = 0; i < t.n; i++) { const p = at(t.a[i], t.d[i]); c.fillRect(p[0] - 1, p[1] - 1, 2, 2); }
  }
  if (now) {
    const limit = $("alarm").checked && !slice ? +$("alarmAt").value : 0;
    if (limit) { c.strokeStyle = now.alarm ? "#ff7db4" : "#ff7db488"; c.setLineDash([7, 6]); c.lineWidth = now.alarm ? 3 : 1.5; c.beginPath(); c.arc(v.x, v.y, limit * v.k, 0, 7); c.stroke(); c.setLineDash([]); }
    for (let i = 0; i < now.n; i++) {
      const p = at(now.a[i], now.d[i]), hot = now.d[i] < limit;
      c.fillStyle = hot ? "#ff7db4" : "#f7f2e4"; c.fillRect(p[0] - 1.6, p[1] - 1.6, 3.2, 3.2);
    }
  }
  if (!slice) zones.draw(c, p => [v.x + p[0] * v.k, v.y - p[1] * v.k], v.k, tag);
  if (!slice && now) {
    const p = at(now.a[now.near], now.d[now.near]);
    c.strokeStyle = "#f2d693"; c.lineWidth = 2; c.beginPath(); c.arc(...p, 9, 0, 7); c.stroke();
    beams.forEach((b, i) => {
      c.strokeStyle = GLOWS[i]; c.fillStyle = GLOWS[i]; c.lineWidth = 2;
      const d = isFinite(b.now) ? b.now : reach, q = at(b.bearing, d);
      c.setLineDash(isFinite(b.now) ? [] : [4, 6]); c.beginPath(); c.moveTo(v.x, v.y); c.lineTo(...q); c.stroke(); c.setLineDash([]);
      c.beginPath(); c.arc(...q, 5, 0, 7); c.fill(); tag(c, long(b.now), q[0] + 12, q[1], GLOWS[i]);
    });
    if (beams.length > 1 && beams.slice(0, 2).every(b => isFinite(b.now))) {
      const [p1, p2] = beams.map(b => at(b.bearing, b.now));
      c.strokeStyle = "#f7f2e4"; c.setLineDash([3, 4]); c.beginPath(); c.moveTo(...p1); c.lineTo(...p2); c.stroke(); c.setLineDash([]);
      tag(c, long(gap()), (p1[0] + p2[0]) / 2 + 8, (p1[1] + p2[1]) / 2, "#f7f2e4");
    }
    for (const m of shownMovers()) {
      const xy = p => [v.x + p[0] * v.k, v.y - p[1] * v.k];
      c.strokeStyle = "#ffc05c"; c.lineWidth = 2; c.beginPath(); m.trail.forEach((p, i) => i ? c.lineTo(...xy(p)) : c.moveTo(...xy(p))); c.stroke();
      const q = xy([m.x, m.y]); c.beginPath(); c.arc(...q, 14, 0, 7); c.stroke();
      const s = Math.hypot(m.vx, m.vy); if (s > 0.1) { c.beginPath(); c.moveTo(...q); c.lineTo(...xy([m.x + m.vx * 0.6, m.y + m.vy * 0.6])); c.stroke(); }
      tag(c, `${m.id}: ${speed(s)}`, q[0] + 20, q[1], "#ffc05c");
    }
  }
  c.fillStyle = "#f7f2e4"; c.beginPath(); c.arc(v.x, v.y, 5, 0, 7); c.fill();
  panel();
}
export function tag(c, text, x, y, color = "#ff7db4") {
  c.font = "600 14px Barlow"; c.textAlign = "left"; c.textBaseline = "middle";
  const w = c.measureText(text).width; c.fillStyle = "#0d2539e6"; c.fillRect(x - 5, y - 11, w + 10, 22);
  c.fillStyle = color; c.fillText(text, x, y + 0.5);
}
function gap() { const [a, b] = beams, p = x => [Math.sin(x.bearing * rad) * x.now, Math.cos(x.bearing * rad) * x.now], q = p(a), r = p(b); return Math.hypot(q[0] - r[0], q[1] - r[1]); }

let panelAt = 0;
function panel() {
  if (performance.now() - panelAt < 180 && now && !frozen) return;
  panelAt = performance.now();
  $("beamHelp").hidden = beams.length > 0;
  const box = $("beams");
  while (box.children.length > beams.length) box.lastChild.remove();
  while (box.children.length < beams.length) {
    const i = box.children.length, div = document.createElement("div");
    div.className = "beam"; div.style.setProperty("--c", COLORS[i]);
    div.innerHTML = `<strong></strong><canvas></canvas><button aria-label="Remove this beam" title="Remove this beam"><svg viewBox="0 0 20 20"><path d="M5 5l10 10M15 5L5 15"/></svg></button><dl></dl><form><input placeholder="Tape measure says" aria-label="Real distance, from a tape measure"><button>Check</button></form>`;
    div.querySelector("form").onsubmit = e => {
      e.preventDefault(); const s = stats(beams[i]), box = div.querySelector("input"), real = parseLength(box.value);
      if (!s || session.replaying()) return toast("Hold the beam on something still, with the lidar connected."); if (!(real > 0)) return toast("Type the distance like 10' 8 1/2\" or 3.25 m.");
      send("/check", { shown: s.mean, true: real }).then(ok => { if (ok) { box.value = ""; box.blur(); beams.forEach(b => b.log = []); } });
    };
    div.querySelector("button").onclick = () => { beams.splice(i, 1); dirty = true; panelAt = 0; };
    box.append(div);
  }
  beams.forEach((b, i) => {
    const div = box.children[i], s = stats(b);
    div.querySelector("strong").textContent = isFinite(b.now) ? long(b.now, true) : "No reading";
    const rows = [["Direction", b.bearing.toFixed(1) + "°"]];
    if (s) rows.push(["5 second average", long(s.mean, true)], ["Spread, 1 sigma", "± " + small(s.spread)], ["Lowest to highest", small(s.high - s.low)],
      [Math.abs(s.rate) < 0.05 ? "Speed" : s.rate < 0 ? "Coming closer" : "Moving away", Math.abs(s.rate) < 0.05 ? "Still" : speed(Math.abs(s.rate))]);
    if (isFinite(b.now + b.behind)) rows.push(["Wall to wall", long(b.now + b.behind)]);
    if (i === 1 && isFinite(b.now + beams[0].now)) rows.push(["Gap to first beam", long(gap())]);
    div.querySelector("dl").innerHTML = rows.map(r => `<dt>${r[0]}</dt><dd>${r[1]}</dd>`).join("");
    const [c, w, h] = fit(div.querySelector("canvas")), v = b.log.map(p => p[1]); c.clearRect(0, 0, w, h);
    if (v.length > 1) {
      const lo = Math.min(...v), hi = Math.max(...v), m = Math.max(0.02, hi - lo), mid = (hi + lo) / 2;
      c.strokeStyle = COLORS[i]; c.lineWidth = 1.5; c.beginPath();
      v.forEach((d, k) => c.lineTo(k / (Math.max(60, v.length) - 1) * w, h / 2 - (d - mid) / m * (h - 6))); c.stroke();
    }
  });
  const n = shownMovers().length;
  $("motionText").hidden = $("relearn").hidden = !$("motion").checked;
  $("motionText").textContent = !still ? "Learning the empty room. Keep still for a moment." : n ? `Tracking ${n} moving ${n === 1 ? "thing" : "things"}.` : "Nothing is moving.";
  $("relearn").disabled = !still; $("csv").disabled = !now; $("freeze").disabled = !now;
}
export function stripe() {
  if (!now || !app.state?.source && !session.replaying()) return readout([]);
  const span = turns.length > 1 ? (turns.at(-1).at - turns[0].at) / 1000 / (turns.length - 1) : 0;
  const bins = new Set(); for (let i = 0; i < now.n; i++) bins.add(Math.floor(now.a[i]));
  readout([["Nearest, " + now.a[now.near].toFixed(0) + "°", long(now.d[now.near])], ["Farthest, " + now.a[now.far].toFixed(0) + "°", long(now.d[now.far])],
    ["Turns per second", span ? (1 / span).toFixed(1) : "0"], ["Readings per second", span ? Math.round(now.n / span).toLocaleString() : "0"],
    ["Of the circle has a reading", Math.round(bins.size / 3.6) + "%"]]);
}
export function zoom(m) { reach = m; auto = false; dirty = true; }
export const auto_ = () => { auto = true; dirty = true; };
export { auto_ as auto };
export const wake = () => { dirty = true; };

export function setup() {
  const chart = $("chart");
  const spot = e => { const r = chart.getBoundingClientRect(), v = view(r.width, r.height); return [(e.clientX - r.left - v.x) / v.k, (v.y - e.clientY + r.top) / v.k]; };
  let from = null;
  chart.onpointerdown = e => { if (zones.placing && document.body.dataset.view === "live") { from = spot(e); chart.setPointerCapture(e.pointerId); } };
  chart.onpointermove = e => { if (from) { zones.drag(from, spot(e)); dirty = true; } };
  chart.onpointerup = e => { if (from) { zones.drag(from, spot(e), true); setTimeout(() => from = null); dirty = true; if (zones.needed() && !$("motion").checked) $("motion").click(); } };
  chart.onclick = e => {
    if (from || !now || document.body.dataset.view !== "live") return;
    const r = chart.getBoundingClientRect(), v = view(r.width, r.height), bearing = (Math.atan2(e.clientX - r.left - v.x, v.y - e.clientY + r.top) / rad + 360) % 360;
    if (beams.length === 3) beams.shift();
    beams.push({ bearing, log: [], now: across(now, bearing), behind: across(now, bearing + 180) }); dirty = true; panelAt = 0;
  };
  chart.onwheel = e => { e.preventDefault(); auto = false; reach = Math.min(16, Math.max(0.4, reach * Math.exp(e.deltaY * 0.001))); dirty = true; };
  $("fit").onclick = () => { auto = true; dirty = true; };
  $("freeze").onclick = () => { frozen = !frozen; $("freeze").textContent = frozen ? "Resume" : "Freeze"; };
  $("alarm").onchange = () => { $("alarmOptions").hidden = !$("alarm").checked; if ($("alarm").checked) { sound ??= new AudioContext(); sound.resume(); } dirty = true; };
  $("alarmAt").oninput = () => { $("alarmAtText").textContent = long(+$("alarmAt").value); dirty = true; };
  $("trails").onchange = wake; zones.setup();
  $("addZone").onclick = () => zones.place("zone"); $("addLine").onclick = () => zones.place("line");
  $("heat").onchange = () => { $("clearHeat").hidden = !$("heat").checked; if ($("heat").checked && !$("motion").checked) $("motion").click(); dirty = true; };
  session.setup({ take, reset: () => { const f = frozen; reset(); frozen = f; }, live: () => app.state?.source?.status === "scanning" });
  $("motion").onchange = $("relearn").onclick = () => { forget(); panelAt = 0; dirty = true; };
  $("csv").onclick = () => download(new Blob(["angle_deg,distance_mm\n" + Array.from(now.a, (a, i) => `${a.toFixed(2)},${(now.d[i] * 1000).toFixed(0)}`).join("\n") + "\n"], { type: "text/csv" }), "scan.csv");
  addEventListener("resize", wake); forget(); $("alarmAt").oninput(); panel();
}
export function relabel() { $("alarmAt").oninput(); panelAt = 0; dirty = true; }
