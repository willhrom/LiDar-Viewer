// The floor map that grows while the lidar is carried around.
import { $, app, ask, fit, long, readout } from "./util.js";
import { tag } from "./live.js";

let data = null, known = -1, busy = false, turn = null, view = null, dirty = true;
export function reset() { data = null; known = -1; turn = null; view = null; dirty = true; }
export function take(bytes) { const v = new Uint16Array(bytes.buffer, 0, bytes.length >> 1); turn = v; dirty = true; }
export async function load(walk) {
  if (busy || !walk || walk.version === known) return;
  busy = true; const version = walk.version;
  try {
    const b = await (await ask("/walk")).arrayBuffer(), v = new DataView(b), n = v.getUint32(0, true), m = v.getUint32(4, true);
    data = { walls: new Float32Array(b, 20, n * 2), path: new Float32Array(b, 20 + n * 8, m * 2), pose: [8, 12, 16].map(o => v.getFloat32(o, true)) }; known = version; dirty = true;
  } catch { /* the walk just ended */ }
  setTimeout(() => { busy = false; }, 120);
}
export function draw(slow) {
  if (!dirty) return; dirty = false;
  const [c, w, h] = fit($("chart")); c.fillStyle = "#12304a"; c.fillRect(0, 0, w, h);
  if (!data) return;
  let x0 = -2.5, x1 = 2.5, y0 = -2.5, y1 = 2.5;
  for (const a of [data.walls, data.path]) for (let i = 0; i < a.length; i += 2) { x0 = Math.min(x0, a[i]); x1 = Math.max(x1, a[i]); y0 = Math.min(y0, a[i + 1]); y1 = Math.max(y1, a[i + 1]); }
  const want = { x: (x0 + x1) / 2, y: (y0 + y1) / 2, k: Math.min((w - 90) / (x1 - x0), (h - 150) / (y1 - y0)) };
  if (!view || slow) view = want; else { for (const q in want) view[q] += (want[q] - view[q]) * 0.08; if (Math.abs(want.k - view.k) > 0.05) dirty = true; }
  const at = (x, y) => [w / 2 + (x - view.x) * view.k, (h - 60) / 2 - (y - view.y) * view.k];
  const [px, py, ph] = data.pose, step = app.units === "ft" ? 1.524 : 1;
  c.strokeStyle = "#7fa9b322"; c.lineWidth = 1; c.beginPath();
  for (let x = Math.ceil((view.x - w / 2 / view.k) / step) * step; x < view.x + w / 2 / view.k; x += step) { const q = at(x, 0)[0]; c.moveTo(q, 0); c.lineTo(q, h); }
  for (let y = Math.ceil((view.y - h / 2 / view.k) / step) * step; y < view.y + h / 2 / view.k; y += step) { const q = at(0, y)[1]; c.moveTo(0, q); c.lineTo(w, q); } c.stroke();
  if (turn) {                            // what the lidar sees right now, placed on the map
    c.beginPath(); c.moveTo(...at(px, py));
    for (let i = 0; i < turn.length; i += 2) { const a = ph - turn[i] / 64 * Math.PI / 180, d = turn[i + 1] / 1000; c.lineTo(...at(px + Math.cos(a) * d, py + Math.sin(a) * d)); }
    c.closePath(); c.fillStyle = "#1b4866"; c.fill();
  }
  c.fillStyle = "#f7f2e4"; const s = Math.max(2, 0.05 * view.k + 0.7); for (let i = 0; i < data.walls.length; i += 2) { const p = at(data.walls[i], data.walls[i + 1]); c.fillRect(p[0] - s / 2, p[1] - s / 2, s, s); }
  c.strokeStyle = "#ff7db4"; c.lineWidth = 2.5; c.beginPath(); for (let i = 0; i < data.path.length; i += 2) c.lineTo(...at(data.path[i], data.path[i + 1])); c.stroke();
  const p = at(px, py); c.fillStyle = "#ff7db4"; c.beginPath(); c.moveTo(p[0] + Math.cos(ph) * 17, p[1] - Math.sin(ph) * 17); c.lineTo(p[0] + Math.cos(ph + 2.5) * 12, p[1] - Math.sin(ph + 2.5) * 12); c.lineTo(p[0] + Math.cos(ph - 2.5) * 12, p[1] - Math.sin(ph - 2.5) * 12); c.fill();
  if (data.path.length > 20) { const q = at(data.path[0], data.path[1]); c.strokeStyle = "#f2d693"; c.lineWidth = 2; c.beginPath(); c.arc(...q, 9, 0, 7); c.stroke(); tag(c, "Start", q[0] + 15, q[1], "#f2d693"); }
}
export const wake = () => { dirty = true; };
export function facts(walk) { readout(walk ? [["Walked", long(walk.far)], ["Time", `${Math.floor(walk.elapsed / 60)}:${String(walk.elapsed % 60).padStart(2, "0")}`], ["Times the path met itself", walk.loops]] : []); }
