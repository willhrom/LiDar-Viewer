// Planned furniture: real-size blocks to try out in the scanned room.
import * as THREE from "three";
import { $, long, parseLength, toast } from "./util.js";

const IN = 0.0254;
export const PRESETS = [["Couch", 84, 38, 34], ["Loveseat", 60, 36, 34], ["Armchair", 34, 34, 36], ["Queen bed", 60, 80, 24], ["King bed", 76, 80, 24], ["Twin bed", 38, 75, 24], ["Desk", 55, 28, 30], ["Dining table", 72, 36, 30],
  ["Coffee table", 48, 24, 18], ["Dresser", 60, 20, 34], ["Bookcase", 32, 12, 72], ["TV stand", 60, 16, 24], ["Fridge", 36, 32, 70]].map(([name, w, d, h]) => ({ name, w: w * IN, d: d * IN, h: h * IN }));
export const group = new THREE.Group();
export let items = [], chosen = null;
let room = null, changed = () => {};

export function setup(whenChanged) {
  changed = whenChanged;
  $("preset").innerHTML = PRESETS.map((p, i) => `<option value="${i}"></option>`).join("") + `<option value="own">Your own size</option>`;
  PRESETS.forEach((p, i) => $("preset").options[i].textContent = p.name);
  $("preset").onchange = () => { $("ownSize").hidden = $("preset").value !== "own"; label(); };
  $("place").onclick = () => {
    let p = PRESETS[+$("preset").value];
    if (!p) {
      const [w, d, h] = ["ownW", "ownD", "ownH"].map(id => parseLength($(id).value));
      if (![w, d, h].every(v => v > 0.05 && v < 12)) return toast("Type the width, depth and height first, such as 6' 2\" or 1.88 m.");
      p = { name: $("ownName").value.trim() || "My item", w, d, h };
    }
    const [ox, oy] = room?.outlines[0][0] || [0, 0]; items.push({ ...p, x: ox, y: oy, turn: 0 }); choose(items.at(-1)); build(); changed(true);
  };
  $("turnItem").onclick = () => rotate(15); $("dropItem").onclick = remove;
}
export function label() {
  const p = PRESETS[+$("preset").value]; $("presetSize").textContent = p ? `${long(p.w)} wide, ${long(p.d)} deep, ${long(p.h)} high` : "";
  $("itemTools").hidden = !chosen;
  if (chosen) { const hit = clash(chosen), c = clearance(chosen); $("itemText").textContent = hit ? `${chosen.name} hits ${hit}.` : `${chosen.name} fits.${c < 3 ? ` The tightest gap to a wall is ${long(c)}.` : ""}`; $("itemText").classList.toggle("warn", !!hit); }
}
export function rotate(by) { if (chosen) { chosen.turn = (chosen.turn + by) % 360; build(); changed(true); } }
export function remove() { if (chosen) { items.splice(items.indexOf(chosen), 1); chosen = null; build(); changed(true); } }
export function choose(item) { chosen = item; build(); }
export function set(list) { items = list.map(i => ({ ...i })); chosen = null; build(); }
export function setRoom(r) { room = r; build(); }

const corners = i => { const c = Math.cos(i.turn * Math.PI / 180), s = Math.sin(i.turn * Math.PI / 180); return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => [i.x + u * i.w / 2 * c - v * i.d / 2 * s, i.y + u * i.w / 2 * s + v * i.d / 2 * c]); };
const local = (i, x, y) => { const c = Math.cos(i.turn * Math.PI / 180), s = Math.sin(i.turn * Math.PI / 180); return [(x - i.x) * c + (y - i.y) * s, -(x - i.x) * s + (y - i.y) * c]; };
const outside = (i, x, y) => { const [u, v] = local(i, x, y); return Math.hypot(Math.max(0, Math.abs(u) - i.w / 2), Math.max(0, Math.abs(v) - i.d / 2)); };
function crosses(a, b) {                 // whether two boxes overlap, by looking for a gap between them
  for (const box of [a, b]) for (let k = 0; k < 2; k++) {
    const nx = box[k + 1][0] - box[k][0], ny = box[k + 1][1] - box[k][1], on = q => q.map(p => p[0] * nx + p[1] * ny), p = on(a), q = on(b);
    if (Math.max(...p) <= Math.min(...q) + 1e-6 || Math.max(...q) <= Math.min(...p) + 1e-6) return false;
  }
  return true;
}
const wallBox = ([x1, y1, x2, y2]) => { const n = Math.hypot(x2 - x1, y2 - y1), u = (y2 - y1) / n * 0.05, v = (x2 - x1) / n * 0.05; return [[x1 + u, y1 - v], [x2 + u, y2 - v], [x2 - u, y2 + v], [x1 - u, y1 + v]]; };
export function clash(i) {
  const me = corners(i);
  if (room) {
    if (room.walls.some(w => crosses(me, wallBox(w)))) return "a wall";
    if (room.things.filter(t => outside(i, t[0], t[1]) === 0).length > 2) return "something the lidar saw there";
  }
  const other = items.find(o => o !== i && crosses(me, corners(o))); return other ? "the " + other.name.toLowerCase() : null;
}
function clearance(i) {
  let best = Infinity; if (!room) return best;
  for (const [x1, y1, x2, y2] of room.walls) { const n = Math.ceil(Math.hypot(x2 - x1, y2 - y1) / 0.03); for (let k = 0; k <= n; k++) best = Math.min(best, outside(i, x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n)); }
  return Math.max(0, best - 0.05);
}
export function build() {
  group.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); group.clear();
  const floor = room ? room.floor : 0;
  for (const i of items) {
    const bad = clash(i), m = new THREE.Mesh(new THREE.BoxGeometry(i.w, i.d, i.h), new THREE.MeshStandardMaterial({ color: bad ? "#e0447f" : "#f2c14e", roughness: 0.7, transparent: true, opacity: 0.9 }));
    m.position.set(i.x, i.y, floor + i.h / 2 + 0.01); m.rotation.z = i.turn * Math.PI / 180; m.castShadow = true; m.userData.item = i;
    if (i === chosen) m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: "#ffffff" })));
    group.add(m);
  }
  label();
}
