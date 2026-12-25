// Zones, doorway counters, the heatmap and the log. All of them follow the tracked movers.
import { $, app, ask, download, toast } from "./util.js";

export let zones = [], lines = [], placing = null, draft = null;
let log = [], heat = new Map(), hottest = 1, nextName = 1;
const CELL = 0.15;
const clock = d => d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" });
const day = d => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")} ${d.toTimeString().slice(0, 8)}`;

export function place(kind) { placing = placing === kind ? null : kind; draft = null; list(); return placing; }
export const needed = () => zones.length || lines.length || $("heat").checked;
export const forget = () => { for (const z of zones) z.inside.clear(); };

export function drag(from, to, done) {
  if (!placing) return;
  draft = placing === "zone" ? { x1: Math.min(from[0], to[0]), y1: Math.min(from[1], to[1]), x2: Math.max(from[0], to[0]), y2: Math.max(from[1], to[1]) } : { x1: from[0], y1: from[1], x2: to[0], y2: to[1] };
  if (!done) return;
  const size = placing === "zone" ? Math.min(draft.x2 - draft.x1, draft.y2 - draft.y1) : Math.hypot(draft.x2 - draft.x1, draft.y2 - draft.y1);
  if (size > 0.15) {
    if (placing === "zone") zones.push({ ...draft, name: "Zone " + nextName++, inside: new Map(), count: 0 });
    else lines.push({ ...draft, name: "Doorway " + nextName++, a: 0, b: 0 });
    placing = null;
  }
  draft = null; list();
}

function note(text, phone) {
  log.unshift({ at: new Date(), text }); if (log.length > 5000) log.pop();
  list();
  if (phone && app.state?.phone && $("sendAlerts").checked) ask("/alert", { text: `${text} at ${clock(new Date())}` }).catch(e => toast(e.message));
}
// Which side of a line a point is on, seen from the lidar.
const side = (l, x, y) => Math.sign((l.x2 - l.x1) * (y - l.y1) - (l.y2 - l.y1) * (x - l.x1));
export function follow(movers, at) {
  for (const z of zones) {
    for (const m of movers) {
      const pad = z.inside.has(m.id) ? 0.12 : 0;        // a little slack, so an edge doesn't flicker
      if (m.x > z.x1 - pad && m.x < z.x2 + pad && m.y > z.y1 - pad && m.y < z.y2 + pad) {
        if (!z.inside.has(m.id)) { z.count++; note(`Entered ${z.name}`, true); }
        z.inside.set(m.id, at);
      }
    }
    for (const [id, last] of z.inside) if (at - last > 1000) { z.inside.delete(id); note(`Left ${z.name}`); }
  }
  for (const m of movers) {
    const was = m.last; m.last = [m.x, m.y];
    if (!was) continue;
    for (const l of lines) {
      const s0 = side(l, ...was), s1 = side(l, m.x, m.y), move = { x1: was[0], y1: was[1], x2: m.x, y2: m.y };
      if (s0 && s1 && s0 !== s1 && side(move, l.x1, l.y1) !== side(move, l.x2, l.y2)) {
        const home = side(l, 0, 0) || 1, inward = s1 === home; l[inward ? "a" : "b"]++;
        note(`${inward ? "Came toward the lidar" : "Went away"} through ${l.name}`, inward);
      }
    }
    if ($("heat").checked) {
      const k = Math.floor(m.x / CELL) + "," + Math.floor(m.y / CELL), v = (heat.get(k) || 0) + 1; heat.set(k, v); hottest = Math.max(hottest, v);
    }
  }
}

export function draw(c, xy, k, tag) {
  if ($("heat").checked) for (const [key, v] of heat) {
    const [i, j] = key.split(",").map(Number), p = xy([i * CELL, (j + 1) * CELL]), t = Math.sqrt(v / hottest);
    c.fillStyle = `hsla(${200 - 175 * t}, 85%, ${45 + 20 * t}%, ${0.25 + 0.5 * t})`; c.fillRect(p[0], p[1], CELL * k + 0.5, CELL * k + 0.5);
  }
  const box = (z, busy) => { const p = xy([z.x1, z.y2]), w = (z.x2 - z.x1) * k, h = (z.y2 - z.y1) * k; c.fillStyle = busy ? "#ff7db455" : "#ff7db41f"; c.fillRect(p[0], p[1], w, h); c.strokeStyle = "#ff7db4"; c.lineWidth = busy ? 3 : 1.5; c.strokeRect(p[0], p[1], w, h); return p; };
  const bar = l => { const p = xy([l.x1, l.y1]), q = xy([l.x2, l.y2]); c.strokeStyle = "#f2d693"; c.lineWidth = 4; c.beginPath(); c.moveTo(...p); c.lineTo(...q); c.stroke(); return [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2]; };
  for (const z of zones) { const p = box(z, z.inside.size > 0); tag(c, z.name, p[0] + 8, p[1] + 14); }
  for (const l of lines) { const p = bar(l); tag(c, `${l.name}: ${l.a} in, ${l.b} out`, p[0] + 10, p[1], "#f2d693"); }
  if (draft) placing === "zone" ? box(draft) : bar(draft);
}

export function list() {
  $("addZone").setAttribute("aria-pressed", placing === "zone"); $("addLine").setAttribute("aria-pressed", placing === "line");
  $("watchHelp").textContent = placing === "zone" ? "Drag a box on the chart." : placing === "line" ? "Drag a line across the doorway on the chart." : zones.length + lines.length ? "" : "Get told when something enters a zone, or count people through a doorway.";
  const box = $("watching"); box.textContent = "";
  for (const [all, kind] of [[zones, "zone"], [lines, "line"]]) all.forEach((z, i) => {
    const row = document.createElement("div"); row.className = "item";
    const name = document.createElement("input"); name.value = z.name; name.maxLength = 24; name.setAttribute("aria-label", "Name"); name.onchange = () => { z.name = name.value.trim() || z.name; list(); };
    const count = document.createElement("span"); count.textContent = kind === "zone" ? (z.inside.size ? "Occupied" : `${z.count} ${z.count === 1 ? "visit" : "visits"}`) : `${z.a} in, ${z.b} out`;
    const gone = document.createElement("button"); gone.textContent = "×"; gone.setAttribute("aria-label", "Remove " + z.name); gone.onclick = () => { all.splice(i, 1); list(); };
    row.append(name, count, gone); box.append(row);
  });
  $("log").textContent = log.slice(0, 6).map(e => `${clock(e.at)}  ${e.text}`).join("\n");
  $("log").hidden = $("logRow").hidden = !log.length;
}
export function setup() {
  $("saveLog").onclick = () => download(new Blob(["time,event\n" + [...log].reverse().map(e => `${day(e.at)},"${e.text.replaceAll('"', '""')}"`).join("\n") + "\n"], { type: "text/csv" }), "activity.csv");
  $("clearLog").onclick = () => { log = []; for (const z of zones) z.count = 0; for (const l of lines) l.a = l.b = 0; list(); };
  $("clearHeat").onclick = () => { heat.clear(); hottest = 1; };
  list();
}
