export const $ = id => document.getElementById(id);
export const app = { state: null, units: "ft" };
const key = new URLSearchParams(location.search).get("k") || "";
export const withKey = path => path + (path.includes("?") ? "&" : "?") + "k=" + encodeURIComponent(key);

let toastTimer;
export function toast(text) {
  $("toast").textContent = text;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $("toast").textContent = "", 6000);
}
export async function ask(path, body, raw) {
  let reply;
  try {
    reply = await fetch(path, { method: body === undefined ? "GET" : "POST", headers: { "X-Key": key },
      body: body === undefined ? undefined : raw ? body : JSON.stringify(body) });
  } catch { throw new Error("The app has stopped. Close this window and open C1 Viewer again."); }
  if (!reply.ok) throw new Error((await reply.json().catch(() => ({}))).error || "That didn't work.");
  return reply;
}
export const send = (path, body = {}) => ask(path, body).catch(e => { toast(e.message); });

export function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
export function long(m, fine) {        // a length for reading
  if (!isFinite(m)) return "none";
  if (app.units === "m") return m.toFixed(fine ? 3 : 2) + " m";
  const inches = m / 0.0254, sign = inches < 0 ? "-" : "", n = Math.abs(inches);
  if (fine) return `${sign}${Math.floor(n / 12)}' ${(n % 12).toFixed(1)}"`;
  const whole = Math.round(n);
  return `${sign}${Math.floor(whole / 12)}' ${whole % 12}"`;
}
export const short = m => app.units === "m" ? (m * 1000).toFixed(0) + " mm" : (m / 0.0254).toFixed(1) + '"';   // for objects
export const small = m => app.units === "m" ? (m * 1000).toFixed(1) + " mm" : (m / 0.0254).toFixed(2) + '"';
export const area = a => app.units === "m" ? a.toFixed(1) + " m²" : (a * 10.7639).toFixed(0) + " sq ft";
export const volume = v => app.units === "m" ? v.toFixed(1) + " m³" : (v * 35.3147).toFixed(0) + " cu ft";
export const speed = v => app.units === "m" ? v.toFixed(2) + " m/s" : (v * 3.28084).toFixed(1) + " ft/s";

export function fit(canvas) {          // match the drawing size to the screen
  const r = canvas.getBoundingClientRect(), k = window.devicePixelRatio || 1;
  const w = Math.round(r.width * k), h = Math.round(r.height * k);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const c = canvas.getContext("2d");
  c.setTransform(k, 0, 0, k, 0, 0);
  return [c, r.width, r.height];
}
export function readout(items) {
  const html = items.map(([name, value]) => `<span><b>${value}</b>${name}</span>`).join("");
  if ($("readout").innerHTML !== html) $("readout").innerHTML = html;
}
export const press = (box, name, value) => box.querySelectorAll(`[data-${name}]`).forEach(b =>
  b.setAttribute("aria-pressed", b.dataset[name] === value));

// Reads 10' 8 1/2", 10 ft 8, 128 in, 3.25 m, 325 cm. A bare number is in feet or metres. Returns metres.
export function parseLength(text) {
  const t = text.trim().toLowerCase().replaceAll("’", "'").replaceAll(/[”″]|''/g, '"').replace(",", ".").replace(/(\d+)\s*\/\s*(\d+)/, (_, a, b) => "+" + a / b), num = "(\\d*\\.?\\d+(?:\\s*\\+\\d*\\.?\\d+)?)";
  const value = v => v ? v.split("+").reduce((s, x) => s + (+x || 0), 0) : 0; let m;
  if (m = t.match(new RegExp(`^${num}\\s*(m|cm|mm)$`))) return value(m[1]) / { m: 1, cm: 100, mm: 1000 }[m[2]];
  if (m = t.match(new RegExp(`^${num}\\s*(?:"|in|inch|inches)$`))) return value(m[1]) * 0.0254;
  if (m = t.match(new RegExp(`^${num}\\s*(?:'|ft|feet|foot)\\s*(?:${num}\\s*(?:"|in|inch|inches)?)?$`))) return value(m[1]) * 0.3048 + value(m[2]) * 0.0254;
  if (m = t.match(new RegExp(`^${num}$`))) return value(m[1]) * (app.units === "m" ? 1 : 0.3048);
  return NaN;
}
