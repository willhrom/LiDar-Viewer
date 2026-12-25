// Recording live turns, and playing them back like a video.
import { $, download, toast } from "./util.js";

let turns = [], state = "live", at = 0, clock = 0, began = 0, play = null;
const LIMIT = 18000;                     // half an hour
export const replaying = () => state === "replay";
const mmss = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const length = () => turns.length ? turns.at(-1).at / 1000 : 0;

export function record(bytes) {
  if (state !== "record") return;
  turns.push({ at: performance.now() - began, bytes: bytes.slice() });
  if (turns.length >= LIMIT) stop();
}
export function show() {
  $("record").textContent = state === "record" ? `Stop, ${mmss((performance.now() - began) / 1000)}` : state === "replay" ? "Back to live" : "Record";
  $("replayRow").hidden = state !== "replay"; $("openLive").disabled = state === "record"; $("saveLive").hidden = !turns.length || state === "record";
  $("play").textContent = clock ? "Pause" : "Play"; $("time").textContent = `${mmss(at < turns.length ? (turns[at]?.at || 0) / 1000 : length())} of ${mmss(length())}`;
}
function stop() { state = turns.length ? "replay" : "live"; at = 0; $("seek").max = Math.max(0, turns.length - 1); $("seek").value = 0; clock = 0; play.reset(); if (turns.length) step(0); show(); }
function step(i) { at = i; $("seek").value = i; play.take(turns[i].bytes, turns[i].at); }
export function tick(now) {
  if (state !== "replay" || !clock) return;
  const speed = +$("rate").value, t = clock.from + (now - clock.at) * speed; let moved = false;
  while (at + 1 < turns.length && turns[at + 1].at <= t) { step(at + 1); moved = true; }
  if (at + 1 >= turns.length) clock = 0;
  if (moved || !clock) show();
}
export function setup(hooks) {
  play = hooks;
  $("record").onclick = () => {
    if (state === "record") return stop();
    if (state === "replay") { state = "live"; clock = 0; play.reset(); return show(); }
    if (!play.live()) return toast("Connect the lidar first.");
    turns = []; began = performance.now(); state = "record"; show();
  };
  $("play").onclick = () => { if (clock) clock = 0; else { if (at + 1 >= turns.length) { play.reset(); step(0); } clock = { at: performance.now(), from: turns[at].at }; } show(); };
  $("rate").onchange = () => { if (clock) clock = { at: performance.now(), from: turns[at].at }; };
  $("seek").oninput = () => { const to = +$("seek").value; play.reset(); for (let i = Math.max(0, to - 12); i <= to; i++) step(i); if (clock) clock = { at: performance.now(), from: turns[at].at }; show(); };
  $("saveLive").onclick = () => {
    const size = turns.reduce((s, t) => s + 8 + t.bytes.length, 8), out = new Uint8Array(size), v = new DataView(out.buffer); out.set([67, 49, 76, 73, 86, 69, 1, 0]); let p = 8;
    for (const t of turns) { v.setUint32(p, t.at, true); v.setUint32(p + 4, t.bytes.length, true); out.set(t.bytes, p + 8); p += 8 + t.bytes.length; }
    download(new Blob([out]), "session.c1live");
  };
  $("openLive").onclick = () => $("liveFile").click();
  $("liveFile").onchange = async () => {
    const f = $("liveFile").files[0]; $("liveFile").value = ""; if (!f) return;
    try {
      const b = new Uint8Array(await f.arrayBuffer()), v = new DataView(b.buffer), list = []; if (String.fromCharCode(...b.slice(0, 6)) !== "C1LIVE") throw 0;
      for (let p = 8; p < b.length;) { const n = v.getUint32(p + 4, true); if (n % 4 || p + 8 + n > b.length) throw 0; list.push({ at: v.getUint32(p, true), bytes: b.slice(p + 8, p + 8 + n) }); p += 8 + n; }
      if (!list.length) throw 0; turns = list; stop();
    } catch { toast(`${f.name} isn't a C1 Viewer session.`); }
  };
  show();
}
