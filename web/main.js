import * as live from "./live.js";
import * as map from "./scene.js";
import * as planner from "./planner.js";
import * as session from "./session.js";
import * as walking from "./walkmap.js";
import { $, app, ask, download, long, parseLength, press, send, small, toast, withKey } from "./util.js";

let adding = null, housed = "", view = "live", known = -1, loading = false, scansShown = 0, step = null, tickSound = null, wasLive = false, wasWalking = false, remembered = false, tidy = false, wasTurning = false, wasKind = "";
const button = (id, work) => $(id).onclick = work;

function options(select, list, keep) {
  const html = list.map(p => `<option></option>`).join("");
  if (select.dataset.list === JSON.stringify(list)) return;
  select.dataset.list = JSON.stringify(list); select.innerHTML = html;
  list.forEach((p, i) => { select.options[i].value = p.id; select.options[i].textContent = p.name; });
  if (list.some(p => p.id === keep)) select.value = keep;
}
function setView(v) { view = v; document.body.dataset.view = v; press($("views"), "view", v); apply(); }

// A bar for every long job, kept in place while it runs so that it glides.
const lasts = t => t === null ? "" : t < 60 ? `About ${t} seconds left` : `About ${(t / 60).toFixed(1).replace(".0", "")} ${t === 60 ? "minute" : "minutes"} left`;
function bars(jobs) {
  const box = $("busy"); box.hidden = !jobs.length;
  while (box.children.length > jobs.length) box.lastChild.remove();
  jobs.forEach((j, i) => {
    let e = box.children[i]; if (!e) { e = document.createElement("div"); e.className = "job"; e.setAttribute("role", "progressbar"); e.innerHTML = "<strong></strong><span></span><div><i></i></div>"; box.append(e); }
    const [name, left] = e.children, bar = e.querySelector("i"), unsure = j.part === 0, percent = Math.round(j.part * 100);
    if (name.textContent !== j.text) { bar.style.transition = "none"; bar.style.width = 0; bar.offsetWidth; bar.style.transition = ""; }
    name.textContent = j.text; e.setAttribute("aria-label", j.text); e.classList.toggle("unsure", unsure); bar.style.width = unsure ? "" : percent + "%";
    if (unsure) e.removeAttribute("aria-valuenow"); else e.setAttribute("aria-valuenow", percent);
    left.textContent = unsure ? "" : lasts(j.left) || percent + "%";
  });
}

function apply() {
  const s = app.state; if (!s) return;
  const on = s.source?.status === "scanning", scan = s.scan, guided = scan && !scan.saved && ["spin", "step"].includes(scan.mode);
  if (on && !wasLive && !session.replaying()) live.reset();
  wasLive = on;
  if (app.units !== s.units) { app.units = s.units; live.relabel(); planner.label(); map.clip(); map.wake(); walking.wake(); }
  press($("units"), "units", s.units);

  options($("port"), s.ports, $("port").value || s.ports[0]?.id);
  options($("table"), s.ports.filter(p => p.kind !== "demo"), $("table").value || s.ports.find(p => p.kind === "arduino")?.id);
  $("port").disabled = $("refresh").disabled = !!s.source;
  $("connect").textContent = s.source ? "Disconnect" : "Connect";
  $("link").textContent = s.sourceError || (s.source ? on ? `Connected. ${s.source.info}` : "Connecting" : "");
  $("link").classList.toggle("warn", !!s.sourceError);

  floors(s, on); about(s.app);
  const kind = $("mode").value, look = s.watching; $("failed").hidden = !s.failed || !!look; $("objectHelp").hidden = kind !== "object" || !!look; $("stepRow").hidden = kind === "spin" || kind === "object"; $("tableRow").hidden = $("mode").value !== "servo";
  $("fill").hidden = !s.canFill || !!look || !!s.walk; for (const id of ["mode", "step", "table", "passes"]) $(id).disabled = !!scan || !!look;
  $("scan").textContent = !scan ? "Start scan" : scan.state === "recording" ? "Finish" : scan.state === "working" ? "Working" : "Stop";
  $("scan").disabled = scan ? scan.state === "working" || scan.saved : !on;
  const w = s.walk; if (w) { $("scan").disabled = true; walking.load(w); if (!wasWalking) { walking.reset(); if (w.state === "walking") setTimeout(() => setView("walk")); } } if (wasWalking && !w && s.flat) setTimeout(() => { setView("map"); map.setLook("solid"); map.setCamera("plan"); }); wasWalking = !!w;
  if (!s.flat) adding = null; $("walkFile").hidden = !adding || !!w;
  $("walkGo").textContent = !w && adding ? `Start walking the floor ${adding}` : w ? w.state === "walking" ? "Finish" : "Drawing the map" : "Start walking"; $("walkGo").disabled = w ? w.state !== "walking" : !on || !!scan; $("walkGo").classList.toggle("main", true);
  $("walkNote").textContent = w ? w.lost ? "Lost its place. Go back to a spot it has already seen, and hold still for a moment." : "" : s.source ? s.note && view === "walk" ? s.note : "" : "Connect the lidar first."; $("walkNote").classList.toggle("warn", !!w?.lost);
  if (look) { $("scan").textContent = look.state === "recording" ? "Finish" : "Working"; $("scan").disabled = look.state !== "recording" || look.saved; }
  $("spots").hidden = !!scan || !!w || !!look || s.object || s.flat || !s.scans || kind === "object"; $("addSaved").disabled = !!s.solving; $("add").disabled = !!s.solving || !!scan || !!w || !!look || s.object || s.flat || !on || !s.scans; $("next").disabled = !!scan || s.fits < 2; $("remove").disabled = !s.canRemove; $("open").disabled = !!scan || !!w || !!look;
  $("note").textContent = scan ? scan.saved || scan.state === "done" || scan.mode === "servo" ? scan.state === "working" || scan.state === "done" || scan.saved ? "Building the room" : `Slice ${scan.count} of ${scan.total}. Keep the room still.` : "" : s.note;
  $("note").classList.toggle("warn", s.warn && !scan); bars(s.jobs || []);
  document.querySelectorAll(".needsMap").forEach(e => e.hidden = !s.scans || !!scan || !!w || !!look); document.querySelectorAll(".roomOnly").forEach(e => { if (!e.matches(".needsMap") || s.object) e.hidden = s.object; });
  for (const q of ["[data-camera=walk]", "[data-measure=height]", "[data-measure=area]", "#paint option[value=range]", "#paint option[value=scan]"]) document.querySelector(q).hidden = s.object;
  $("compareBox").hidden ||= s.flat || s.object; $("fix").hidden ||= !s.canAdjust;
  $("compare").disabled = !s.before; $("compareText").textContent = s.before ? "A before map is kept. Scan the same place again, then show the changes." : "Keep this map, scan the same place later, and see what appeared or disappeared.";
  const q = s.accuracy; $("uncheck").hidden = !q; $("accuracy").textContent = !q ? "Hold a beam on a wall, measure the same distance with a tape, and type it under the beam. Two or more checks at different distances work best." : q.count === 1 ? `One check. Distances are shifted by ${small(q.offset / 1000)}. Add one at a different distance to test it.` : `${q.count} checks. Typical error was ${small(q.before / 1000)}, and is now ${small(q.after / 1000)}.`;
  $("paintLabel").textContent = s.units === "m" ? "Paint price per liter" : "Paint price per gallon"; $("floorLabel").textContent = s.units === "m" ? "Flooring price per m²" : "Flooring price per sq ft";
  if (!remembered) { remembered = true; if (s.report.title) $("reportTitle").value = s.report.title; if (s.report.coats) $("coats").value = s.report.coats; if (s.report.waste) $("waste").value = s.report.waste; }
  if (document.activeElement !== $("topic")) $("topic").value = s.phone; $("sendAlerts").disabled = $("testAlert").disabled = !s.phone; $("raw").disabled = !s.raw;
  for (const k of ["roll", "offset", "near"]) if (document.activeElement !== $(k)) $(k).value = s.adjust[k];
  $("reverse").checked = s.adjust.reverse;

  const slice = view === "map" && guided && scan.mode === "spin" && scan.state !== "working" || view === "map" && guided && scan.mode === "step" && !scan.count;
  const turning = view === "map" && look && !look.saved; if (turning && !wasTurning) live.zoom(0.9); if (wasTurning && !turning) live.auto(); wasTurning = turning;
  document.body.dataset.stage = view !== "map" || turning || slice ? "chart" : "map"; live.wake(); map.wake(); walking.wake();
  $("guide").hidden = !(view === "map" && guided || turning);
  if (turning) guideObject(look); else if (guided) guide(scan);
  const empty = $("empty"), text = view === "walk" ? w ? null : ["Walk to map a whole floor", on ? "Your path and the walls will appear here as you go." : "Connect the lidar on the left first."] : view === "live" ? on || s.source || session.replaying() ? null : ["No lidar connected", "Pick the lidar's port on the left and connect. Choose the demo room to look around without one."]
    : scan || s.scans || w || look ? null : ["No map yet", on ? "Lay the lidar on its side on something that turns, then start a scan. You can also open a saved recording." : "Connect the lidar to scan a room, or open a saved recording."];
  empty.classList.toggle("gone", !text); if (text) { empty.children[0].textContent = text[0]; empty.children[1].textContent = text[1]; }
  $("reopen").hidden = !(view === "map" && text && s.reopen);
  if (step !== null && scan?.mode === "step" && scan.count > step) beep();
  step = scan?.mode === "step" ? scan.count : null;
  load(s);
}

function guide(scan) {
  const spin = scan.mode === "spin", c = $("capture"); $("redo").hidden = spin; $("dial").hidden = scan.state !== "recording"; c.hidden = false; c.disabled = false;
  let title = "One moment", text = "";
  if (scan.state === "waiting" && spin) { title = "Start it spinning"; text = "The chart should show a side view of the room, with a flat floor and ceiling. Turn the lidar slowly counterclockwise, then press Space."; c.textContent = "Start recording"; }
  else if (scan.state === "recording") { title = `${Math.floor(scan.elapsed)} seconds`; const lap = scan.elapsed / scan.pace, sharp = lap < 1.1 ? "Keep going past one full circle." : lap < 2 ? "Enough for a room. Keep going for more detail." : lap < 3 ? "Good detail. A third circle makes it finer." : "Fine detail. Finish whenever you like."; text = `${(scan.turns || 0).toLocaleString()} slices so far. Keep pace with the needle. ${sharp} Press Space to finish.`; c.textContent = "Finish"; dial(scan.elapsed / scan.pace); }
  else if (scan.state === "working" || scan.state === "done") { title = "Building the room"; text = "Working out how the lidar sat and turned, then straightening the walls. The bar shows how far it is."; c.hidden = true; }
  else if (!spin) { const wait = scan.state === "waiting"; title = wait ? `Turn to ${scan.target}°` : "Hold still"; text = wait ? `${scan.count} of ${scan.total} done. Let go of the lidar, then press Space.` : "Capturing. Wait for the beep."; c.textContent = "Capture"; c.disabled = !wait; $("redo").disabled = !wait || !scan.count; }
  else c.hidden = true;
  $("guideTitle").textContent = title; $("guideText").textContent = text;
}
function guideObject(o) {
  const c = $("capture"); $("redo").hidden = true; $("dial").hidden = o.state !== "recording"; c.hidden = o.state !== "recording"; c.disabled = false; c.textContent = "Finish";
  $("guideTitle").textContent = o.state === "recording" ? `${Math.floor(o.elapsed)} seconds` : "Building the object";
  $("guideText").textContent = o.state === "recording" ? "Turn the turntable, not the lidar. The object should be at the top of the chart, at 0°. Keep pace with the needle for 3 or more circles, then press Space." : "Finding the turntable's center and wrapping a surface around the points.";
  if (o.state === "recording") dial(o.elapsed / 25 % 1);
}
function dial(circles) {
  const c = $("dial").getContext("2d"), a = -circles * 2 * Math.PI - Math.PI / 2; c.clearRect(0, 0, 280, 280); c.lineCap = "round";
  c.strokeStyle = "#c3d1d2"; c.lineWidth = 14; c.beginPath(); c.arc(140, 140, 118, 0, 7); c.stroke();
  c.strokeStyle = "#a3195b"; c.beginPath(); c.arc(140, 140, 118, -Math.PI / 2, circles >= 1 ? -Math.PI / 2 - 6.2831 : a, true); c.stroke();
  c.strokeStyle = "#1d3345"; c.lineWidth = 8; c.beginPath(); c.moveTo(140, 140); c.lineTo(140 + Math.cos(a) * 92, 140 + Math.sin(a) * 92); c.stroke();
}
function beep() { tickSound ??= new AudioContext(); const o = tickSound.createOscillator(), g = tickSound.createGain(); g.gain.value = 0.1; o.frequency.value = 660; o.connect(g).connect(tickSound.destination); o.start(); o.stop(tickSound.currentTime + 0.12); }

function floors(s, on) {
  const busy = !!s.scan || !!s.walk || !!s.watching; $("floorBox").hidden = !s.flat || !!s.walk; if (!s.flat) { if (housed) { housed = ""; map.setHouse(null); $("whole").checked = false; } map.setMe(null); return; }
  const list = JSON.stringify([s.floors, s.floor]);
  if ($("floors").dataset.list !== list) {
    $("floors").dataset.list = list; $("floors").innerHTML = s.floors.map(() => "<button></button>").reverse().join("");
    [...$("floors").children].forEach((b, k) => { const i = s.floors.length - 1 - k; b.textContent = s.floors[i].name; b.ariaPressed = i === s.floor; b.onclick = () => send("/floor", { show: i }); });
    $("floorName").value = s.floors[s.floor].name; $("nudgeHelp").textContent = `If ${s.floors[s.floor].name} doesn't sit right over the others, move it.`;
  }
  $("floorTools").hidden = s.floors.length < 2; if (s.floors.length < 2) $("whole").checked = false; if (document.activeElement !== $("storey")) $("storey").value = long(s.storey);
  document.querySelectorAll("[data-add]").forEach(b => b.disabled = busy || !!s.find); $("dropFloor").disabled = busy || !!s.find;
  $("find").disabled = !s.find && (!on || busy); $("find").textContent = s.find ? "Stop showing where I am" : "Show where I am"; $("find").ariaPressed = !!s.find;
  const t = !s.find ? on ? "" : "Connect the lidar to see yourself on this map." : s.find.status === "found" ? `You're on ${s.floors[s.find.floor]?.name || "the map"}.` : s.find.status === "lost" ? "Lost sight of the map. Keep walking, slowly." : "Looking for you. Hold the lidar flat and walk a few steps.";
  $("findText").hidden = !t; $("findText").textContent = t; if (!s.find) map.setMe(null);
}
async function house(s) {                  // stack the floors, or put them away again
  const want = $("whole").checked && s.floors.length > 1 ? s.map + ":" + s.floor : ""; if (want === housed) return;
  const first = !housed; housed = want; if (!want) return map.setHouse(null);
  try { const all = await (await ask("/house")).json(); if (housed === want) { map.setHouse(all, s.floor); if (first) map.lookAtHouse(); } } catch (e) { toast(e.message); }
}
function about(a) {
  const text = a.leaving ? "Starting the new version. This window will close." : a.status === "downloading" ? `Downloading, ${Math.round(a.progress * 100)}%` : a.status === "failed" ? "The update didn't download. Check your internet connection." : a.update ? `Version ${a.update} is ready.` : a.canInstall ? "Install C1 Viewer to get a Start menu icon and updates." : "";
  $("appBox").hidden = !text; $("appText").textContent = text; $("appGo").hidden = a.leaving || a.status === "downloading"; $("appGo").textContent = a.status === "failed" ? "Try again" : a.update ? "Update and restart" : "Install";
  $("appGo").onclick = () => send(a.update ? "/update" : "/install"); $("appGo").disabled = !!(app.state.scan || app.state.walk || app.state.watching); if (a.leaving) setTimeout(() => window.close(), 700);
}

// The fine surface takes a while, so it replaces the quick one when it's ready.
async function sharpen(version) {
  try { const fine = await (await ask("/shape")).arrayBuffer(); if (known === version && app.state.map === version) { map.setShape(fine); map.wake(); } } catch { /* the quick one stays */ }
}

// The whole room as a mesh is large, so it's only made when it's asked for.
let skinned = -1, skinning = false;
async function mesh() {
  if (skinning || skinned === known || !app.state.scans || app.state.flat || app.state.object) return;
  const version = known; skinning = true;
  try { const all = await (await ask("/shape?all=1")).arrayBuffer(); if (known === version) { map.setSkin(all); skinned = version; map.wake(); } } catch (e) { toast(e.message); skinned = version; }
  skinning = false; if (known !== version && wantsMesh()) mesh();
}
const wantsMesh = () => document.querySelector("[data-look=mesh]").ariaPressed === "true";

async function load(s) {
  if (loading || s.map === known || s.scan && s.scan.mode === "spin") return;
  loading = true;
  const version = s.map, now = s.flat + "" + s.object, more = s.scans !== scansShown || now !== wasKind || s.object; wasKind = now;
  try {
    let item = null; if (s.object) item = await (await ask("/object")).arrayBuffer();
    map.setKind(item && { width: 0 }); map.setPoints(await (await ask(tidy && !s.object && !s.flat && !s.scan ? "/points?clean=1" : "/points")).arrayBuffer(), more);
    if (!s.scan) {
      let room = null; if (s.scans && !item) try { room = await (await ask("/room")).json(); } catch { /* too little to build a room from yet */ }
      if (item) { map.setObject(item); map.setLook("solid"); } else { map.setRoom(room); if (!room) map.setLook("points"); } document.querySelectorAll("[data-look=solid],[data-look=both]").forEach(b => b.disabled = !room && !item); document.querySelector("[data-look=mesh]").disabled = !room || room.flat;
      if (room && !room.flat) map.setShape(await (await ask("/shape?quick=1")).arrayBuffer());
      map.setNotes(await (await ask("/notes")).json());
      if (item) { $("top").value = 1000; $("bottom").value = 0; map.clip(); } else if (more && s.scans) map.hideCeiling(); scansShown = s.scans; $("paint").options[3].hidden = true; if ($("paint").value === "change") $("paint").value = "height"; map.setPaint();
    }
    house(s); known = version; if (s.scans && !s.scan && !s.object && !s.flat && !s.solving) sharpen(version); if (tidy && document.querySelector("[data-look=points]").ariaPressed === "true") press($("look"), "look", s.object || s.flat ? "points" : "clean");
    document.querySelector("[data-look=clean]").disabled = s.object || s.flat; if (wantsMesh()) { if (s.flat) { map.setLook("solid"); } else mesh(); }
  } catch (e) { toast(e.message); known = version; }
  loading = false; map.wake(); if (app.state.map !== known) load(app.state);
}

async function showChanges() {
  try { const info = map.setChanges(await (await ask("/changes")).arrayBuffer()); $("paint").options[3].hidden = false; $("paint").value = "change"; $("compareText").textContent = `${info.appeared.length} new, ${info.gone.length} gone. New things are pink and missing things are blue.${info.sure ? "" : " Not sure the two maps line up, so check this by eye."}`; }
  catch (e) { toast(e.message); }
}
function start(adding) {
  if (!adding && (app.state.scans > 1 || app.state.flat || app.state.object) && !confirm("Start a new map? This clears the one you have. Save it first to keep it.")) return;
  send("/start", { mode: $("mode").value, step: +$("step").value, table: $("table").value || null, passes: +$("passes").value, adding });
}
document.querySelectorAll("#units button").forEach(b => b.onclick = () => send("/units", { units: b.dataset.units }));
document.querySelectorAll("#views button").forEach(b => b.onclick = () => setView(b.dataset.view));

document.querySelectorAll("#look button").forEach(b => b.onclick = () => {
  const want = b.dataset.look === "clean", swap = want !== tidy && (want || b.dataset.look !== "solid" && b.dataset.look !== "mesh"); if (swap) { tidy = want; known = -1; if ($("size").value === (tidy ? "5" : "7")) { $("size").value = tidy ? 7 : 5; map.setPaint(); } }
  map.setLook(want ? "points" : b.dataset.look); press($("look"), "look", b.dataset.look); if (swap) load(app.state); if (b.dataset.look === "mesh") mesh();
});
document.querySelectorAll("#cameras button").forEach(b => b.onclick = () => { map.setCamera(b.dataset.camera); b.blur(); });
document.querySelectorAll("#measures [data-measure]").forEach(b => b.onclick = () => { if (map.hasMap()) map.setTool(b.dataset.measure); b.blur(); });
const save = async what => {
  try { const r = await ask("/export?type=" + (what === "glb" && wantsMesh() ? "skin" : what) + (what === "ply" && tidy && !app.state.object && !app.state.flat ? "&clean=1" : "")); download(await r.blob(), r.headers.get("Content-Disposition").match(/"(.+)"/)[1]); } catch (e) { toast(e.message); }
};
document.querySelectorAll("[data-save]").forEach(b => b.onclick = () => save(b.dataset.save)); $("failed").onclick = () => save("npz");
button("connect", () => app.state.source ? send("/disconnect") : send("/connect", { port: $("port").value }));
button("refresh", () => send("/refresh")); button("fill", () => send("/fill")); button("next", () => send("/next")); button("remove", () => send("/remove")); button("redo", () => send("/redo"));
button("capture", e => { e.target.blur(); send(app.state.watching ? "/stop" : "/capture"); }); button("clear", () => map.clearMarks()); button("picture", () => map.picture());
button("scan", e => { e.target.blur(); app.state.scan || app.state.watching ? send("/stop") : start(false); }); button("add", e => { e.target.blur(); start(true); });
button("walkGo", e => { e.target.blur(); if (app.state.walk) return send("/walked"); if (adding) { send("/walk", { side: adding }); adding = null; return; } if (app.state.scans && !confirm("Start a new map by walking? This clears the one you have. Save it first to keep it.")) return; send("/walk"); });
document.querySelectorAll("[data-add]").forEach(b => b.onclick = () => { adding = b.dataset.add; setView("walk"); });
button("walkFile", () => $("floorFile").click());
$("floorFile").onchange = async () => { const f = $("floorFile").files[0], side = adding; $("floorFile").value = ""; if (!f || !side) return; adding = null; try { await ask(`/open?name=${encodeURIComponent(f.name)}&side=${side}`, f, true); setView("map"); } catch (e) { toast(e.message); } };
$("whole").onchange = () => { if ($("whole").checked && $("look").querySelector("[data-look=solid]").ariaPressed !== "true") map.setLook("solid"); house(app.state); };
$("floorName").onchange = () => send("/floor", { name: $("floorName").value });
$("storey").onchange = () => { const v = parseLength($("storey").value); $("storey").blur(); if (v > 0) send("/floor", { height: v }); else toast("Type the height like 9' or 2.7 m."); };
document.querySelectorAll("[data-nudge]").forEach(b => b.onclick = () => send("/floor", { move: b.dataset.nudge.split(",").map(v => v * 0.1) }));
button("turnFloor", () => send("/floor", { turn: 90 })); button("dropFloor", () => { if (confirm("Remove this floor from the house? Save the map first to keep it.")) send("/floor", { remove: true }); });
button("find", () => { if (!app.state.find) { map.setCamera("plan"); map.setLook("solid"); $("whole").checked = false; house(app.state); } send("/find"); });
button("reopen", () => send("/reopen")); button("before", () => send("/before")); button("compare", showChanges); button("uncheck", () => send("/uncheck"));
button("report", async e => {
  const b = e.target; b.disabled = true; b.textContent = "Making the report";
  try {
    const choices = Object.fromEntries(["coats", "waste", "paintPrice", "floorPrice"].map(k => [k, $(k).value])); choices.title = $("reportTitle").value;
    const picture = await map.portrait(), text = new TextEncoder().encode(JSON.stringify(choices)), r = await ask("/report", new Blob([new Uint32Array([text.length]), text, ...(picture ? [picture] : [])]), true);
    download(await r.blob(), "room-report.pdf"); toast("Report saved to your downloads.");
  } catch (x) { toast(x.message); }
  b.disabled = false; b.textContent = "Make report";
});
button("saveTopic", () => send("/phone", { topic: $("topic").value.trim() }).then(ok => { if (ok && $("topic").value) $("sendAlerts").checked = true; $("topic").blur(); }));
button("testAlert", () => send("/alert", { text: "Test from C1 Viewer", test: true }).then(ok => { if (ok) toast("Test sent. Check your phone."); }));
button("open", () => $("files").click());
async function openFiles(files) { let any = false; for (const f of files) try { await ask("/open?name=" + encodeURIComponent(f.name), f, true); any = true; } catch (e) { toast(e.message); } if (any) setView("map"); }
button("addSaved", () => $("addFile").click());
$("addFile").onchange = async () => { const files = [...$("addFile").files]; $("addFile").value = ""; for (const f of files) try { await ask("/open?add=1&name=" + encodeURIComponent(f.name), f, true); } catch (e) { toast(e.message); } };
$("files").onchange = async () => { const files = [...$("files").files]; $("files").value = ""; await openFiles(files); };
// Files can also be dropped anywhere on the window.
addEventListener("dragover", e => { if (e.dataTransfer?.types.includes("Files")) { e.preventDefault(); e.dataTransfer.dropEffect = $("open").disabled ? "none" : "copy"; } });
addEventListener("drop", e => { if (!e.dataTransfer?.types.includes("Files")) return; e.preventDefault(); const files = [...e.dataTransfer.files]; if ($("open").disabled) toast("Finish or stop the scan first, then open the map."); else openFiles(files); });
$("mode").onchange = apply; $("size").oninput = map.setPaint; $("paint").onchange = () => { known = -1; load(app.state); };
$("top").oninput = () => { if (+$("top").value < +$("bottom").value + 20) $("bottom").value = $("top").value - 20; map.clip(); };
$("bottom").oninput = () => { if (+$("bottom").value > +$("top").value - 20) $("top").value = +$("bottom").value + 20; map.clip(); };
for (const k of ["roll", "offset", "near"]) $(k).onchange = () => { if ($(k).value !== "") send("/adjust", { [k]: +$(k).value }); };
$("reverse").onchange = () => send("/adjust", { reverse: $("reverse").checked });
addEventListener("keydown", e => {        // the space bar works the guide, once per press
  if (e.code !== "Space" || e.target.matches("input,select,button,summary")) return;
  e.preventDefault(); if (!e.repeat && !$("guide").hidden && !$("capture").hidden && !$("capture").disabled) send(app.state.watching ? "/stop" : "/capture");
});

const events = new EventSource(withKey("/events"));
events.addEventListener("state", e => { const first = !app.state; app.state = JSON.parse(e.data); if (first && app.state.scans) setView("map"); else apply(); });
events.addEventListener("turn", e => { const b = Uint8Array.from(atob(e.data), c => c.charCodeAt(0)); session.record(b); if (!session.replaying()) live.take(b); if (app.state?.walk) walking.take(b); if (app.state?.find) map.setSeen(b); });
events.addEventListener("here", e => { const p = JSON.parse(e.data); map.setMe(p && p[0] === app.state?.floor ? p.slice(1) : null); });
events.onerror = () => toast("Lost touch with the app. If this stays, close this window and open C1 Viewer again.");
live.setup(); map.setup(n => ask("/notes", n).catch(e => toast(e.message))); planner.label(); map.setPaint(); map.setLook("points"); map.setCamera("orbit"); setView("live");
let striped = 0;
(function loop(t) {
  requestAnimationFrame(loop);
  session.tick(t);
  if (view === "walk") walking.draw(); else if (document.body.dataset.stage === "chart") live.draw(view === "map"); else map.draw(t);
  if (t - striped > 250) { striped = t; if (app.state?.walk) walking.load(app.state.walk); session.show(); view === "walk" ? walking.facts(app.state?.walk) : document.body.dataset.stage === "chart" ? live.stripe() : map.facts(); }
})(0);
window.c1 = app;
