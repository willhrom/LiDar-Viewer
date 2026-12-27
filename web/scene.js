// The 3D map: points, solid room, cameras and measuring.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { mergeVertices } from "three/addons/utils/BufferGeometryUtils.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { tag } from "./live.js";
import * as planner from "./planner.js";
import { $, app, area, download, fit, long, press, readout, short, volume } from "./util.js";

const canvas = $("gl"), V = THREE.Vector3, rad = Math.PI / 180;
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance" });
renderer.shadowMap.enabled = true; renderer.localClippingEnabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
const scene = new THREE.Scene(), deep = new THREE.Color("#12304a"); scene.background = deep;
const pm = new THREE.PMREMGenerator(renderer); scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture; scene.environmentIntensity = 0.42;
const sun = new THREE.DirectionalLight("#fff1d6", 1.7); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0006; sun.shadow.normalBias = 0.03; scene.add(sun, sun.target);

const eye = new THREE.PerspectiveCamera(50, 1, 0.05, 200), above = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);
eye.up.set(0, 0, 1); above.up.set(0, 1, 0);
const orbit = new OrbitControls(eye, canvas), pan = new OrbitControls(above, canvas);
for (const c of [orbit, pan]) { c.enableDamping = true; c.dampingFactor = 0.12; c.zoomToCursor = true; c.addEventListener("change", () => dirty = true); }
orbit.maxPolarAngle = Math.PI * 0.95; pan.enableRotate = false; pan.mouseButtons.LEFT = THREE.MOUSE.PAN;

// Points, drawn with eye-dome lighting: edges darken where depth jumps, so shapes read clearly.
const paint = new THREE.ShaderMaterial({
  uniforms: { size: { value: 3 }, low: { value: -99 }, high: { value: 99 }, from: { value: 0 }, to: { value: 1 }, mode: { value: 0 }, grain: { value: 1 }, zoom: { value: 1 } },
  vertexShader: `attribute float range; attribute float scan; uniform float size, low, high, from, to, zoom, grain; uniform int mode; varying vec3 tint; varying float keep;
    vec3 ramp(float t) { t = clamp(t, 0., 1.) * 4.;
      vec3 a = vec3(.020,.105,.340), b = vec3(.028,.366,.392), c = vec3(.323,.672,.434), d = vec3(.888,.672,.292), e = vec3(.930,.888,.775);
      return t < 1. ? mix(a,b,t) : t < 2. ? mix(b,c,t-1.) : t < 3. ? mix(c,d,t-2.) : mix(d,e,t-3.); }
    vec3 change(float i) { return i < .5 ? vec3(.09,.17,.23) : i < 1.5 ? vec3(1.,.21,.45) : vec3(.25,.75,1.); }
    vec3 group(float i) { int k = int(mod(i + .5, 6.)); return k == 0 ? vec3(.323,.672,.434) : k == 1 ? vec3(1.,.21,.45) : k == 2 ? vec3(.888,.56,.12) : k == 3 ? vec3(.16,.62,.85) : k == 4 ? vec3(.62,.42,.95) : vec3(.93,.89,.78); }
    void main() { vec4 p = modelViewMatrix * vec4(position, 1.); gl_Position = projectionMatrix * p;
      keep = position.z >= low && position.z <= high ? 1. : 0.;
      tint = mode == 3 ? change(scan) : mode == 2 ? group(scan) : ramp(mode == 1 ? range / 7. : (position.z - from) / (to - from));
      gl_PointSize = keep * (projectionMatrix[3][3] == 1. ? size * zoom : clamp(size * zoom * 3.2 * grain / -p.z, 1.5, 26.)); }`,
  fragmentShader: `varying vec3 tint; varying float keep; void main() { vec2 q = gl_PointCoord - .5; if (keep < .5 || dot(q, q) > .25) discard; gl_FragColor = vec4(tint, 1.); }`
});
const target = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 });
target.depthTexture = new THREE.DepthTexture(4, 4, THREE.UnsignedIntType);
const finish = new THREE.ShaderMaterial({
  uniforms: { color: { value: target.texture }, depth: { value: target.depthTexture }, step: { value: new THREE.Vector2() }, near: { value: 0.1 }, far: { value: 100 }, flat_: { value: 0 }, strength: { value: 1 } },
  vertexShader: `varying vec2 at; void main() { at = uv; gl_Position = vec4(position.xy, 0., 1.); }`,
  fragmentShader: `uniform sampler2D color, depth; uniform vec2 step; uniform float near, far, flat_, strength; varying vec2 at;
    float d(vec2 p) { float z = texture2D(depth, p).r; if (z > .99999) return 12.; return flat_ > .5 ? (near + z * (far - near)) * .35 : log2(near * far / (far - z * (far - near))); }
    void main() { float here = d(at), sum = 0.; for (int i = 0; i < 8; i++) { float a = float(i) * .7854; sum += max(0., here - d(at + vec2(cos(a), sin(a)) * step)); }
      gl_FragColor = vec4(texture2D(color, at).rgb * (here > 11. ? 1. : exp(-min(sum / 8., .35) * 5. * strength)), 1.);
      #include <colorspace_fragment>
    }`, depthTest: false, depthWrite: false, toneMapped: false
});
const last = new THREE.Scene(), flatCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), finish); quad.frustumCulled = false; last.add(quad);

const planes = [new THREE.Plane(new V(0, 0, -1), 99), new THREE.Plane(new V(0, 0, 1), 99)];
const solid = new THREE.Group(), skin = new THREE.Group(); scene.add(solid, skin, planner.group);
let points = null, room = null, thing = null, places = [], camera = eye, mode = "orbit", look = "points";
let bounds = { low: -1, high: 2, x: 0, y: 0, size: 4 }, dirty = true;
let tool = null, picks = [], marks = [], hover = null, clumps = [], saveNotes = () => {}, moving = null;
export const hasMap = () => !!points;
const size = m => thing ? short(m) : long(m);

export function setPoints(buffer, refit) {
  if (points) { scene.remove(points); points.geometry.dispose(); points = null; }
  const v = new DataView(buffer), n = v.getUint32(0, true), sizes = []; places = [];
  for (let i = 0; i < n; i++) { sizes.push(v.getUint32(4 + i * 12, true)); places.push([v.getFloat32(8 + i * 12, true), v.getFloat32(12 + i * 12, true)]); }
  const xyz = new Float32Array(buffer.slice(4 + n * 12)), count = xyz.length / 3;
  dirty = true;
  if (!count) { places = []; return; }
  const range = new Float32Array(count), scan = new Float32Array(count);
  let k = 0; sizes.forEach((size, s) => { for (let i = 0; i < size; i++, k++) { range[k] = Math.hypot(xyz[3 * k] - places[s][0], xyz[3 * k + 1] - places[s][1], xyz[3 * k + 2]); scan[k] = s; } });
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(xyz, 3));
  g.setAttribute("range", new THREE.BufferAttribute(range, 1)); g.setAttribute("scan", new THREE.BufferAttribute(scan, 1));
  points = new THREE.Points(g, paint); points.frustumCulled = false; scene.add(points);
  const pick = axis => { const a = []; for (let i = axis, s = 3 * Math.max(1, Math.floor(count / 20000)); i < xyz.length; i += s) a.push(xyz[i]); a.sort((p, q) => p - q); return q => a[Math.min(a.length - 1, Math.floor(q * a.length))]; };
  const x = pick(0), y = pick(1), z = pick(2);
  bounds = { low: z(0.002), high: z(0.995), x: (x(0.01) + x(0.99)) / 2, y: (y(0.01) + y(0.99)) / 2, size: Math.max(x(0.99) - x(0.01), y(0.99) - y(0.01), thing ? 0.1 : 2) };
  paint.uniforms.grain.value = thing ? bounds.size / 9 : 1; eye.near = above.near = thing ? 0.01 : 0.05; eye.far = thing ? 20 : 200; eye.updateProjectionMatrix();
  if (thing) bounds.low = 0;
  paint.uniforms.from.value = bounds.low; paint.uniforms.to.value = bounds.high - (thing ? 0 : 0.1);
  if (refit) frame();
  clumps = [];
  clip();
}

function raise(r, into) {               // the walls, glass, floor and furniture of one room
  const make = (color, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.85, side: THREE.DoubleSide, ...extra });
  const wall = make("#e9e6dc");
  for (const [x1, y1, x2, y2, low, top] of r.boxes) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(Math.hypot(x2 - x1, y2 - y1), 0.1, 1), wall);
    m.position.set((x1 + x2) / 2, (y1 + y2) / 2, 0); m.userData = { low, top }; m.rotation.z = Math.atan2(y2 - y1, x2 - x1); m.castShadow = m.receiveShadow = true; into.add(m);
  }
  for (const o of r.openings) {
    const [x1, y1, x2, y2] = o.line, m = new THREE.Mesh(new THREE.PlaneGeometry(Math.hypot(x2 - x1, y2 - y1), o.high - o.low), make("#8fd0e6", { transparent: true, opacity: 0.35, roughness: 0.1 }));
    m.position.set((x1 + x2) / 2, (y1 + y2) / 2, (o.low + o.high) / 2); m.rotation.set(Math.PI / 2, 0, 0); m.rotateY(Math.atan2(y2 - y1, x2 - x1)); into.add(m);
  }
  for (const [, edge] of r.outlines) {
    const f = new THREE.Mesh(new THREE.ShapeGeometry(new THREE.Shape(edge.map(p => new THREE.Vector2(...p)))), make("#8f8468", { roughness: 0.75 }));
    f.position.z = r.floor + 0.002 * into.children.length / 100; f.receiveShadow = true; into.add(f);
  }
  if (r.things.length) {
    const m = new THREE.InstancedMesh(new THREE.BoxGeometry(0.1, 0.1, 1), make("#ffffff"), r.things.length), a = new THREE.Color("#2c6e8f"), b = new THREE.Color("#9fcfca");
    r.things.forEach(([x, y, top], i) => { const h = top - r.floor; m.setColorAt(i, a.clone().lerp(b, Math.min(1, h / 1.8))); });
    m.castShadow = m.receiveShadow = true; m.frustumCulled = false; m.userData.things = r.things; into.add(m);
  }
}
export function setRoom(r) {
  room = r; planner.setRoom(r);
  solid.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); solid.clear();
  dirty = true;
  if (!r) return;
  setSkin(null); raise(r, solid);
  if (r.flat) { bounds.low = r.floor; bounds.high = r.ceiling; paint.uniforms.from.value = -2; paint.uniforms.to.value = 0.5; }
  sun.position.set(bounds.x - 5, bounds.y - 7, r.ceiling + 9); sun.target.position.set(bounds.x, bounds.y, r.floor);
  const s = bounds.size * 0.85; Object.assign(sun.shadow.camera, { left: -s, right: s, top: s, bottom: -s, near: 1, far: 40 }); sun.shadow.camera.updateProjectionMatrix();
  clip();
}

// The whole house: every floor's walls, stacked. The floor being shown keeps the origin.
const house = new THREE.Group(); scene.add(house); let stacked = null;
export function setHouse(floors, now, cut) {
  house.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); house.clear(); stacked = floors?.length > 1 ? floors : null; dirty = true;
  if (!stacked) return;
  const base = floors[now] || floors[0];
  floors.forEach((f, i) => {
    const g = new THREE.Group(), last = i === floors.length - 1; raise(f.room, g); g.userData.floor = i;
    // Leave the ceiling out, and cut the top floor's walls a little so that you can see in.
    for (const m of g.children) if (m.userData.top !== undefined) { const low = m.userData.low, high = m.userData.top - (last ? 0.16 : 0); m.scale.z = Math.max(0.001, high - low); m.position.z = (low + high) / 2; }
    g.rotation.z = f.pose[0] * rad; g.position.set(f.pose[1], f.pose[2], f.z); house.add(g);
  });
  const a = -base.pose[0] * rad; house.rotation.z = a; house.position.set(-(base.pose[1] * Math.cos(a) - base.pose[2] * Math.sin(a)), -(base.pose[1] * Math.sin(a) + base.pose[2] * Math.cos(a)), -base.z);
  const top = floors.at(-1).z - base.z + 3; sun.position.z = top + 12; sun.shadow.camera.far = 60; sun.shadow.camera.updateProjectionMatrix();
}
export const lookAtHouse = () => { if (!stacked) return; const { x, y, size } = bounds, n = stacked.length; setCamera("orbit"); orbit.target.set(x, y, (n - 1) * 1.1); eye.position.set(x - size * 0.75, y - size * 1.25, size * 0.75 + n * 2.2); orbit.update(); dirty = true; };

// Where the lidar is right now, on the floor being shown: [x, y, heading].
let me = null, seen = null;
export function setMe(p) { me = p; dirty = true; }
export function setSeen(bytes) { seen = bytes && new Uint16Array(bytes.buffer, 0, bytes.length >> 1); if (me) dirty = true; }
function drawMe(c, w, h) {
  if (!me || !room) return;
  const [x, y, a] = me, z = Math.min(room.floor + 1, planes[0].constant), at = (px, py) => toScreen(new V(px, py, z), w, h), s = at(x, y); if (s[2] > 1) return;
  if (seen && mode === "plan") { c.beginPath(); c.moveTo(s[0], s[1]); for (let i = 0; i < seen.length; i += 2) { const b = a - seen[i] / 64 * rad, d = seen[i + 1] / 1000; const q = at(x + Math.cos(b) * d, y + Math.sin(b) * d); c.lineTo(q[0], q[1]); } c.closePath(); c.fillStyle = "#ff7db426"; c.fill(); }
  const tip = at(x + Math.cos(a) * 0.55, y + Math.sin(a) * 0.55), l = at(x + Math.cos(a + 2.5) * 0.4, y + Math.sin(a + 2.5) * 0.4), r = at(x + Math.cos(a - 2.5) * 0.4, y + Math.sin(a - 2.5) * 0.4);
  c.fillStyle = "#ff7db4"; c.strokeStyle = "#fff"; c.lineWidth = 2.5; c.lineJoin = "round"; c.beginPath(); c.moveTo(tip[0], tip[1]); c.lineTo(l[0], l[1]); c.lineTo(s[0], s[1]); c.lineTo(r[0], r[1]); c.closePath(); c.stroke(); c.fill();
}

// A scanned object: a smooth skin over the points, standing on a disc.
export const setKind = info => { thing = info; if (thing && mode === "walk") setCamera("orbit"); };
export function setObject(buffer) {
  const n = new DataView(buffer).getUint32(0, true), info = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, n)));
  room = null; planner.setRoom(null); solid.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); solid.clear(); thing = info;
  let g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buffer.slice(4 + n + info.points * 12)), 3)); g = mergeVertices(g, 1e-5); g.computeVertexNormals();
  const skin = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: "#e3d3b4", roughness: 0.55, side: THREE.DoubleSide })); skin.castShadow = skin.receiveShadow = true; solid.add(skin);
  const r = bounds.size * 0.95, disc = new THREE.Mesh(new THREE.CylinderGeometry(r, r, r * 0.05, 90), new THREE.MeshStandardMaterial({ color: "#2c6e8f", roughness: 0.8 })); disc.rotation.x = Math.PI / 2; disc.position.set(bounds.x, bounds.y, -r * 0.025 - 0.0005); disc.receiveShadow = true; solid.add(disc);
  sun.position.set(bounds.x - bounds.size * 2, bounds.y - bounds.size * 3, info.height + bounds.size * 4); sun.target.position.set(bounds.x, bounds.y, 0); const s = bounds.size * 1.4; Object.assign(sun.shadow.camera, { left: -s, right: s, top: s, bottom: -s, near: 0.01, far: bounds.size * 12 }); sun.shadow.camera.updateProjectionMatrix(); sun.shadow.bias = -0.002; sun.shadow.normalBias = bounds.size * 0.004;
  clip();
}

// The furniture's real surface, in place of the blocks. It arrives a moment after the walls.
export function setShape(buffer) {
  const m = surface(buffer); if (!m) return;
  const blocks = solid.children.find(m => m.userData.things || m.userData.shape); if (blocks) { solid.remove(blocks); blocks.geometry.dispose(); blocks.material.dispose(); }
  m.userData.shape = true; solid.add(m); clip();
}
// The whole room as one surface, walls and all.
export function setSkin(buffer) {
  skin.children.forEach(m => { m.geometry.dispose(); m.material.dispose(); }); skin.clear();
  const m = buffer && surface(buffer, "#2b74a3", "#8fd0ee"); if (m) { m.castShadow = m.receiveShadow = false; m.material.emissive.set("#16405c"); skin.add(m); } dirty = true; return !!m;
}
function surface(buffer, from = "#3f86a6", to = "#a8dcd0") {
  const [n, t] = new Uint32Array(buffer, 0, 2); if (!t || !room) return null;
  const g = new THREE.BufferGeometry(), xyz = new Float32Array(buffer, 8, n * 3), color = new Float32Array(n * 3);
  const a = new THREE.Color(from), b = new THREE.Color(to), c = new THREE.Color();
  for (let i = 0; i < n; i++) { c.copy(a).lerp(b, Math.min(1, Math.max(0, (xyz[3 * i + 2] - room.floor) / 2))); c.toArray(color, 3 * i); }
  g.setAttribute("position", new THREE.BufferAttribute(xyz, 3)); g.setAttribute("color", new THREE.BufferAttribute(color, 3));
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer, 8 + n * 12, t * 3), 1)); g.computeVertexNormals();
  const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8, side: THREE.DoubleSide, clippingPlanes: planes })); m.castShadow = m.receiveShadow = true; return m;
}

export function clip() {
  const span = bounds.high - bounds.low, top = +$("top").value / 1000, bottom = +$("bottom").value / 1000;
  const high = top >= 1 ? 99 : bounds.low + span * top, low = bottom <= 0 ? -99 : bounds.low + span * bottom;
  paint.uniforms.high.value = planes[0].constant = high; paint.uniforms.low.value = low; planes[1].constant = -low;
  for (const m of solid.children) if (thing && m.material) m.material.clippingPlanes = top >= 1 && bottom <= 0 ? null : planes;
  const base = room ? room.floor : bounds.low;
  // Walls and furniture are shortened, not sliced, so that they keep solid tops.
  for (const m of solid.children) {
    const u = m.userData;
    if (u.things) { const t = new THREE.Matrix4(); u.things.forEach(([x, y, top], i) => { const a = Math.max(room.floor, low), b = Math.min(top, high); t.makeScale(1, 1, Math.max(0, b - a)).setPosition(x, y, (a + b) / 2); m.setMatrixAt(i, t); }); m.instanceMatrix.needsUpdate = true; m.computeBoundingSphere(); }
    else if (u.top !== undefined) { const a = Math.max(u.low, low), b = Math.min(u.top, high); u.shown = b - a > 0.005; m.scale.z = Math.max(0.001, b - a); m.position.z = (a + b) / 2; }
  }
  $("topText").textContent = top >= 1 ? "Nothing" : size(high - base); $("bottomText").textContent = bottom <= 0 ? "Nothing" : size(low - base);
  dirty = true;
}
export function hideCeiling() {          // start with a view into the room
  const top = (room ? room.ceiling : bounds.high) - 0.07; $("top").value = Math.round((top - bounds.low) / (bounds.high - bounds.low) * 1000); clip();
}
export function setLook(v) { look = v; press($("look"), "look", v); dirty = true; }
export function setPaint() { paint.uniforms.mode.value = { height: 0, range: 1, scan: 2, change: 3 }[$("paint").value]; paint.uniforms.size.value = +$("size").value; $("sizeText").textContent = $("size").value; dirty = true; }

// Cameras ------------------------------------------------------------------
function frame() {
  const { x, y, size } = bounds;
  frameEye();
  pan.target.set(x, y - size * 0.06, 0); above.position.set(x, y - size * 0.06, 50); above.zoom = 1; layout(true);
  if (mode === "walk") setCamera("walk");
}
const keys = new Set(); let turn = 0, tilt = 0, held = null;
export function setCamera(v) {
  mode = v; camera = v === "plan" ? above : eye; orbit.enabled = v === "orbit"; pan.enabled = v === "plan"; press($("cameras"), "camera", v); keys.clear();
  if (v === "walk") {
    const p = places.at(-1) || [bounds.x, bounds.y], floor = room ? room.floor : bounds.low;
    eye.position.set(p[0], p[1], Math.min(floor + 1.6, bounds.high - 0.25)); tilt = -0.05; turn = Math.atan2(bounds.y - p[1], bounds.x - p[0]) || 0; aim();
  } else if (v === "orbit" && orbit.target.distanceTo(eye.position) < bounds.size * 0.5) frameEye();
  eye.fov = v === "walk" ? 72 : 50; eye.updateProjectionMatrix(); dirty = true; tellHint();
}
function frameEye() {
  const { x, y, size, low, high } = bounds, mid = (low + high) / 2;
  if (thing) { const s = Math.max(size, high - low); orbit.target.set(x, y, mid); eye.position.set(x - s * 0.9, y - s * 1.9, mid + s * 0.95); orbit.update(); return; }
  orbit.target.set(x, y, mid - 0.3); eye.position.set(x - size * 0.5, y - size * 0.95, mid + size * 1.12); orbit.update(); }
function aim() { eye.lookAt(eye.position.x + Math.cos(turn) * Math.cos(tilt), eye.position.y + Math.sin(turn) * Math.cos(tilt), eye.position.z + Math.sin(tilt)); dirty = true; }
function layout(force) {
  const r = canvas.getBoundingClientRect(), k = Math.min(2, devicePixelRatio || 1), w = Math.max(2, Math.floor(r.width * k)), h = Math.max(2, Math.floor(r.height * k));
  if (!force && target.width === w && target.height === h) return;
  renderer.setPixelRatio(1); renderer.setSize(w, h, false); target.setSize(w, h); finish.uniforms.step.value.set(1.4 * k / w, 1.4 * k / h); paint.uniforms.zoom.value = k;
  eye.aspect = w / h; eye.updateProjectionMatrix();
  const half = bounds.size * 0.72; Object.assign(above, { left: -half * Math.max(1, w / h), right: half * Math.max(1, w / h), top: half * Math.max(1, h / w), bottom: -half * Math.max(1, h / w) }); above.updateProjectionMatrix(); dirty = true;
}

// Measuring ------------------------------------------------------------------
const STEPS = { distance: ["Click the first point.", "Click the second point."], height: ["Click a spot to measure the floor-to-ceiling height there."],
  angle: ["Click the first side.", "Click the corner.", "Click the second side."], area: ["Click each corner of an area, on the floor or on a wall. Click the first corner again to finish."] };
export function setTool(v) { tool = tool === v ? null : v; picks = []; hover = null; press($("measures"), "measure", tool); canvas.style.cursor = tool ? "crosshair" : ""; tellHint(); dirty = true; }
export function clearMarks() { marks = []; picks = []; saveNotes(); dirty = true; tellHint(); }
function tellHint() {
  $("hint").textContent = !points ? "" : tool ? STEPS[tool][Math.min(picks.length, STEPS[tool].length - 1)]
    : mode === "walk" ? "W A S D to walk, drag to look around, Q and E to go down and up." : mode === "plan" ? "Drag to move, scroll to zoom." : "Drag to turn, right-drag to move, scroll to zoom.";
}
const toScreen = (p, w, h) => { const q = p.clone().project(camera); return [(q.x + 1) / 2 * w, (1 - q.y) / 2 * h, q.z]; };
const ray = new THREE.Raycaster();
function find(e) {                       // the surface under the pointer
  const r = canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  camera.updateMatrixWorld(); ray.setFromCamera(new THREE.Vector2(mx / r.width * 2 - 1, 1 - my / r.height * 2), camera);
  const floor = room ? room.floor : bounds.low;
  if (tool === "area" || tool === "height") {
    if (tool === "area" && mode !== "plan") {
      if (!picks.length) wall = wallAt(ray);          // the first corner decides which surface it is
      if (wall) return onWall(ray, mx, my, r);
    } else if (!picks.length) wall = null;
    if (tool === "area" || mode === "plan") {
      const hit = ray.ray.intersectPlane(new THREE.Plane(new V(0, 0, 1), -floor), new V()); return hit && snap(hit, mx, my, r, floor);
    }
  }
  let best = null;
  if ((room || thing) && look !== "points") {
    const hit = ray.intersectObjects((look === "mesh" ? skin : solid).children).find(h => h.point.z <= planes[0].constant && h.point.z >= -planes[1].constant);
    if (hit) best = snap(hit.point, mx, my, r, hit.point.z);
  }
  if (!best && points && look !== "solid" && look !== "mesh") {
    const a = points.geometry.attributes.position.array, m = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
    const { low, high } = { low: paint.uniforms.low.value, high: paint.uniforms.high.value }; let score = Infinity, at = -1;
    for (let i = 0; i < a.length; i += 3) {
      const x = a[i], y = a[i + 1], z = a[i + 2]; if (z < low || z > high) continue;
      const w = m[3] * x + m[7] * y + m[11] * z + m[15]; if (w <= 0) continue;
      const dx = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w + 1) / 2 * r.width - mx, dy = (1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w) / 2 * r.height - my, off = dx * dx + dy * dy;
      if (off > 144) continue;
      const depth = camera === eye ? w : (m[2] * x + m[6] * y + m[10] * z + m[14]) * 5, s = depth + Math.sqrt(off) * depth * 0.02; if (s < score) { score = s; at = i; }
    }
    if (at >= 0) best = new V(a[at], a[at + 1], a[at + 2]);
  }
  return best;
}
// The wall under the pointer, or null when that's the floor or a thing.
let wall = null;
const around = () => room.walls.reduce((s, w) => s + Math.hypot(w[2] - w[0], w[3] - w[1]), 0);
function wallAt(ray) {
  if (!room || room.flat) return null;
  const seen = [], { origin: o, direction: d } = ray.ray, floor = d.z < 0 ? (room.floor - o.z) / d.z : Infinity;
  if (look === "solid" || look === "both" || look === "mesh") {
    const hit = ray.intersectObjects((look === "mesh" ? skin : solid).children).find(h => h.point.z <= planes[0].constant && h.point.z >= -planes[1].constant); if (!hit) return null;
    for (const w of room.walls) { const n = Math.hypot(w[2] - w[0], w[3] - w[1]), t = ((hit.point.x - w[0]) * (w[2] - w[0]) + (hit.point.y - w[1]) * (w[3] - w[1])) / n, off = Math.abs((hit.point.x - w[0]) * (w[3] - w[1]) - (hit.point.y - w[1]) * (w[2] - w[0])) / n; if (off < 0.13 && t > -0.12 && t < n + 0.12 && hit.point.z > room.floor + 0.04) seen.push([off, w]); }
  } else for (const w of room.walls) {              // points have no surface, so take the wall behind them that faces us
    const nx = w[3] - w[1], ny = w[0] - w[2], from = nx * (o.x - w[0]) + ny * (o.y - w[1]), middle = nx * (bounds.x - w[0]) + ny * (bounds.y - w[1]), t = -from / (nx * d.x + ny * d.y);
    if (!(t > 0) || t > floor || from * middle < 0) continue;
    const p = o.clone().addScaledVector(d, t), k = ((p.x - w[0]) * (w[2] - w[0]) + (p.y - w[1]) * (w[3] - w[1])) / (nx * nx + ny * ny); if (k > 0 && k < 1 && p.z > room.floor && p.z < room.ceiling) seen.push([t, w]);
  }
  return seen.sort((a, b) => a[0] - b[0])[0]?.[1] || null;
}
function onWall(ray, mx, my, r) {
  const w = wall, near = q => { const s = toScreen(q, r.width, r.height); return Math.hypot(s[0] - mx, s[1] - my) < 14; };
  if (picks.length > 2 && near(picks[0])) return picks[0];
  for (const k of [0, 2]) for (const z of [room.floor, room.ceiling]) { const q = new V(w[k], w[k + 1], z); if (near(q)) return q; }
  const n = new V(w[3] - w[1], w[0] - w[2], 0).normalize(), hit = ray.ray.intersectPlane(new THREE.Plane(n, -(n.x * w[0] + n.y * w[1])), new V());
  if (hit) hit.z = Math.min(room.ceiling, Math.max(room.floor, hit.z)); return hit;
}
function snap(p, mx, my, r, z) {         // corners pull the pointer in
  if (tool === "area" && picks.length > 2) { const s = toScreen(picks[0], r.width, r.height); if (Math.hypot(s[0] - mx, s[1] - my) < 14) return picks[0]; }
  if (room && look !== "points" || tool === "area") for (const w of room?.walls || []) for (const k of [0, 2]) { const q = new V(w[k], w[k + 1], z), s = toScreen(q, r.width, r.height); if (Math.hypot(s[0] - mx, s[1] - my) < 13) return q; }
  return p.clone();
}
function place(p) {
  if (tool === "height") {
    if (room) { const a = new V(p.x, p.y, room.floor), b = new V(p.x, p.y, room.ceiling); marks.push({ kind: "height", points: [a, b] }); }
  } else if (tool === "area") {
    if (picks.length > 2 && p === picks[0]) {
      const q = picks;
      marks.push({ kind: "area", points: q }); picks = [];
    } else picks.push(p);
  } else {
    picks.push(p);
    if (picks.length === { distance: 2, angle: 3 }[tool]) { marks.push({ kind: tool, points: picks }); picks = []; }
  }
  saveNotes(); tellHint(); dirty = true;
}
function describe(m) {
  const [a, b, c] = m.points;
  if (m.kind === "area") return area(m.points.reduce((s, u, i, q) => s.add(new V().crossVectors(u.clone().sub(q[0]), q[(i + 1) % q.length].clone().sub(q[0]))), new V()).length() / 2);
  if (m.kind === "height") return long(b.z - a.z);
  if (m.kind === "angle") return (a.clone().sub(b).angleTo(c.clone().sub(b)) / rad).toFixed(1) + "°";
  const up = Math.abs(a.z - b.z), flat = Math.hypot(a.x - b.x, a.y - b.y);
  const least = thing ? 0.005 : 0.05; return size(a.distanceTo(b)) + (up > least && flat > least ? `  (${size(flat)} across, ${size(up)} up)` : "");
}
function drawMarks() {
  const [c, w, h] = fit($("marks")); c.clearRect(0, 0, w, h);
  if (!points) return;
  const ok = s => s[2] > -1 && s[2] < 1;
  const line = (list, close) => { const s = list.map(p => toScreen(p, w, h)); if (!s.every(ok)) return null; c.beginPath(); s.forEach((p, i) => i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])); if (close) c.closePath(); return s; };
  if (room && look !== "points" && look !== "mesh" && mode !== "walk" && !stacked) for (const [x1, y1, x2, y2] of room.walls) {
    const size = Math.hypot(x2 - x1, y2 - y1), z = Math.min(room.ceiling, planes[0].constant), a = toScreen(new V(x1, y1, z), w, h), b = toScreen(new V(x2, y2, z), w, h);
    if (size > 0.6 && ok(a) && ok(b) && Math.hypot(a[0] - b[0], a[1] - b[1]) > 60) { c.globalAlpha = 0.92; const t = tool === "area" && !room.flat ? `${long(size)}, ${area(size * (room.ceiling - room.floor))}` : long(size); c.font = "600 14px Barlow"; tag(c, t, (a[0] + b[0]) / 2 - c.measureText(t).width / 2, (a[1] + b[1]) / 2, "#f2d693"); c.globalAlpha = 1; }
  }
  drawMe(c, w, h);
  for (const g of clumps) { const s = toScreen(new V(g.at[0], g.at[1], g.at[5]), w, h); if (ok(s)) tag(c, g.text, s[0] - 20, s[1] - 14, g.color); }
  if (!room?.flat && !thing) places.forEach((p, i) => { const s = toScreen(new V(p[0], p[1], 0), w, h); if (!ok(s) || mode === "walk") return; c.strokeStyle = "#f7f2e4"; c.lineWidth = 2; c.beginPath(); c.arc(s[0], s[1], 7, 0, 7); c.moveTo(s[0] - 11, s[1]); c.lineTo(s[0] + 11, s[1]); c.moveTo(s[0], s[1] - 11); c.lineTo(s[0], s[1] + 11); c.stroke(); });
  c.lineWidth = 2.5; c.strokeStyle = c.fillStyle = "#ff7db4";
  const all = [...marks.map(m => [m.points, m]), [hover && tool ? [...picks, hover] : picks, null]];
  for (const [list, m] of all) {
    if (!list.length) continue;
    const s = line(list, m?.kind === "area"); if (!s) continue;
    c.strokeStyle = "#ff7db4"; c.stroke(); if (m?.kind === "area") { c.fillStyle = "#ff7db433"; c.fill(); }
    c.fillStyle = "#ff7db4"; for (const p of s) { c.beginPath(); c.arc(p[0], p[1], 4.5, 0, 7); c.fill(); }
    const live = !m && tool === "distance" && list.length === 2 ? { kind: "distance", points: list } : m;
    if (live) { const mid = live.kind === "angle" ? s[1] : [s.reduce((q, p) => q + p[0], 0) / s.length, s.reduce((q, p) => q + p[1], 0) / s.length]; tag(c, describe(live), mid[0] + 12, mid[1]); }
  }
}

export function facts() {
  if (!points) return readout([]);
  const items = [["Points", points.geometry.attributes.position.count.toLocaleString()]];
  if (thing) items.push(["Width", short(thing.width)], ["Depth", short(thing.depth)], ["Height", short(thing.height)], ["Volume", app.units === "m" ? (thing.volume * 1000).toFixed(2) + " L" : (thing.volume / 0.0254 ** 3).toFixed(0) + " cu in"], ["Circles", thing.circles]);
  else if (room?.flat) items.push(["Floor seen", area(room.area)], ["Walls", long(room.walls.reduce((s, w) => s + Math.hypot(w[2] - w[0], w[3] - w[1]), 0))]);
  else if (room) items.push(["Floor seen", area(room.area)], ["Ceiling height, estimated", long(room.ceiling - room.floor)], ["Volume", volume(room.area * (room.ceiling - room.floor))], ["Walls", long(around())], ["Wall area", area(around() * (room.ceiling - room.floor))]);
  readout(items);
}
function render() {
  const showPoints = look !== "solid" && look !== "mesh" || !room && !thing; skin.visible = look === "mesh" && !stacked; if (points) points.visible = showPoints && !stacked; solid.visible = look !== "points" && look !== "mesh" && !stacked; house.visible = !!stacked; planner.group.visible = !stacked;
  sun.castShadow = mode !== "plan";
  for (const m of solid.children) if (m.userData.top !== undefined) m.visible = m.userData.shown;
  renderer.setRenderTarget(target); renderer.render(scene, camera); renderer.setRenderTarget(null);
  finish.uniforms.near.value = camera.near; finish.uniforms.far.value = camera.far; finish.uniforms.flat_.value = camera === above ? 1 : 0; finish.uniforms.strength.value = showPoints && !stacked ? 1 : 0.3;
  renderer.render(last, flatCamera);
}
let before = 0;
export function draw(time) {
  const dt = Math.min(0.05, (time - before) / 1000); before = time;
  layout(); if (mode === "orbit") orbit.update(); else if (mode === "plan") pan.update();
  if (mode === "walk" && keys.size) {
    const ahead = keys.has("w") - keys.has("s") + keys.has("arrowup") - keys.has("arrowdown"), side = keys.has("d") - keys.has("a") + keys.has("arrowright") - keys.has("arrowleft"), v = 1.8 * dt * (keys.has("shift") ? 2.5 : 1);
    eye.position.x += (Math.cos(turn) * ahead + Math.sin(turn) * side) * v; eye.position.y += (Math.sin(turn) * ahead - Math.cos(turn) * side) * v; eye.position.z += (keys.has("e") - keys.has("q")) * v; aim();
  }
  if (!dirty) return;
  dirty = false; render(); drawMarks();
}
export const wake = () => { dirty = true; tellHint(); };
export function picture() {
  render(); const out = document.createElement("canvas"); out.width = canvas.width; out.height = canvas.height; const c = out.getContext("2d");
  c.drawImage(canvas, 0, 0); drawMarks(); c.drawImage($("marks"), 0, 0, out.width, out.height); out.toBlob(b => download(b, "room.png"));
}
export function portrait() {              // the solid room on white, for the report
  if (!room) return Promise.resolve(null);
  const was = [look, mode, camera, eye.position.clone(), eye.quaternion.clone(), eye.fov], chosen = planner.chosen;
  if (chosen) planner.choose(null);
  look = "solid"; mode = "orbit"; camera = eye; eye.fov = 42; eye.updateProjectionMatrix(); scene.background = new THREE.Color("#ffffff");
  const { x, y, size } = bounds, mid = (room.floor + room.ceiling) / 2; eye.position.set(x - size * 0.5, y - size * 0.95, mid + size * 1.2); eye.lookAt(x, y, mid - 0.3); eye.updateMatrixWorld(); render();
  const out = document.createElement("canvas"), k = Math.min(1, 1600 / canvas.width); out.width = canvas.width * k; out.height = canvas.height * k; out.getContext("2d").drawImage(canvas, 0, 0, out.width, out.height);
  [look, mode, camera] = was; eye.position.copy(was[3]); eye.quaternion.copy(was[4]); eye.fov = was[5]; eye.updateProjectionMatrix(); scene.background = deep; if (chosen) planner.choose(chosen); dirty = true;
  return new Promise(done => out.toBlob(done, "image/jpeg", 0.88));
}
let down = null;
const onFloor = e => { const r = canvas.getBoundingClientRect(); camera.updateMatrixWorld(); ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), camera); return ray.ray.intersectPlane(new THREE.Plane(new V(0, 0, 1), -(room ? room.floor : 0)), new V()); };
canvas.addEventListener("pointerdown", e => {      // furniture first, before the camera takes the drag
  if (tool || e.button || mode === "walk") return;
  const p = onFloor(e), hit = ray.intersectObjects(planner.group.children, false)[0]; dirty = true;
  if (!hit) { if (planner.chosen) planner.choose(null); return; }
  planner.choose(hit.object.userData.item); if (p) { moving = [planner.chosen.x - p.x, planner.chosen.y - p.y]; orbit.enabled = pan.enabled = false; canvas.setPointerCapture(e.pointerId); }
}, true);
canvas.addEventListener("pointermove", e => { if (!moving) return; const p = onFloor(e); if (p) { planner.chosen.x = p.x + moving[0]; planner.chosen.y = p.y + moving[1]; planner.build(); dirty = true; } });
canvas.addEventListener("pointerup", () => { if (moving) { moving = null; orbit.enabled = mode === "orbit"; pan.enabled = mode === "plan"; saveNotes(); } });
canvas.addEventListener("pointerdown", e => { down = [e.clientX, e.clientY, e.button]; held = mode === "walk" ? [e.clientX, e.clientY] : null; if (held) canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", e => {
  if (held) { turn += (e.clientX - held[0]) * 0.004; tilt = Math.max(-1.4, Math.min(1.4, tilt + (e.clientY - held[1]) * 0.004)); held = [e.clientX, e.clientY]; aim(); }
  else if (tool && !e.buttons && picks.length) { hover = find(e); dirty = true; }
});
canvas.addEventListener("pointerup", e => {
  held = null; if (!down || !tool || down[2] !== 0 || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
  const p = find(e); if (p) place(p); else $("hint").textContent = "Nothing was measured there. Click on a point or surface.";
});
addEventListener("keydown", e => { if (e.target.matches("input,select")) return; if (mode !== "walk" && planner.chosen) { if (e.key === "r") planner.rotate(15); if (e.key === "Delete" || e.key === "Backspace") planner.remove(); } if (e.key === "Escape") { if (picks.length) { picks = []; tellHint(); dirty = true; } else if (tool) setTool(tool); } if (mode === "walk" && document.body.dataset.stage === "map") keys.add(e.key.toLowerCase()); });
addEventListener("keyup", e => keys.delete(e.key.toLowerCase())); addEventListener("blur", () => keys.clear());

// Notes: measurements and planned furniture, kept with the map.
export function setup(save) { saveNotes = () => save({ marks: marks.map(m => ({ kind: m.kind, points: m.points.map(p => [p.x, p.y, p.z]) })), items: planner.items }); planner.setup(() => { saveNotes(); dirty = true; }); }
export function setNotes(n) { marks = n.marks.map(m => ({ kind: m.kind, points: m.points.map(p => new V(...p)) })); picks = []; planner.set(n.items); dirty = true; }

export function setChanges(buffer) {     // the comparison, in place of the plain points
  const size = new DataView(buffer).getUint32(0, true), info = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size))), n = info.count;
  const xyz = new Float32Array(buffer.slice(4 + size, 4 + size + n * 12)), kind = Float32Array.from(new Uint8Array(buffer, 4 + size + n * 12, n));
  const g = points.geometry; g.setAttribute("position", new THREE.BufferAttribute(xyz, 3)); g.setAttribute("scan", new THREE.BufferAttribute(kind, 1)); g.setAttribute("range", new THREE.BufferAttribute(new Float32Array(n), 1)); g.setDrawRange(0, n);
  clumps = [...info.appeared.map(at => ({ at, text: "New", color: "#ff7db4" })), ...info.gone.map(at => ({ at, text: "Gone", color: "#7fd0f5" }))];
  paint.uniforms.mode.value = 3; setLook("points"); dirty = true; return info;
}
