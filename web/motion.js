// Finds what really moves. The room is remembered as every distance each direction is
// often seen at, not just one, because at an edge the beam flips between near and far.
const STEP = 0.1, RANGE = 130, KNOWN = 0.15, rad = Math.PI / 180;

export class Motion {
  constructor() { this.next = 1; this.relearn(); }
  relearn() { this.room = new Float32Array(360 * RANGE); this.far = new Float32Array(360); this.turns = 0; this.odd = 0; this.movers = []; this.state = "learning"; this.last = null; }
  moving() { return this.movers.filter(m => m.moved); }

  known(b, d) {      // is there usually something at this distance, or right beside it?
    const k = Math.floor(d / STEP), w = 1 + Math.floor(d * 0.03 / STEP);
    for (let i = -1; i <= 1; i++) for (let j = Math.max(0, k - w); j <= Math.min(RANGE - 1, k + w); j++)
      if (this.room[(b + i + 360) % 360 * RANGE + j] > KNOWN) return true;
    return false;
  }
  learn(t, rate, slow) {
    // Anyone in view while the room was being learned has to be forgotten again soon.
    const fade = this.state === "watching" && this.turns++ < 100 ? 0.95 : 0.985;
    for (let i = 0; i < t.n; i++) {
      const row = Math.floor(t.a[i]) % 360 * RANGE, k = Math.min(RANGE - 1, Math.floor(t.d[i] / STEP));
      this.room[row + k] += (1 - this.room[row + k]) * (slow?.has(i) ? 0.003 : rate);
      for (let j = 0; j < k - 2; j++) this.room[row + j] *= fade;      // seen to be empty
    }
    for (let b = 0; b < 360; b++) { let k = RANGE - 1; while (k >= 0 && this.room[b * RANGE + k] <= KNOWN) k--; this.far[b] = k < 0 ? NaN : (k + 0.5) * STEP; }
  }
  changed(t, old) {  // the share of directions that read differently from an earlier turn
    const was = new Float32Array(360).fill(NaN); let all = 0, off = 0;
    for (let i = 0; i < old.n; i++) was[Math.floor(old.a[i]) % 360] = old.d[i];
    for (let i = 0; i < t.n; i++) {
      const b = Math.floor(t.a[i]) % 360; let best = Infinity;
      for (const k of [-1, 0, 1]) { const w = was[(b + k + 360) % 360]; if (isFinite(w)) best = Math.min(best, Math.abs(w - t.d[i])); }
      if (isFinite(best) && t.d[i] > 0.6) { all++; if (best > 0.06 + 0.02 * t.d[i]) off++; }
    }
    return all > 40 ? off / all : 0;
  }

  take(t) {
    this.log = [...(this.log || []), t].slice(-8);
    if (this.state === "carried") {                 // wait until it has been put down
      this.calm = this.log.length > 5 && this.changed(t, this.log[this.log.length - 6]) < 0.12 ? this.calm + 1 : 0;
      if (this.calm > 8) this.relearn();
      return;
    }
    if (this.state === "learning") {
      if (this.log.length > 5 && this.turns > 5 && this.changed(t, this.log[this.log.length - 6]) > 0.4) return this.carry();
      this.learn(t, 0.1); if (++this.turns >= 25) this.state = "watching";
      return;
    }
    let strange = 0, all = 0; const hits = [];
    for (let i = 0; i < t.n; i++) {
      const b = Math.floor(t.a[i]) % 360, d = t.d[i], known = this.known(b, d); if (d > 0.6) { all++; if (!known) strange++; }
      const usual = Math.min(...[-1, 0, 1].map(k => this.far[(b + k + 360) % 360]).filter(isFinite));
      if (!known && d > 0.4 && isFinite(usual) && d < usual - Math.max(0.15, usual * 0.03)) hits.push([d * Math.sin(t.a[i] * rad), d * Math.cos(t.a[i] * rad), i]);
    }
    // Nothing in a room changes half of the view at once. The lidar must have been moved.
    this.odd = strange > 0.45 * all && all > 40 ? this.odd + 1 : 0; if (this.odd > 3) return this.carry();
    this.follow(hits, t);
  }
  carry() { this.relearn(); this.state = "carried"; this.calm = 0; }

  follow(hits, t) {
    const groups = [];
    for (const h of hits) {
      const near = groups.filter(g => g.some(p => Math.hypot(p[0] - h[0], p[1] - h[1]) < 0.3)), joined = [h, ...near.flat()];
      for (const g of near) groups.splice(groups.indexOf(g), 1);
      groups.push(joined);
    }
    const slow = new Set();
    for (const m of this.movers) m.found = false;
    for (const g of groups.filter(g => g.length >= 3)) {
      const x = g.reduce((s, p) => s + p[0], 0) / g.length, y = g.reduce((s, p) => s + p[1], 0) / g.length;
      let m = null, gap = 0.7;
      for (const o of this.movers) { const d = Math.hypot(o.x - x, o.y - y); if (!o.found && d < gap) { gap = d; m = o; } }
      if (!m) { m = { id: 0, trail: [], vx: 0, vy: 0, x, y, at: t.at, count: 0, moved: false, went: t.at, sx: x, sy: y }; this.movers.push(m); }
      const dt = Math.max(0.03, (t.at - m.at) / 1000);
      if (m.count) { m.vx += ((x - m.x) / dt - m.vx) * 0.25; m.vy += ((y - m.y) / dt - m.vy) * 0.25; }
      Object.assign(m, { x, y, at: t.at, found: true, count: m.count + 1 });
      m.sx += (x - m.sx) * 0.3; m.sy += (y - m.sy) * 0.3;            // smoothed, so that jitter isn't travel
      m.trail.push([x, y]); if (m.trail.length > 60) m.trail.shift();
      m.start ??= [m.sx, m.sy];
      // Something moves only if it gets somewhere. A flickering edge stays where it is.
      if (Math.hypot(m.sx - m.start[0], m.sy - m.start[1]) > 0.3 && m.count > 5) { m.start = [m.sx, m.sy]; m.went = t.at; if (!m.moved) { m.moved = true; m.id = this.next++; } }
      if (m.moved || m.count < 30) for (const p of g) slow.add(p[2]);      // give it time to show that it moves
    }
    this.movers = this.movers.filter(m => t.at - m.at < 900);
    this.learn(t, 0.02, slow);
  }
}
