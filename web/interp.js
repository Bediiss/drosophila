// Smooth motion between server frames (Gate 1, fix E). Each new frame starts a blend from what
// is on screen now to the new frame, over one measured frame gap: motion stays continuous even
// when frames arrive unevenly, at the cost of about one frame (~17 ms) of display delay.
// Discontinuities snap instead of blending, so nothing streaks across the arena:
//   mode change (live / replay / paused), world time going back (resume, rewind) or jumping
//   (scrubbing, GF jumps), and per creature a position jump (respawn, the bird reappearing).
const TAU = 2 * Math.PI;
export const JUMP_MM = 40; // faster than anything moves in one frame, even at 5x
export const MAX_DT_MS = 250; // more world time than one frame carries, even at 5x

export const wrapPi = (a) => a - TAU * Math.floor((a + Math.PI) / TAU); // into [-pi, pi)
const lerp = (a, b, t) => a + (b - a) * t;
const lerpAng = (a, b, t) => a + wrapPi(b - a) * t; // shortest arc
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

const ANGLES = { fly: ["yaw", "pitch", "roll"], spider: ["yaw"], bird: ["yaw", "pitch", "roll"] };

function blendCreature(p, c, a, angles) {
  if (!p || !c || dist(p.p, c.p) > JUMP_MM) return c; // respawn / reappear: snap
  const o = { ...c, p: [lerp(p.p[0], c.p[0], a), lerp(p.p[1], c.p[1], a), lerp(p.p[2], c.p[2], a)] };
  for (const k of angles) if (k in c) o[k] = lerpAng(p[k] ?? c[k], c[k], a);
  return o;
}

export function discontinuous(a, b) {
  return !a || a.mode !== b.mode || b.t < a.t || b.t - a.t > MAX_DT_MS;
}

export class Interp {
  constructor() {
    this.from = null; // what was on screen when the latest frame arrived
    this.cur = null; // the latest frame
    this.tArr = 0;
    this.gap = 1000 / 60; // smoothed arrival gap (ms)
  }

  push(m, now) {
    this.from = discontinuous(this.cur, m) ? m : this.sample(now); // before the gap changes
    if (this.cur) {
      const g = now - this.tArr;
      if (g > 0 && g < 200) this.gap += 0.1 * (g - this.gap);
    }
    this.cur = m;
    this.tArr = now;
  }

  sample(now) {
    const c = this.cur;
    if (!c) return null;
    const p = this.from;
    if (!p || p === c) return c;
    const a = Math.min(1, Math.max(0, (now - this.tArr) / this.gap));
    if (a >= 1) return c;
    const o = { ...c, t: lerp(p.t, c.t, a) };
    for (const k of Object.keys(ANGLES)) o[k] = blendCreature(p[k], c[k], a, ANGLES[k]);
    return o;
  }
}
