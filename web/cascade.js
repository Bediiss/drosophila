// Neural firing cascade badge (Gate 4, Showcase). Pure logic, no DOM: it reads the world's event
// log (the server sends the last 6 events with each frame) and keeps the latest Giant Fiber
// launch with its real simulated spike times: GF, then TTMn (jump legs), then DLMn (wings).
// Live mode only: the event log is the live world's, not the replayed moment's.
export const SHOW_MS = 4000; // wall time a badge stays up after its last update
const BURST_MS = 200; // GF spikes closer than this belong to the same launch
const LATE_MS = 20; // world time after the GF spike: a motor neuron still silent did not fire

export class Cascade {
  constructor() {
    this.seen = -Infinity; // world time of the newest event already read
    this.keys = new Set(); // events at exactly this.seen already read
    this.cur = null; // { kind: "fire", gf, ttm, dlm, silenced } | { kind: "silenced", by }
    this.wall = -Infinity;
    this.t = -Infinity; // world time of the latest live frame
  }

  update(f, now) {
    if (f.mode !== "live") return;
    // time went back (resume). Compare with the last frame, not the newest event: the drawn frame's
    // time is blended and can lag the event log by a few ms, which must not drop a launch
    if (f.t < this.t) { this.seen = f.t; this.keys.clear(); this.cur = null; }
    this.t = f.t;
    const silenced = (f.silenced || []).includes("GF");
    for (const [t, e] of f.events) {
      const key = `${t}|${e}`;
      if (t < this.seen || (t === this.seen && this.keys.has(key))) continue;
      if (t > this.seen) { this.seen = t; this.keys.clear(); }
      this.keys.add(key);
      const c = this.cur;
      if (e === "GF spike") {
        if (!c || c.kind !== "fire" || t - c.gf > BURST_MS) this.cur = { kind: "fire", gf: t, ttm: null, dlm: null, silenced };
      } else if (e === "TTMn -> jump") {
        if (c && c.kind === "fire" && c.ttm === null && t >= c.gf) c.ttm = t; else continue;
      } else if (e === "DLMn -> wings") {
        if (c && c.kind === "fire" && c.dlm === null && t >= c.gf) c.dlm = t; else continue;
      } else if (e.startsWith("caught by the ") && silenced) {
        this.cur = { kind: "silenced", by: e.slice("caught by the ".length) };
      } else continue;
      this.wall = now;
    }
  }

  // -> null, or { cls, html } for the badge
  badge(now, thrMv) {
    const c = this.cur;
    if (!c || now - this.wall > SHOW_MS) return null;
    if (c.kind === "silenced")
      return { cls: "silenced", html: `<b>GF SILENCED &mdash; NO ESCAPE TRIGGER</b> <span class="dim">&middot; caught by the ${c.by}</span>` };
    const ms = (t) => `+${(t - c.gf).toFixed(1)} ms`;
    const late = this.t - c.gf > LATE_MS;
    const step = (name, what, t) => t !== null ? `<b>${name}</b> ${what} <span class="ms">(${ms(t)})</span>`
      : late ? `<b>${name}</b> did not fire <span class="dim">&mdash; no ${what}</span>`
      : `<span class="pending"><b>${name}</b> ${what}</span>`;
    let s = `<b>LC4 / LPLC2</b> loom &rarr; <b>GF</b> fired <span class="ms">(${thrMv.toFixed(1)} mV)</span> &rarr; `;
    s += c.silenced && c.ttm === null
      ? `<b>output SILENCED</b> <span class="dim">&mdash; no jump command</span>`
      : c.ttm === null && late ? step("TTMn", "jump", null)
      : `${step("TTMn", "jump", c.ttm)} &rarr; ${step("DLMn", "wings", c.dlm)}`;
    return { cls: "fire", html: s };
  }
}
