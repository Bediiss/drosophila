// Gate 0 client telemetry. Toggle the overlay with P (or open the page with ?perf=1).
// Records per gameplay phase (from the server's frame.phase): rAF frame time, time in
// renderer.render (and in shadow-map passes), HUD Canvas2D redraws, WebSocket parsing,
// message arrival jitter and backlog, draw calls / triangles, and how far world time and the
// fly move between rendered frames (stepping / stutter). "Dump" sends everything to the
// server, which saves it under data/runs/sandbox_telemetry/.
const PHASES = ["calm", "lunge", "bird", "bullet"];

function stats(a) {
  if (!a.length) return null;
  const s = [...a].sort((x, y) => x - y);
  const q = (p) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))];
  return { n: s.length, p50: q(0.5), p95: q(0.95), max: s[s.length - 1], mean: s.reduce((x, y) => x + y, 0) / s.length };
}

export class Perf {
  constructor(renderer) {
    this.renderer = renderer;
    this.on = new URLSearchParams(location.search).has("perf");
    this.data = {};
    for (const p of PHASES) this.data[p] = {};
    this.phase = "calm";
    this.msgsSinceRender = 0;
    this.lastArrival = null;
    this.lastFrameT = null;
    this.compiles = []; // frames that compiled new shader programs (hitches)
    this.longFrames = []; // frames over 100 ms, with when and in which phase
    this.lastFlyPos = null;
    this.gpu = this.gpuInfo();
    const gl = renderer.getContext();
    this.gl = gl;
    this.tq = gl.getExtension("EXT_disjoint_timer_query_webgl2"); // true GPU time per frame
    this.queries = [];
    renderer.info.autoReset = false;
    // time the shadow-map passes (they run inside every renderer.render call)
    const sm = renderer.shadowMap, orig = sm.render.bind(sm);
    sm.render = (...args) => {
      const t = performance.now();
      orig(...args);
      this.cur.shadow_ms += performance.now() - t;
      this.cur.shadow_passes += 1;
    };
    this.cur = this.blank();
    this.el = document.createElement("div");
    this.el.id = "perf";
    this.el.style.cssText = "position:fixed;left:330px;top:12px;z-index:9;background:rgba(0,0,0,0.78);color:#dfe;" +
      "font:11px/1.35 ui-monospace,monospace;padding:8px 10px;border-radius:8px;white-space:pre;display:none;max-width:560px";
    document.body.appendChild(this.el);
    const btn = document.createElement("button");
    btn.textContent = "Dump telemetry";
    btn.style.cssText = "position:fixed;left:330px;top:-100px;z-index:10";
    btn.id = "perf-dump";
    document.body.appendChild(btn);
    this.btn = btn;
    window.addEventListener("keydown", (e) => { if (e.key === "p" && e.target.tagName !== "INPUT") this.toggle(); });
    if (this.on) this.toggle(true);
  }

  gpuInfo() {
    const gl = this.renderer.getContext();
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    return {
      renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
      vendor: ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
      webgl2: typeof WebGL2RenderingContext !== "undefined" && gl instanceof WebGL2RenderingContext,
      ua: navigator.userAgent,
      dpr: window.devicePixelRatio,
      canvas: [this.renderer.domElement.width, this.renderer.domElement.height],
    };
  }

  toggle(force) {
    this.on = force ?? !this.on;
    this.el.style.display = this.on ? "block" : "none";
    this.btn.style.top = this.on ? "auto" : "-100px";
    this.btn.style.bottom = "8px";
  }

  blank() { return { shadow_ms: 0, shadow_passes: 0 }; }

  add(key, v) {
    const d = this.data[this.phase];
    (d[key] ||= []).push(v);
    if (d[key].length > 20000) d[key].shift();
  }

  // ---- hooks called by app.js ------------------------------------------------------------
  onMessage(parseMs, frame) {
    const now = performance.now();
    if (frame) {
      this.phase = frame.phase || "calm";
      this.add("ws_parse_ms", parseMs);
      if (this.lastArrival !== null) this.add("ws_arrival_ms", now - this.lastArrival);
      this.lastArrival = now;
      this.msgsSinceRender += 1;
    }
  }

  frameStart() {
    this.renderer.info.reset();
    if (this.tq) {
      const gl = this.gl;
      for (const q of [...this.queries]) { // collect finished queries (they arrive a few frames late)
        if (gl.getQueryParameter(q.q, gl.QUERY_RESULT_AVAILABLE) && !gl.getParameter(this.tq.GPU_DISJOINT_EXT)) {
          const ns = gl.getQueryParameter(q.q, gl.QUERY_RESULT);
          const keep = this.phase; this.phase = q.phase;
          this.add("gpu_ms", ns / 1e6); this.phase = keep;
          gl.deleteQuery(q.q); this.queries.splice(this.queries.indexOf(q), 1);
        }
      }
      if (this.queries.length < 8) { this.curQ = gl.createQuery(); gl.beginQuery(this.tq.TIME_ELAPSED_EXT, this.curQ); }
      else this.curQ = null;
    }
    this.cur = this.blank();
    this.t0 = performance.now();
  }

  frameEnd(dtWallMs, renderMs, hudMs, frame) {
    if (this.tq && this.curQ) { this.gl.endQuery(this.tq.TIME_ELAPSED_EXT); this.queries.push({ q: this.curQ, phase: this.phase }); }
    this.add("frame_ms", dtWallMs);
    this.add("render_ms", renderMs);
    if (dtWallMs > 100) this.longFrames.push({ t_s: +(performance.now() / 1000).toFixed(2), frame_ms: +dtWallMs.toFixed(0), render_ms: +renderMs.toFixed(1), phase: this.phase });
    const np = this.renderer.info.programs ? this.renderer.info.programs.length : 0; // shader programs
    if (np > (this.nPrograms ?? np)) this.compiles.push({ t_s: +(performance.now() / 1000).toFixed(2), new_programs: np - this.nPrograms, render_ms: +renderMs.toFixed(1), phase: this.phase });
    this.nPrograms = np;
    this.add("shadow_ms", this.cur.shadow_ms);
    this.add("hud_ms", hudMs);
    const r = this.renderer.info.render;
    this.add("draw_calls", r.calls);
    this.add("triangles", r.triangles);
    this.add("shadow_passes", this.cur.shadow_passes);
    this.add("msgs_per_render", this.msgsSinceRender);
    this.msgsSinceRender = 0;
    if (frame) {
      if (this.lastFrameT !== null) this.add("world_dt_per_render_ms", frame.t - this.lastFrameT);
      const p = frame.fly.p;
      if (this.lastFlyPos) {
        const d = Math.hypot(p[0] - this.lastFlyPos[0], p[1] - this.lastFlyPos[1], p[2] - this.lastFlyPos[2]);
        this.add("fly_move_per_render_mm", d);
        if (frame.fly.mode === "flight" || frame.fly.mode === "ballistic") this.add("fly_move_airborne_mm", d);
      }
      this.add("same_frame_rendered", frame.t === this.lastFrameT ? 1 : 0); // world on screen did not move
      this.lastFrameT = frame.t;
      this.lastFlyPos = p.slice();
    }
    if (this.on && (this._n = (this._n || 0) + 1) % 30 === 0) this.draw();
  }

  summary() {
    this.gpu.canvas = [this.renderer.domElement.width, this.renderer.domElement.height];
    this.gpu.window = [innerWidth, innerHeight];
    const out = { gpu: this.gpu, phases: {}, compiles: this.compiles, long_frames: this.longFrames };
    for (const p of PHASES) {
      out.phases[p] = {};
      for (const [k, v] of Object.entries(this.data[p])) out.phases[p][k] = stats(v);
      const f = out.phases[p].frame_ms;
      if (f) out.phases[p].fps = 1000 / f.mean;
    }
    return out;
  }

  draw() {
    const s = this.summary();
    const keys = ["frame_ms", "gpu_ms", "render_ms", "shadow_ms", "hud_ms", "ws_parse_ms", "ws_arrival_ms", "msgs_per_render",
      "world_dt_per_render_ms", "draw_calls", "triangles"];
    let txt = `GPU: ${s.gpu.renderer}\nDPR ${s.gpu.dpr}  canvas ${s.gpu.canvas.join("x")}  phase now: ${this.phase}\n`;
    txt += "metric".padEnd(24) + PHASES.map((p) => p.padStart(16)).join("") + "\n";
    for (const k of keys) {
      txt += k.padEnd(24) + PHASES.map((p) => {
        const v = s.phases[p][k];
        return (v ? `${v.p50.toFixed(1)}/${v.p95.toFixed(1)}/${v.max.toFixed(0)}` : "-").padStart(16);
      }).join("") + "\n";
    }
    txt += "fps".padEnd(24) + PHASES.map((p) => (s.phases[p].fps ? s.phases[p].fps.toFixed(1) : "-").padStart(16)).join("") + "\n";
    txt += "(p50/p95/max)";
    this.el.textContent = txt;
  }
}
