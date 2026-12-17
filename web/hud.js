// Brain X-ray HUD: V_GF trace, theta trace, circuit nodes, 1,099-neuron raster, DVR timeline.
const C = { r: "#ff6b5e", l: "#59a8ff", th: "#f1f1f1", grid: "rgba(255,255,255,0.08)", text: "#9fb0a6",
  spike: "#ff2d2d", theta: "#ffd27a" };
const GROUP_COLOR = { LC4: "#ffb347", LPLC2: "#ffd27a", GF: "#ff5a4f", TTMn: "#ff8f6b", PSI: "#ff8f6b",
  DLMn: "#ffa07a", other: "#7fb6a0" };

export class HUD {
  constructor(init) {
    this.vgf = document.getElementById("vgf");
    this.th = document.getElementById("theta");
    this.raster = document.getElementById("raster");
    this.timeline = document.getElementById("timeline");
    this.svg = document.getElementById("circuit");
    this.thr = init.threshold_mv;
    this.groups = init.neurons.groups;
    this.n = this.groups.length;
    this.flash = new Float32Array(this.n);
    this.layout = this.makeLayout();
    this.buildCircuit();
    this.nodeHeat = { LC4: 0, LPLC2: 0, GF: 0, TTMn: 0, PSI: 0, DLMn: 0 };
  }

  makeLayout() {
    // bands: LC4, LPLC2, motor (GF, TTMn, PSI, DLMn), then everything else
    const order = ["LC4", "LPLC2", "GF", "TTMn", "PSI", "DLMn", "other"];
    const W = this.raster.width, pad = 6, cell = 9;
    const per = Math.floor((W - 2 * pad) / cell);
    const pos = new Array(this.n);
    let row = 0;
    this.bands = [];
    for (const g of order) {
      const idx = [];
      for (let i = 0; i < this.n; i++) if (this.groups[i] === g) idx.push(i);
      if (!idx.length) continue;
      const start = row;
      idx.forEach((i, k) => { pos[i] = [pad + (k % per) * cell + cell / 2, pad + (row + Math.floor(k / per)) * cell + cell / 2]; });
      row += Math.ceil(idx.length / per);
      this.bands.push([g, start, row]);
      if (g === "LPLC2" || g === "DLMn") row += 0.6;
    }
    this.cell = cell;
    this.raster.height = Math.ceil(pad * 2 + row * cell);
    return pos;
  }

  buildCircuit() {
    // technical name, plain-English subtitle, hover explanation
    const nodes = {
      LC4: [44, 28, "Approach speed", "LC4 visual neurons (126): respond to how fast the threat is expanding on the eye."],
      LPLC2: [44, 100, "Threat size", "LPLC2 visual neurons (176): respond to how large the looming threat appears."],
      GF: [160, 64, "Escape trigger \u00b7 4 mV", "Giant Fiber (DNp01), left and right: sums the visual input; above 4 mV it fires the escape."],
      TTMn: [272, 28, "Jump legs", "TTMn: motor neuron of the jump muscle (middle legs); fires ~0.1 ms after the Giant Fiber."],
      PSI: [236, 104, "", "PSI: relay neuron from the Giant Fiber to the wing motor neurons."],
      DLMn: [292, 104, "Wing launch", "DLMn: wing power-muscle motor neurons (via PSI); switch on the flight force."],
    };
    const edges = [["LC4", "GF"], ["LPLC2", "GF"], ["GF", "TTMn"], ["GF", "PSI"], ["PSI", "DLMn"]];
    let s = "";
    for (const [a, b] of edges) {
      const [x1, y1] = nodes[a], [x2, y2] = nodes[b];
      s += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="rgba(255,255,255,0.22)" stroke-width="2"/>`;
    }
    for (const [k, [x, y, sub, tip]] of Object.entries(nodes)) {
      const r = k === "GF" ? 18 : 13;
      s += `<g><title>${tip}</title>`;
      s += `<circle id="n-${k}" cx="${x}" cy="${y}" r="${r}" fill="#1d2a25" stroke="${GROUP_COLOR[k]}" stroke-width="2"/>`;
      s += `<text x="${x}" y="${y + 3.5}" text-anchor="middle" font-size="9.5" fill="#e8eee9">${k}</text>`;
      if (sub) s += `<text x="${x}" y="${y + r + 11}" text-anchor="middle" font-size="9" fill="${C.text}">${sub}</text>`;
      s += "</g>";
    }
    s += `<text x="236" y="${104 + 13 + 11}" text-anchor="middle" font-size="8" fill="${C.text}">(relay)</text>`;
    this.svg.innerHTML = s;
    this.nodes = Object.fromEntries(Object.keys(nodes).map((k) => [k, document.getElementById(`n-${k}`)]));
  }

  /** One plain-English sentence on what the brain is doing right now. */
  statusLine(fr) {
    const lastGf = fr.gf_marks.length ? fr.gf_marks[fr.gf_marks.length - 1] : -1e9;
    const sinceGf = fr.t - lastGf;
    const v = fr.trace.r.length ? Math.max(fr.trace.r[fr.trace.r.length - 1], fr.trace.l[fr.trace.l.length - 1]) : 0;
    const vtxt = `${v.toFixed(1)} / ${this.thr.toFixed(1)} mV`;
    const who = fr.threat === "bird" ? "bird" : "spider";
    const sil = fr.silenced || [];
    if (fr.fly.mode === "caught") {
      const ev = [...fr.events].reverse().find((e) => e[1].startsWith("caught"));
      const by = ev ? ev[1].replace("caught by the ", "") : "predator";
      if (sil.includes("GF")) return ["caught", `Caught by the ${by} \u2014 the Giant Fiber is SILENCED: no escape command reached the jump legs`];
      return ["caught", `Caught by the ${by} \u2014 it struck before the Giant Fiber reached its 4 mV trigger`];
    }
    if (sinceGf >= 0 && sinceGf < 400) {
      if (sil.includes("GF")) return ["fire", "Giant Fiber spiked, but it is SILENCED: the jump legs and wings never got the command"];
      return ["fire", "GIANT FIBER FIRED (4 mV) \u2014 jump legs and wing muscles triggered: escape!"];
    }
    if (fr.theta > 0.5 && (fr.lc4 > 1 || fr.lplc2 > 0.5)) {
      const name = who === "bird" ? "Diving bird" : "Looming spider";
      const note = sil.length ? ` [silenced: ${sil.join(", ")}]` : "";
      if (v >= 3) return ["close", `CLOSE CALL \u2014 ${name.toLowerCase()} has the Giant Fiber at ${vtxt}, just under its trigger${note}`];
      return ["charge", `${name} \u2014 visual neurons charging the Giant Fiber (${vtxt})${note}`];
    }
    if (fr.fly.mode === "alert" || fr.fly.mode === "evade")
      return ["watch", `Fly is watching the ${who} (vigilance, not the Giant Fiber) \u2014 ${fr.theta.toFixed(0)}\u00b0 on the eye, not looming`];
    if (fr.view === "blind" && fr.spider.mode !== "patrol") return ["watch", "Threat behind the fly \u2014 in its blind spot, the eyes can't see it"];
    if (fr.view === "occluded" && (["stalk", "crouch", "lunge", "search"].includes(fr.spider.mode) || fr.bird.mode === "dive"))
      return ["watch", "Threat hidden behind cover \u2014 nothing reaches the eyes"];
    if (fr.theta > 0.5) return ["watch", `${who === "bird" ? "Bird" : "Spider"} in view (${fr.theta.toFixed(0)}\u00b0 on the eye) \u2014 not looming, no escape drive`];
    if (fr.bird.mode === "circle") return ["calm", "Calm \u2014 a bird is circling high overhead (too small to loom)"];
    return ["calm", "Calm \u2014 no threat in view"];
  }

  update(fr, dtWall) {
    this.drawVgf(fr);
    if (this.th.offsetParent !== null) this.drawTheta(fr);
    // circuit heat: LC4 / LPLC2 from rates, spiking nodes flash
    this.nodeHeat.LC4 = Math.min(1, fr.lc4 / 30);
    this.nodeHeat.LPLC2 = Math.min(1, fr.lplc2 / 12);
    const decay = Math.exp(-dtWall / 0.35);
    for (const k of ["GF", "TTMn", "PSI", "DLMn"]) this.nodeHeat[k] *= decay;
    for (const i of fr.spikes) {
      const g = this.groups[i];
      if (g in this.nodeHeat && g !== "LC4" && g !== "LPLC2") this.nodeHeat[g] = 1;
      this.flash[i] = 1;
    }
    for (const [k, el] of Object.entries(this.nodes)) {
      const h = this.nodeHeat[k];
      el.setAttribute("fill", mix("#1d2a25", GROUP_COLOR[k], h));
      el.setAttribute("filter", h > 0.3 ? "drop-shadow(0 0 6px " + GROUP_COLOR[k] + ")" : "");
    }
    this.drawRaster(dtWall);
  }

  drawVgf(fr) {
    const c = this.vgf, g = c.getContext("2d"), W = c.width, H = c.height;
    g.clearRect(0, 0, W, H);
    const lo = -1.5, hi = 6.5, x0 = 34, y = (v) => H - 14 - ((v - lo) / (hi - lo)) * (H - 22);
    g.font = "18px system-ui"; g.fillStyle = C.text; g.strokeStyle = C.grid; g.lineWidth = 1;
    for (const v of [0, 2, 4, 6]) { g.beginPath(); g.moveTo(x0, y(v)); g.lineTo(W, y(v)); g.stroke(); g.fillText(v, 4, y(v) + 6); }
    g.setLineDash([8, 8]); g.strokeStyle = C.th; g.lineWidth = 2;
    g.beginPath(); g.moveTo(x0, y(this.thr)); g.lineTo(W, y(this.thr)); g.stroke(); g.setLineDash([]);
    const tr = fr.trace, n = tr.r.length;
    if (!n) return;
    const x = (i) => x0 + ((W - x0) * (i + (300 - n))) / 300;
    for (const [key, col] of [["l", C.l], ["r", C.r]]) {
      g.strokeStyle = col; g.lineWidth = 3; g.beginPath();
      tr[key].forEach((v, i) => { const yy = y(Math.max(lo, Math.min(hi, v))); i ? g.lineTo(x(i), yy) : g.moveTo(x(i), yy); });
      g.stroke();
    }
    g.fillStyle = C.spike;
    const t0 = tr.t0;
    for (const m of fr.gf_marks) {
      const i = Math.round(m - t0);
      if (i >= 0 && i < n) g.fillRect(x(i) - 2, 6, 4, H - 20);
    }
    g.fillStyle = C.text;
    g.fillText("now", W - 40, H - 1);
    g.fillText("300 ms ago", x0, H - 1);
  }

  drawTheta(fr) {
    const c = this.th, g = c.getContext("2d"), W = c.width, H = c.height;
    g.clearRect(0, 0, W, H);
    const x0 = 34, y = (v) => H - 6 - (Math.min(v, 90) / 90) * (H - 12);
    g.strokeStyle = C.grid; g.fillStyle = C.text; g.font = "18px system-ui";
    for (const v of [0, 45, 90]) { g.beginPath(); g.moveTo(x0, y(v)); g.lineTo(W, y(v)); g.stroke(); g.fillText(v, 2, y(v) + 6); }
    const tr = fr.trace.theta, n = tr.length;
    if (!n) return;
    g.strokeStyle = C.theta; g.lineWidth = 3; g.beginPath();
    tr.forEach((v, i) => { const xx = x0 + ((W - x0) * (i + (300 - n))) / 300; i ? g.lineTo(xx, y(v)) : g.moveTo(xx, y(v)); });
    g.stroke();
  }

  drawRaster(dtWall) {
    const c = this.raster, g = c.getContext("2d");
    g.fillStyle = "rgba(10,14,12,1)";
    g.fillRect(0, 0, c.width, c.height);
    const decay = Math.exp(-dtWall / 0.25);
    const s = this.cell * 0.36;
    for (let i = 0; i < this.n; i++) {
      const [x, y] = this.layout[i];
      const f = this.flash[i];
      g.fillStyle = f > 0.02 ? mix("#24332d", "#ffffff", f) : GROUP_DIM[this.groups[i]];
      g.fillRect(x - s, y - s, 2 * s, 2 * s);
      this.flash[i] = f * decay;
    }
    g.font = "16px system-ui"; g.fillStyle = C.text;
    for (const [name, a] of this.bands) if (["LC4", "LPLC2", "other"].includes(name)) g.fillText(name === "other" ? "rest of circuit" : name === "LC4" ? "LC4 approach" : "LPLC2 size", c.width - 130, 6 + a * this.cell + 14);
  }

  drawTimeline(fr) {
    const c = this.timeline;
    const want = Math.round(c.clientWidth * (window.devicePixelRatio || 1));
    if (want > 0 && c.width !== want) { c.width = want; c.height = Math.round(44 * (window.devicePixelRatio || 1)); }
    const g = c.getContext("2d"), W = c.width, H = c.height;
    g.clearRect(0, 0, W, H);
    const [t0, t1] = fr.buffer;
    if (t1 <= t0) return;
    const x = (t) => 6 + ((W - 12) * (t - t0)) / Math.max(1, t1 - t0);
    g.fillStyle = "rgba(255,255,255,0.07)"; g.fillRect(6, 10, W - 12, H - 20);
    g.fillStyle = C.spike;
    for (const m of fr.gf_marks) g.fillRect(x(m) - 2, 4, 4, H - 8);
    g.fillStyle = fr.mode === "replay" ? "#ffd27a" : "#7fe0b0";
    g.fillRect(x(fr.t) - 3, 0, 6, H);
    g.fillStyle = C.text; g.font = `${Math.round(H * 0.3)}px system-ui`;
    g.fillText(`last ${((t1 - t0) / 1000).toFixed(1)} s`, 10, H - 6);
  }

  timeAt(evt, fr) {
    const r = this.timeline.getBoundingClientRect();
    const f = (evt.clientX - r.left) / r.width;
    const [t0, t1] = fr.buffer;
    return t0 + f * (t1 - t0);
  }
}

const GROUP_DIM = { LC4: "#4a3a22", LPLC2: "#4a4226", GF: "#5a2622", TTMn: "#5a3426", PSI: "#5a3426",
  DLMn: "#5a3a2a", other: "#223530" };

function mix(a, b, t) {
  const pa = parseInt(a.slice(1), 16), pb = parseInt(b.slice(1), 16);
  const r = Math.round(((pa >> 16) & 255) * (1 - t) + ((pb >> 16) & 255) * t);
  const gg = Math.round(((pa >> 8) & 255) * (1 - t) + ((pb >> 8) & 255) * t);
  const bb = Math.round((pa & 255) * (1 - t) + (pb & 255) * t);
  return `rgb(${r},${gg},${bb})`;
}
