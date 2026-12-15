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
    const nodes = { LC4: [40, 30], LPLC2: [40, 90], GF: [150, 60], TTMn: [250, 30], PSI: [235, 92], DLMn: [295, 92] };
    const edges = [["LC4", "GF"], ["LPLC2", "GF"], ["GF", "TTMn"], ["GF", "PSI"], ["PSI", "DLMn"]];
    let s = "";
    for (const [a, b] of edges) {
      const [x1, y1] = nodes[a], [x2, y2] = nodes[b];
      s += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="rgba(255,255,255,0.25)" stroke-width="2"/>`;
    }
    for (const [k, [x, y]] of Object.entries(nodes)) {
      s += `<circle id="n-${k}" cx="${x}" cy="${y}" r="${k === "GF" ? 17 : 13}" fill="#1d2a25" stroke="${GROUP_COLOR[k]}" stroke-width="2"/>`;
      s += `<text x="${x}" y="${y + 4}" text-anchor="middle" font-size="10" fill="#e8eee9">${k}</text>`;
    }
    s += `<text x="40" y="117" text-anchor="middle" font-size="9" fill="${C.text}">rate</text>`;
    s += `<text x="150" y="98" text-anchor="middle" font-size="9" fill="${C.text}">DNp01 (L+R)</text>`;
    this.svg.innerHTML = s;
    this.nodes = Object.fromEntries(Object.keys(nodes).map((k) => [k, document.getElementById(`n-${k}`)]));
  }

  update(fr, dtWall) {
    this.drawVgf(fr);
    this.drawTheta(fr);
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
    g.fillText("-300 ms", x0, H - 1);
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
    for (const [name, a] of this.bands) if (["LC4", "LPLC2", "other"].includes(name)) g.fillText(name === "other" ? "rest of circuit" : name, c.width - 130, 6 + a * this.cell + 14);
  }

  drawTimeline(fr) {
    const c = this.timeline, g = c.getContext("2d"), W = c.width, H = c.height;
    g.clearRect(0, 0, W, H);
    const [t0, t1] = fr.buffer;
    if (t1 <= t0) return;
    const x = (t) => 6 + ((W - 12) * (t - t0)) / Math.max(1, t1 - t0);
    g.fillStyle = "rgba(255,255,255,0.07)"; g.fillRect(6, 10, W - 12, H - 20);
    g.fillStyle = C.spike;
    for (const m of fr.gf_marks) g.fillRect(x(m) - 2, 4, 4, H - 8);
    g.fillStyle = fr.mode === "replay" ? "#ffd27a" : "#7fe0b0";
    g.fillRect(x(fr.t) - 3, 0, 6, H);
    g.fillStyle = C.text; g.font = "20px system-ui";
    g.fillText(`${((t1 - t0) / 1000).toFixed(1)} s buffer`, 10, H - 6);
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
