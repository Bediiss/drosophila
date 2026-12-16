// Gate 3: procedural canvas textures, generated once at startup and shared between props.
// Every map is at most 512 x 512; tiled maps use a periodic value-noise lattice so they wrap
// without seams. Albedo maps are sRGB; bump maps are linear.
// Speed (budget: <= 150 ms at startup, measured headless): each generator runs its own pixel
// loop straight into a clamped byte buffer (no per-pixel callbacks), and low-frequency fields
// are built at half size and upsampled.
import * as THREE from "three";

function rng(seed) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}

// integer hash of a pixel index -> [0, 1) (per-pixel grit and speckle)
function hash(i, s) {
  let x = Math.imul(i ^ s, 0x9e3779b1);
  x ^= x >>> 15;
  x = Math.imul(x, 0x85ebca77);
  x ^= x >>> 13;
  return (x >>> 0) / 4294967296;
}

// tileable fractal value noise in [0, 1]: octave o has a lattice of (base * 2^o) cells
function fbm(size, base, octaves, seed, sx = 1, sy = 1) {
  const out = new Float32Array(size * size);
  let amp = 0.5, norm = 0;
  for (let o = 0; o < octaves; o++) {
    const px = base * sx * (1 << o), py = base * sy * (1 << o);
    const R = rng(seed * 7919 + o * 104729), g = new Float32Array(px * py);
    for (let i = 0; i < g.length; i++) g[i] = R();
    for (let y = 0; y < size; y++) {
      const fy = (y / size) * py, yi = Math.floor(fy), v0 = fy - yi, v = v0 * v0 * (3 - 2 * v0);
      const r0 = yi * px, r1 = ((yi + 1) % py) * px;
      for (let x = 0; x < size; x++) {
        const fx = (x / size) * px, xi = Math.floor(fx), u0 = fx - xi, u = u0 * u0 * (3 - 2 * u0);
        const x1 = (xi + 1) % px;
        const a = g[r0 + xi], b = g[r0 + x1], c = g[r1 + xi], d = g[r1 + x1];
        out[y * size + x] += amp * (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v);
      }
    }
    norm += amp;
    amp *= 0.5;
  }
  for (let i = 0; i < out.length; i++) out[i] /= norm;
  return out;
}

// bilinear 2x upsample of a tileable s x s field (wraps at the edges)
function up2(src, s) {
  const S = 2 * s, out = new Float32Array(S * S);
  for (let y = 0; y < S; y++) {
    const fy = y * 0.5, y0 = Math.floor(fy), ty = fy - y0, r0 = y0 * s, r1 = ((y0 + 1) % s) * s;
    for (let x = 0; x < S; x++) {
      const fx = x * 0.5, x0 = Math.floor(fx), tx = fx - x0, x1 = (x0 + 1) % s;
      const a = src[r0 + x0], b = src[r0 + x1], c = src[r1 + x0], d = src[r1 + x1];
      out[y * S + x] = a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
    }
  }
  return out;
}

function sstep(a, b, x) {
  const t = x <= a ? 0 : x >= b ? 1 : (x - a) / (b - a);
  return t * t * (3 - 2 * t);
}

// RGBA byte buffer, opaque; writes of 255 * value clamp and round by themselves
function buf(S) {
  const d = new Uint8ClampedArray(S * S * 4);
  d.fill(255);
  return d;
}

function canvasTex(S, d, { srgb = true, repeat = null, aniso = 1 } = {}) {
  const c = document.createElement("canvas");
  c.width = c.height = S;
  c.getContext("2d").putImageData(new ImageData(d, S, S), 0, 0);
  const t = new THREE.CanvasTexture(c);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  if (repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(repeat[0], repeat[1]); }
  t.anisotropy = aniso;
  return t;
}

// a linear greyscale map (bump) from a field in [0, 1]
function greyTex(S, f) {
  const d = buf(S);
  for (let i = 0, o = 0; i < f.length; i++, o += 4) d[o] = d[o + 1] = d[o + 2] = 255 * f[i];
  return canvasTex(S, d, { srgb: false });
}

function radial(stops) {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d");
  const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  for (const [k, col] of stops) grd.addColorStop(k, col);
  g.fillStyle = grd;
  g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

/** Build every shared texture once. maxAniso: renderer.capabilities.getMaxAnisotropy(). */
export function makeTextures(maxAniso = 1) {
  const t0 = performance.now();
  const T = { parts: {} };
  const aniso = Math.min(4, maxAniso);
  let tp = t0;
  const lap = (k) => { const now = performance.now(); T.parts[k] = +(now - tp).toFixed(1); tp = now; };

  // ---- mossy forest floor: a detail map multiplied over the ground's vertex colours ------
  {
    const S = 256, n = fbm(S, 8, 4, 1), patch = up2(fbm(128, 8, 3, 2), 128);
    const d = buf(S);
    for (let i = 0, o = 0; i < S * S; i++, o += 4) {
      const fine = 0.6 * hash(i, 4) + 0.2 * n[i];
      const soil = sstep(0.52, 0.66, patch[i]); // bare soil between moss cushions
      const clump = sstep(0.35, 0.75, n[i]) * (1 - soil);
      // low-frequency contrast kept small (the vertex colours carry the large patches), so the
      // 28 mm tile reads as grain rather than a repeating quilt from the overview camera
      let r = 0.86 + 0.10 * clump - 0.12 * fine + 0.04 * soil; // soil: warmer, browner
      let g = 0.95 + 0.06 * clump - 0.10 * fine - 0.02 * soil;
      let b = 0.70 + 0.05 * clump - 0.01 * soil;
      const speck = hash(i, 5);
      if (speck > 0.9965) { r += 0.25; g += 0.22; b += 0.18; } // pale grit
      else if (speck < 0.004) { r -= 0.3; g -= 0.3; b -= 0.3; } // dark crumbs
      d[o] = 255 * r; d[o + 1] = 255 * g; d[o + 2] = 255 * b;
    }
    T.groundMap = canvasTex(S, d, { repeat: [100, 100], aniso }); // a 28 mm tile, 0.11 mm per texel
  }
  lap("ground");

  // ---- weathered rock: speckled grain, vertical weathering streaks, lichen flecks ----------
  {
    const S = 256, n = up2(fbm(128, 6, 4, 11), 128), streak = up2(fbm(128, 4, 3, 12, 8, 1), 128);
    const lich = up2(fbm(128, 10, 3, 13), 128);
    const d = buf(S);
    for (let i = 0, o = 0; i < S * S; i++, o += 4) {
      const gr = hash(i, 14);
      let v = 0.78 + 0.22 * n[i] - 0.14 * streak[i] + (gr - 0.5) * 0.22;
      const l = sstep(0.62, 0.7, lich[i]);
      if (l > 0) { d[o] = 255 * (v + 0.12 * l); d[o + 1] = 255 * (v + 0.16 * l); d[o + 2] = 255 * (v - 0.02 * l); continue; }
      if (gr > 0.985) v -= 0.25;
      d[o] = 255 * v; d[o + 1] = 252 * v; d[o + 2] = 247 * v;
    }
    T.rockMap = canvasTex(S, d, { repeat: [2, 2] });
    T.rockBump = T.rockMap; // the grain itself is the relief
  }
  lap("rock");

  // ---- mushroom caps (sphere UVs: u around, v from the rim up to the top) ------------------
  {
    const S = 256, fib = fbm(S, 4, 3, 21, 16, 1), mott = up2(fbm(128, 6, 3, 22), 128);
    const spot = up2(fbm(128, 10, 2, 23), 128), vein = up2(fbm(128, 5, 3, 24, 12, 1), 128);
    const cap = buf(S), capH = new Float32Array(S * S), glow = buf(S), glowE = new Float32Array(S * S);
    for (let y = 0, i = 0; y < S; y++) {
      const v = 1 - y / S; // 0 rim .. 1 top (canvas y down, flipY)
      const veil = sstep(0.1, 0.3, v);
      for (let x = 0; x < S; x++, i++) {
        const o = 4 * i, sp = sstep(0.70, 0.74, spot[i]);
        // red cap: deeper red at the rim, fine radial fibres, pale veil remnants
        const f = 0.82 + 0.3 * fib[i];
        const r = (0.70 + 0.25 * v + 0.10 * mott[i]) * f, g = (0.10 + 0.12 * v + 0.05 * mott[i]) * f, b = (0.08 + 0.05 * v) * f;
        const fl = sp * veil;
        cap[o] = 255 * (r + (0.92 - r) * fl); cap[o + 1] = 255 * (g + (0.82 - g) * fl); cap[o + 2] = 255 * (b + (0.66 - b) * fl);
        capH[i] = 0.5 * fib[i] + 0.5 * sp;
        // glowing cap: pale and translucent-looking by day (albedo); its veins and spots carry
        // the light at night (emissive)
        const ridge = 1 - Math.abs(2 * vein[i] - 1), r3 = ridge * ridge * ridge;
        glowE[i] = 0.18 + 0.6 * r3 * r3 + 0.55 * sp + 0.2 * (1 - v);
        const a = 0.78 + 0.12 * v + 0.1 * fib[i] + 0.1 * sp;
        glow[o] = 219 * a; glow[o + 1] = 242 * a; glow[o + 2] = 255 * a;
      }
    }
    T.capMap = canvasTex(S, cap);
    T.capBump = greyTex(S, capH);
    T.glowMap = canvasTex(S, glow);
    T.glowEmit = canvasTex(S, (() => { const e = buf(S); for (let i = 0; i < S * S; i++) e[4 * i] = e[4 * i + 1] = e[4 * i + 2] = 255 * glowE[i]; return e; })());
    // gills: radial lamellae on the cap underside (circle UVs are planar)
    const G = 128, gill = new Float32Array(G * G);
    for (let y = 0, i = 0; y < G; y++) {
      for (let x = 0; x < G; x++, i++) {
        const dx = x / 64 - 1, dy = y / 64 - 1, r = Math.sqrt(dx * dx + dy * dy), a = Math.atan2(dy, dx);
        const lam = Math.sqrt(Math.sqrt(Math.abs(Math.sin(a * 48 + 0.6 * Math.sin(a * 7)))));
        const half = r > 0.55 ? Math.sqrt(Math.sqrt(Math.abs(Math.cos(a * 48)))) : 1; // short gills between
        gill[i] = (0.55 + 0.45 * Math.min(lam, half)) * (sstep(0.12, 0.3, r) * 0.6 + 0.4) * (1 - 0.35 * sstep(0.9, 1.0, r));
      }
    }
    T.gillMap = greyTex(G, gill);
    T.gillMap.colorSpace = THREE.SRGBColorSpace; // used as albedo and emissive
  }
  lap("caps");

  // ---- fern fronds (plane UVs: u along the blade, v across it) -----------------------------
  {
    const S = 256, n = up2(fbm(128, 8, 3, 31), 128), d = buf(S), h = new Float32Array(S * S);
    for (let y = 0, i = 0; y < S; y++) {
      const off = Math.abs(y / S - 0.5);
      const rib = 1 - sstep(0.004, 0.014, off), edge = 1 - 0.30 * sstep(0.32, 0.5, off), inner = sstep(0.01, 0.04, off);
      for (let x = 0; x < S; x++, i++) {
        const side = Math.abs(Math.sin((x / S * 26 - off * 7) * Math.PI)); // veins sweeping to the tip
        const lit = Math.max(rib, 0.6 * (1 - sstep(0.04, 0.12, side)) * inner);
        h[i] = lit;
        const o = 4 * i;
        d[o] = 255 * ((0.62 + 0.12 * n[i]) * edge + 0.35 * lit);
        d[o + 1] = 255 * ((0.95 + 0.06 * n[i]) * edge + 0.12 * lit);
        d[o + 2] = 255 * (0.55 * edge + 0.18 * lit);
      }
    }
    T.fernMap = canvasTex(S, d);
    T.fernBump = greyTex(S, h);
  }
  lap("fern");

  // ---- creatures --------------------------------------------------------------------------
  // compound eye: hexagonal facets, each with a bright centre and a dark rim (not tiled: the
  // only seam is the sphere's own u seam at the back of the eye)
  {
    const S = 128, cell = 3, cw = cell * Math.sqrt(3), ch = cell * 1.5;
    const d = buf(S), h = new Float32Array(S * S);
    for (let y = 0, i = 0; y < S; y++) {
      const row = Math.round(y / ch);
      for (let x = 0; x < S; x++, i++) {
        let best = 1e9;
        for (let ry = row - 1; ry <= row + 1; ry++) {
          const ox = (ry & 1) * 0.5, cx = Math.round(x / cw - ox), py = ry * ch;
          for (let k = cx - 1; k <= cx + 1; k++) {
            const px = (k + ox) * cw, q = (x - px) * (x - px) + (y - py) * (y - py);
            if (q < best) best = q;
          }
        }
        const f = 1 - sstep(0.55, 0.9, Math.sqrt(best) / cell);
        h[i] = f;
        d[4 * i] = 255 * (0.55 + 0.45 * f); d[4 * i + 1] = 255 * (0.05 + 0.10 * f); d[4 * i + 2] = 255 * (0.06 + 0.06 * f);
      }
    }
    T.eyeMap = canvasTex(S, d);
    T.eyeBump = greyTex(S, h);
  }
  lap("eye");
  // wing: clear membrane with a few dark longitudinal veins and two cross-veins
  {
    const S = 128, w = new Float32Array(S * S);
    for (let y = 0, i = 0; y < S; y++) {
      const v = y / S, cross = v > 0.38 && v < 0.62;
      for (let x = 0; x < S; x++, i++) {
        const u = x / S, fan = 0.4 + 0.6 * u; // veins fan out toward the tip
        let vein = 0;
        for (let c = 0; c < 4; c++) {
          const vy = 0.5 + ([-0.28, -0.1, 0.08, 0.24][c]) * fan;
          vein = Math.max(vein, 1 - sstep(0.004, 0.012, Math.abs(v - vy)));
        }
        if (cross) vein = Math.max(vein, 1 - sstep(0.003, 0.009, Math.abs(u - 0.42)), 1 - sstep(0.003, 0.009, Math.abs(u - 0.62)));
        w[i] = 1 - 0.65 * vein * sstep(0.0, 0.08, u) * (1 - sstep(0.9, 1.0, u));
      }
    }
    T.wingMap = greyTex(S, w);
    T.wingMap.colorSpace = THREE.SRGBColorSpace;
  }
  // spider legs: banded (cylinder UV v runs along the segment)
  {
    const S = 64, d = buf(S);
    for (let y = 0, i = 0; y < S; y++) {
      const band = sstep(0.35, 0.45, Math.abs(Math.sin((y / S) * Math.PI * 2)));
      for (let x = 0; x < S; x++, i++) {
        d[4 * i] = 255 * (0.16 + 0.42 * band); d[4 * i + 1] = 255 * (0.12 + 0.30 * band); d[4 * i + 2] = 255 * (0.10 + 0.18 * band);
      }
    }
    T.legMap = canvasTex(S, d);
  }
  // spider abdomen: speckled bristly fur
  {
    const S = 128, n = fbm(S, 8, 4, 41), d = buf(S), h = new Float32Array(S * S);
    for (let i = 0; i < S * S; i++) {
      const s = hash(i, 42), v = 0.55 + 0.5 * n[i] + (s > 0.97 ? 0.45 : s < 0.08 ? -0.25 : 0);
      h[i] = 0.5 * n[i] + 0.5 * s;
      d[4 * i] = 255 * v; d[4 * i + 1] = 235 * v; d[4 * i + 2] = 217 * v;
    }
    T.furMap = canvasTex(S, d);
    T.furBump = greyTex(S, h);
  }
  lap("creatures");

  // ---- sprites and decals -----------------------------------------------------------------
  T.halo = radial([[0, "rgba(255,255,255,0.9)"], [0.2, "rgba(255,255,255,0.45)"], [0.55, "rgba(255,255,255,0.12)"],
    [1, "rgba(255,255,255,0)"]]);
  T.dot = radial([[0, "rgba(255,255,255,1)"], [0.4, "rgba(255,255,255,0.6)"], [1, "rgba(255,255,255,0)"]]);
  T.contact = radial([[0, "rgba(0,0,0,0.75)"], [0.45, "rgba(0,0,0,0.45)"], [0.8, "rgba(0,0,0,0.12)"],
    [1, "rgba(0,0,0,0)"]]);
  lap("sprites");
  T.ms = performance.now() - t0;
  return T;
}
