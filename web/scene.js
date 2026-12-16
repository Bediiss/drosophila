// The miniature clearing, its lighting, and procedural fly + spider meshes.
// World units are mm. The server uses z-up (x, y, z); Three.js is y-up: (x, z, -y).
import * as THREE from "three";

export const W = (x, y, z) => new THREE.Vector3(x, z, -y);

// the clearing's rim: a soft mound just outside the arena (radius 115 mm), mm
const RIM_IN = 112, RIM_PEAK = 150;
export function rimHeight(r) {
  if (r <= RIM_IN) return 0;
  const rise = THREE.MathUtils.smoothstep(r, RIM_IN, RIM_PEAK);
  const fall = 1 - 0.7 * THREE.MathUtils.smoothstep(r, RIM_PEAK, 320);
  return 6 * rise * fall;
}

function rng(seed) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}

function noise2(x, y) {
  return Math.sin(x * 0.11) * Math.cos(y * 0.13) + 0.5 * Math.sin(x * 0.31 + y * 0.17)
    + 0.25 * Math.cos(x * 0.7 - y * 0.5);
}

// the same solid props the server collides with (arena.py), for keeping the camera clear;
// world coordinates (z up, mm), grown by margin m
function leafZ(f, x, y) {
  const c = Math.cos(f.yaw), s = Math.sin(f.yaw), dx = x - f.x, dy = y - f.y;
  const u = (c * dx + s * dy) / f.length;
  if (Math.abs(u) >= 1) return null;
  const e = f.width * Math.sqrt(1 - u * u), v = Math.abs(-s * dx + c * dy);
  return v >= e ? null : f.z * (1 - 1.6 * u * u) + 0.4 * v / e;
}
export function insideProp(a, x, y, z, m) {
  for (const r of a.rocks) {
    const zz = Math.max(z, 0);
    if (((x - r.x) / (r.rx + m)) ** 2 + ((y - r.y) / (r.ry + m)) ** 2 + (zz / (r.h + m)) ** 2 < 1) return true;
  }
  for (const o of a.mushrooms) {
    const d = Math.hypot(x - o.x, y - o.y), dome = 1.8 * o.cap_th;
    if (d < o.stem_r + m && z < o.cap_z) return true;
    if (z >= o.cap_z) { if ((d / (o.cap_r + m)) ** 2 + ((z - o.cap_z) / (dome + m)) ** 2 < 1) return true; }
    else if (z > o.cap_z - 0.2 - m && d < o.cap_r + m) return true;
  }
  for (const f of a.ferns) {
    if (Math.hypot(x - f.x, y - f.y) < 0.6 + m && z < f.z) return true;
    const zl = leafZ(f, x, y);
    if (zl !== null && zl >= 1.5 && Math.abs(z - zl) < 0.35 + m) return true;
  }
  return false;
}

export function buildWorld(scene, arena) {
  const R = rng(11);
  const glowMats = [];
  const glowLights = [];

  // ground: mossy disc with soil patches, wide enough to fade fully into the distance fog
  const gGeo = new THREE.CircleGeometry(1400, 160, 0, Math.PI * 2);
  gGeo.rotateX(-Math.PI / 2);
  const col = [];
  const pos = gGeo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), z = pos.getZ(i);
    const r = Math.hypot(x, z);
    const n = noise2(x, z);
    const moss = new THREE.Color().setHSL(0.27 + 0.03 * n, 0.45, 0.20 + 0.05 * n);
    const soil = new THREE.Color().setHSL(0.08, 0.35, 0.18 + 0.03 * n);
    const c = moss.lerp(soil, Math.max(0, Math.min(1, 0.35 - 0.25 * n + (r < 40 ? 0.15 : 0))));
    col.push(c.r, c.g, c.b);
  }
  gGeo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  const ground = new THREE.Mesh(gGeo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95 }));
  ground.receiveShadow = true;
  scene.add(ground);

  // grass blades (instanced), kept clear of rocks and stems
  const blade = new THREE.ConeGeometry(0.22, 1, 3, 1);
  blade.translate(0, 0.5, 0);
  const grassMat = new THREE.MeshStandardMaterial({ color: 0x5f8f3a, roughness: 0.8 });
  const N = 3200;
  const grass = new THREE.InstancedMesh(blade, grassMat, N);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler();
  const gc = new THREE.Color();
  let k = 0;
  while (k < N) {
    const a = R() * Math.PI * 2, r = Math.sqrt(R()) * 150;
    const x = r * Math.cos(a), y = r * Math.sin(a);
    if (arena.rocks.some((o) => Math.hypot((x - o.x) / (o.rx + 2), (y - o.y) / (o.ry + 2)) < 1)) continue;
    if (Math.hypot(x, y) < 18 && R() < 0.8) continue; // a bare spot in the middle
    const h = 1.2 + R() * 3.3; // mm: short moss-grass so the 2.5 mm fly stays visible
    e.set((R() - 0.5) * 0.5, R() * 6.28, (R() - 0.5) * 0.5);
    q.setFromEuler(e);
    m4.compose(W(x, y, rimHeight(r)), q, new THREE.Vector3(1, h, 1));
    grass.setMatrixAt(k, m4);
    grass.setColorAt(k, gc.setHSL(0.23 + R() * 0.08, 0.5, 0.25 + R() * 0.15));
    k++;
  }
  grass.receiveShadow = true;
  scene.add(grass);

  // the clearing's edge: a low mossy, earthen rim (a few mm high) that fades out into open
  // ground and the distance fog; nothing tall, so zooming out never puts geometry in the lens
  const rimGeo = new THREE.RingGeometry(RIM_IN, 1400, 160, 48);
  rimGeo.rotateX(-Math.PI / 2);
  const rp = rimGeo.attributes.position, rimCol = [];
  const mossC = new THREE.Color(), earthC = new THREE.Color(), farC = new THREE.Color(0x3a3626);
  for (let i = 0; i < rp.count; i++) {
    const x = rp.getX(i), z = rp.getZ(i), r = Math.hypot(x, z), n = noise2(x * 0.3, z * 0.3);
    rp.setY(i, 0.04 + rimHeight(r) * (1 + 0.25 * n)); // just above the ground disc
    mossC.setHSL(0.26 + 0.03 * n, 0.42, 0.19 + 0.04 * n);
    earthC.setHSL(0.08 + 0.01 * n, 0.3, 0.16 + 0.03 * n);
    const c = mossC.lerp(earthC, THREE.MathUtils.smoothstep(r, RIM_PEAK - 10, RIM_PEAK + 40));
    c.lerp(farC, THREE.MathUtils.smoothstep(r, 260, 700));
    rimCol.push(c.r, c.g, c.b);
  }
  rimGeo.setAttribute("color", new THREE.Float32BufferAttribute(rimCol, 3));
  rimGeo.computeVertexNormals();
  const rim = new THREE.Mesh(rimGeo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1 }));
  rim.receiveShadow = true;
  scene.add(rim);

  // rocks: noisy ellipsoids, moss on top
  for (const o of arena.rocks) {
    const g = new THREE.IcosahedronGeometry(1, 4);
    const p = g.attributes.position, cols = [];
    for (let i = 0; i < p.count; i++) {
      const v = new THREE.Vector3().fromBufferAttribute(p, i);
      const d = 1 + 0.08 * noise2(v.x * 40, v.z * 40 + v.y * 30);
      p.setXYZ(i, v.x * d, Math.max(v.y * d, -0.15), v.z * d);
      const up = v.y;
      const c = new THREE.Color(0x77797a).lerp(new THREE.Color(0x4f7d33), Math.max(0, Math.min(1, (up - 0.35) * 2.2)));
      cols.push(c.r, c.g, c.b);
    }
    g.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
    g.computeVertexNormals();
    const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9 }));
    mesh.scale.set(o.rx, o.h, o.ry);
    mesh.position.copy(W(o.x, o.y, 0));
    mesh.castShadow = mesh.receiveShadow = true;
    scene.add(mesh);
  }

  // mushrooms
  for (const o of arena.mushrooms) {
    const grp = new THREE.Group();
    const stem = new THREE.Mesh(new THREE.CylinderGeometry(o.stem_r * 0.8, o.stem_r * 1.1, o.cap_z + o.cap_th * 0.4, 20),
      new THREE.MeshStandardMaterial({ color: 0xefe6d2, roughness: 0.7 }));
    stem.position.y = (o.cap_z + o.cap_th * 0.4) / 2;
    stem.castShadow = true;
    grp.add(stem);
    const capMat = o.glow
      ? new THREE.MeshStandardMaterial({ color: 0x5fd6ff, emissive: 0x2ab8ff, emissiveIntensity: 0.0, roughness: 0.45 })
      : new THREE.MeshStandardMaterial({ color: 0xc8342b, roughness: 0.5 });
    const cap = new THREE.Mesh(new THREE.SphereGeometry(o.cap_r, 40, 18, 0, Math.PI * 2, 0, Math.PI / 2), capMat);
    cap.scale.y = (o.cap_th * 1.8) / o.cap_r;
    cap.position.y = o.cap_z;
    cap.castShadow = true;
    grp.add(cap);
    const gills = new THREE.Mesh(new THREE.CircleGeometry(o.cap_r * 0.98, 40),
      new THREE.MeshStandardMaterial({ color: o.glow ? 0x9fe4ff : 0xd9c7a6, side: THREE.DoubleSide, roughness: 1,
        emissive: o.glow ? 0x2ab8ff : 0x000000, emissiveIntensity: 0 }));
    gills.rotation.x = Math.PI / 2;
    gills.position.y = o.cap_z + 0.05;
    grp.add(gills);
    if (!o.glow) {
      const dotMat = new THREE.MeshStandardMaterial({ color: 0xfff6e6, roughness: 0.8 });
      for (let i = 0; i < 14; i++) {
        const a = R() * Math.PI * 2, r = Math.sqrt(R()) * o.cap_r * 0.85;
        const yy = o.cap_th * 1.8 * Math.sqrt(Math.max(0, 1 - (r / o.cap_r) ** 2));
        const dot = new THREE.Mesh(new THREE.SphereGeometry(o.cap_r * 0.07, 8, 6), dotMat);
        dot.position.set(r * Math.cos(a), o.cap_z + yy, r * Math.sin(a));
        dot.scale.y = 0.4;
        grp.add(dot);
      }
    } else {
      glowMats.push(capMat, gills.material);
      const light = new THREE.PointLight(0x48c8ff, 0, 70, 2);
      light.position.y = o.cap_z - 1;
      grp.add(light);
      glowLights.push(light);
    }
    grp.position.copy(W(o.x, o.y, 0));
    scene.add(grp);
  }

  // fern leaves: arched, serrated blades (they sway in the wind)
  const ferns = [];
  const fernMat = new THREE.MeshStandardMaterial({ color: 0x3f8f3a, side: THREE.DoubleSide, roughness: 0.7 });
  for (const f of arena.ferns) {
    const g = new THREE.PlaneGeometry(2 * f.length, 2 * f.width, 40, 8);
    const p = g.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const u = p.getX(i) / f.length, v = p.getY(i) / f.width;
      const edge = Math.sqrt(Math.max(0, 1 - u * u)) * (0.85 + 0.15 * Math.abs(Math.sin(u * 22)));
      p.setY(i, v * edge * f.width);
      p.setZ(i, -1.6 * f.z * u * u + 0.4 * Math.abs(v)); // arch: highest in the middle
    }
    g.computeVertexNormals();
    const leaf = new THREE.Mesh(g, fernMat);
    leaf.rotation.x = -Math.PI / 2;
    const holder = new THREE.Group();
    holder.add(leaf);
    holder.rotation.y = f.yaw;
    holder.position.copy(W(f.x, f.y, f.z));
    leaf.castShadow = leaf.receiveShadow = true;
    scene.add(holder);
    ferns.push({ holder, base: f.yaw, phase: R() * 6.28 });
    const stalk = new THREE.Mesh(new THREE.CylinderGeometry(0.4, 0.6, f.z, 8), fernMat);
    stalk.position.copy(W(f.x, f.y, f.z / 2));
    scene.add(stalk);
  }

  // food: berries
  const berryMat = new THREE.MeshStandardMaterial({ color: 0x8a1f4d, roughness: 0.3, metalness: 0.1 });
  for (const [x, y] of arena.food) {
    for (let i = 0; i < 3; i++) {
      const b = new THREE.Mesh(new THREE.SphereGeometry(1.0 + R() * 0.5, 14, 10), berryMat);
      b.position.copy(W(x + (R() - 0.5) * 3, y + (R() - 0.5) * 3, 1.0));
      b.castShadow = true;
      scene.add(b);
    }
  }

  // fireflies
  const ffGeo = new THREE.BufferGeometry();
  const ffPos = new Float32Array(80 * 3);
  for (let i = 0; i < 80; i++) {
    const a = R() * 6.28, r = 20 + R() * 140;
    ffPos.set([r * Math.cos(a), 8 + R() * 40, r * Math.sin(a)], i * 3);
  }
  ffGeo.setAttribute("position", new THREE.BufferAttribute(ffPos, 3));
  const fireflies = new THREE.Points(ffGeo, new THREE.PointsMaterial({ color: 0xfff27a, size: 1.6,
    transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
  scene.add(fireflies);

  // spores: faint motes rising from the moss at dusk and night
  const spGeo = new THREE.BufferGeometry();
  const spPos = new Float32Array(160 * 3);
  for (let i = 0; i < 160; i++) {
    const a = R() * 6.28, r = Math.sqrt(R()) * 140;
    spPos.set([r * Math.cos(a), R() * 60, r * Math.sin(a)], i * 3);
  }
  spGeo.setAttribute("position", new THREE.BufferAttribute(spPos, 3));
  const spores = new THREE.Points(spGeo, new THREE.PointsMaterial({ color: 0xb9ffd8, size: 0.7,
    transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
  scene.add(spores);
  return { glowMats, glowLights, fireflies, ferns, spores };
}

/** Wind sway, drifting fireflies, rising spores, breathing glow (cheap per-frame updates). */
export function animateWorld(world, tWall, night) {
  for (const f of world.ferns) {
    f.holder.rotation.y = f.base + 0.05 * Math.sin(tWall * 0.0011 + f.phase);
    f.holder.rotation.z = 0.035 * Math.sin(tWall * 0.0017 + f.phase * 1.7);
  }
  if (night > 0.02) {
    const ff = world.fireflies.geometry.attributes.position;
    for (let i = 0; i < ff.count; i++) {
      ff.setY(i, ff.getY(i) + 0.03 * Math.sin(tWall * 0.001 + i));
      ff.setX(i, ff.getX(i) + 0.02 * Math.cos(tWall * 0.0007 + i * 1.3));
    }
    ff.needsUpdate = true;
    const sp = world.spores.geometry.attributes.position;
    for (let i = 0; i < sp.count; i++) {
      let y = sp.getY(i) + 0.025;
      if (y > 60) y = 0;
      sp.setY(i, y);
    }
    sp.needsUpdate = true;
  }
  world.spores.material.opacity = 0.55 * night;
  const breathe = 0.85 + 0.15 * Math.sin(tWall * 0.0012);
  for (const m of world.glowMats) m.emissiveIntensity *= breathe;
}

function radialTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d");
  const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grd.addColorStop(0, "rgba(255,255,255,1)");
  grd.addColorStop(0.35, "rgba(255,255,255,0.85)");
  grd.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grd;
  g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

// ---- lighting / sky -----------------------------------------------------------------------
export function buildSky(scene) {
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false,
    uniforms: { top: { value: new THREE.Color() }, bottom: { value: new THREE.Color() } },
    vertexShader: "varying vec3 vP; void main(){ vP = (modelMatrix*vec4(position,1.)).xyz; gl_Position = projectionMatrix*viewMatrix*vec4(vP,1.); }",
    fragmentShader: "uniform vec3 top; uniform vec3 bottom; varying vec3 vP; void main(){ float h = normalize(vP).y*.5+.5; gl_FragColor = vec4(mix(bottom, top, smoothstep(.45,.9,h)),1.); }",
  });
  const sky = new THREE.Mesh(new THREE.SphereGeometry(1500, 32, 16), skyMat);
  scene.add(sky);
  const hemi = new THREE.HemisphereLight(0xbfe3ff, 0x2a3a1c, 0.6);
  scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xfff1d6, 2.5);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  const sc = sun.shadow.camera;
  sc.left = sc.bottom = -170; sc.right = sc.top = 170; sc.near = 10; sc.far = 900;
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.3;
  scene.add(sun, sun.target);
  const moon = new THREE.DirectionalLight(0x8fb2ff, 0.0);
  scene.add(moon, moon.target);
  scene.fog = new THREE.Fog(0x9cc6e0, 320, 950); // the open distance fades into the sky colour
  const stGeo = new THREE.BufferGeometry();
  const stPos = [];
  const R = rng(5);
  for (let i = 0; i < 900; i++) {
    const u = R(), v = R() * 0.95;
    const th = 2 * Math.PI * u, ph = Math.acos(1 - v);
    stPos.push(1350 * Math.sin(ph) * Math.cos(th), 1350 * Math.cos(ph) + 40, 1350 * Math.sin(ph) * Math.sin(th));
  }
  stGeo.setAttribute("position", new THREE.Float32BufferAttribute(stPos, 3));
  const stars = new THREE.Points(stGeo, new THREE.PointsMaterial({ color: 0xffffff, size: 2.2,
    sizeAttenuation: false, transparent: true, opacity: 0, depthWrite: false, fog: false }));
  scene.add(stars);
  const glowTex = radialTexture();
  const moonDisc = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: 0xf4f1ff,
    transparent: true, opacity: 0, depthWrite: false, fog: false }));
  moonDisc.scale.set(90, 90, 1);
  const moonHalo = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: 0x7f9cff,
    transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending, fog: false }));
  moonHalo.scale.set(420, 420, 1);
  scene.add(moonDisc, moonHalo);
  return { skyMat, hemi, sun, moon, stars, moonDisc, moonHalo };
}

export function setTimeOfDay(env, world, tod, target) {
  const elev = -Math.cos(2 * Math.PI * tod); // -1 midnight .. 1 noon
  const az = 2 * Math.PI * tod;
  const day = THREE.MathUtils.smoothstep(elev, -0.15, 0.25);
  const dusk = Math.exp(-((elev - 0.02) ** 2) / 0.012);
  const sunDir = new THREE.Vector3(Math.cos(az) * Math.sqrt(1 - elev * elev), Math.max(elev, 0.05), Math.sin(az) * 0.6);
  env.sun.position.copy(target).addScaledVector(sunDir.normalize(), 400);
  env.sun.target.position.copy(target);
  env.sun.intensity = 2.6 * day;
  env.sun.color.setHSL(0.09 + 0.04 * day, 0.6 + 0.3 * dusk, 0.75 + 0.15 * day);
  env.moon.position.copy(target).add(new THREE.Vector3(-150, 300, 120));
  env.moon.target.position.copy(target);
  env.moon.intensity = 0.35 * (1 - day);
  env.hemi.intensity = 0.18 + 0.55 * day;
  const top = new THREE.Color().setHSL(0.6, 0.55, 0.06 + 0.5 * day);
  const bottom = new THREE.Color().setHSL(0.08 + 0.5 * day * 0.1, 0.5, 0.08 + 0.45 * day).lerp(new THREE.Color(0xff9a55), 0.6 * dusk);
  env.skyMat.uniforms.top.value.copy(top);
  env.skyMat.uniforms.bottom.value.copy(bottom);
  env.scene.fog.color.copy(bottom);
  const night = 1 - day;
  for (const m of world.glowMats) m.emissiveIntensity = 0.15 + 1.6 * night;
  for (const l of world.glowLights) l.intensity = 900 * night;
  world.fireflies.material.opacity = 0.9 * night;
  env.stars.material.opacity = 0.9 * THREE.MathUtils.smoothstep(night, 0.3, 1.0);
  const mdir = new THREE.Vector3(-Math.cos(az), Math.max(0.15, -elev * 0.8 + 0.3), -Math.sin(az) * 0.6).normalize();
  env.moonDisc.position.copy(mdir).multiplyScalar(1250);
  env.moonHalo.position.copy(env.moonDisc.position);
  env.moonDisc.material.opacity = 0.95 * night;
  env.moonHalo.material.opacity = 0.35 * night;
  return { day, night };
}

// ---- creatures ----------------------------------------------------------------------------
function seg(len, r, mat) {
  const g = new THREE.CylinderGeometry(r * 0.8, r, len, 6);
  g.translate(0, -len / 2, 0);
  return new THREE.Mesh(g, mat);
}

export function makeFly() {
  // built facing +x (local), y up
  const root = new THREE.Group();
  const body = new THREE.Group();
  root.add(body);
  const chit = new THREE.MeshStandardMaterial({ color: 0x9a6b3c, roughness: 0.55 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x2b2118, roughness: 0.6 });
  const thorax = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), chit);
  thorax.scale.set(0.55, 0.42, 0.45);
  thorax.position.y = 0.95;
  body.add(thorax);
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.32, 20, 14), chit);
  head.position.set(0.72, 1.05, 0);
  body.add(head);
  const eyeMat = new THREE.MeshStandardMaterial({ color: 0xc0151b, roughness: 0.35, metalness: 0.1 });
  for (const s of [-1, 1]) {
    const eye = new THREE.Mesh(new THREE.SphereGeometry(0.22, 18, 12), eyeMat);
    eye.position.set(0.78, 1.08, 0.2 * s);
    eye.scale.set(0.8, 1.0, 0.8);
    body.add(eye);
  }
  const abd = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), chit);
  abd.scale.set(0.78, 0.42, 0.46);
  abd.position.set(-0.95, 0.88, 0);
  body.add(abd);
  for (let i = 0; i < 4; i++) {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.4 - i * 0.05, 0.05, 6, 20), dark);
    ring.rotation.y = Math.PI / 2;
    ring.position.set(-0.75 - i * 0.28, 0.9, 0);
    ring.scale.set(1, 1.05, 1.1);
    body.add(ring);
  }
  // wings
  const wShape = new THREE.Shape();
  wShape.absellipse(0.75, 0, 0.75, 0.28, 0, Math.PI * 2, false, 0);
  const wMat = new THREE.MeshPhysicalMaterial({ color: 0xdfe9ff, transparent: true, opacity: 0.35,
    roughness: 0.1, side: THREE.DoubleSide, iridescence: 1, iridescenceIOR: 1.3, depthWrite: false });
  const wings = [];
  for (const s of [-1, 1]) {
    const pivot = new THREE.Group();
    pivot.position.set(0.15, 1.3, 0.12 * s);
    const w = new THREE.Mesh(new THREE.ShapeGeometry(wShape, 24), wMat);
    w.rotation.x = -Math.PI / 2;
    const yawer = new THREE.Group();
    yawer.add(w);
    pivot.add(yawer);
    body.add(pivot);
    wings.push({ pivot, yawer, s });
  }
  // wing blur: faint fans swept by the beating wings, shown while flying
  const blurMat = new THREE.MeshBasicMaterial({ color: 0xe8f0ff, transparent: true, opacity: 0.16,
    side: THREE.DoubleSide, depthWrite: false });
  const blurs = [];
  for (const s of [-1, 1]) {
    const fan = new THREE.Mesh(new THREE.CircleGeometry(1.45, 24, -1.1, 2.2), blurMat);
    fan.rotation.x = -Math.PI / 2;
    fan.position.set(0.1, 1.3, 0.12 * s);
    fan.rotation.z = s > 0 ? Math.PI : 0;
    fan.visible = false;
    body.add(fan);
    blurs.push(fan);
  }
  // legs: 3 per side
  const legs = [];
  const attach = [0.3, 0.05, -0.2];
  for (let i = 0; i < 3; i++) {
    for (const s of [-1, 1]) {
      const hip = new THREE.Group();
      hip.position.set(attach[i], 0.75, 0.18 * s);
      const fem = seg(0.62, 0.05, dark);
      const knee = new THREE.Group();
      knee.position.y = -0.62;
      const tib = seg(0.66, 0.04, dark);
      fem.add(knee);
      knee.add(tib);
      hip.add(fem);
      body.add(hip);
      legs.push({ hip, fem, knee, i, s });
    }
  }
  root.traverse((o) => { if (o.isMesh) o.castShadow = true; });
  return { root, body, wings, legs, blurs, wMat };
}

export function poseFly(f, st, tSim) {
  const leg = st.leg, mode = st.mode;
  const flying = mode === "ballistic" || mode === "flight";
  for (const L of f.legs) {
    const tripod = (L.i === 1 ? L.s : -L.s) > 0 ? 0 : Math.PI;
    const ph = leg * Math.PI * 2 + tripod;
    let swing = 0.35 * Math.sin(ph), lift = Math.max(0, Math.cos(ph)) * 0.35;
    if (mode !== "walk" && mode !== "forage") { swing = 0; lift = 0; }
    const splay = [0.9, 1.25, 2.1][L.i];
    let out = 0.95, kneeBend = -1.6;
    if (mode === "prep" && L.i === 1) { // the TTM jump: middle legs extend
      out = 0.95 - 0.6 * leg; kneeBend = -1.6 + 1.5 * leg;
    }
    if (flying) { out = 0.35; kneeBend = -2.2; swing = 0; lift = 0; }
    L.hip.rotation.set(0, 0, 0);
    L.hip.rotateY(L.s * (splay - Math.PI / 2) + swing);
    L.fem.rotation.set(L.s * -out - lift * L.s, 0, 0);
    L.knee.rotation.set(L.s * -kneeBend * 0.5, 0, 0);
  }
  f.body.position.y = mode === "prep" ? 0.35 * leg : 0;
  const flyingNow = st.wing > 0.5;
  for (const fan of f.blurs) fan.visible = flyingNow;
  f.wMat.opacity = flyingNow ? 0.18 : 0.35;
  for (const w of f.wings) {
    if (flyingNow) {
      const flap = Math.sin(tSim * 2 * Math.PI * 0.2) * 1.1; // 200 Hz wingbeat (t in ms)
      w.pivot.rotation.set(w.s * (-0.2 + flap), 0, 0);
      w.yawer.rotation.set(0, w.s * -1.2, 0);
    } else {
      w.pivot.rotation.set(w.s * -0.08, 0, 0);
      w.yawer.rotation.set(0, Math.PI - w.s * 0.18, 0); // folded back over the abdomen
    }
  }
}

export function makeSpider() {
  const root = new THREE.Group();
  const body = new THREE.Group();
  root.add(body);
  const fur = new THREE.MeshStandardMaterial({ color: 0x2a201b, roughness: 0.9 });
  const mark = new THREE.MeshStandardMaterial({ color: 0xc8762e, roughness: 0.8 });
  const ceph = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), fur);
  ceph.scale.set(2.4, 1.5, 2.0);
  ceph.position.set(0.8, 4.2, 0);
  body.add(ceph);
  const abd = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), fur);
  abd.scale.set(3.4, 2.7, 2.9);
  abd.position.set(-3.6, 4.6, 0);
  body.add(abd);
  for (let i = 0; i < 3; i++) {
    const chevron = new THREE.Mesh(new THREE.TorusGeometry(1.2 - i * 0.25, 0.18, 6, 16, Math.PI), mark);
    chevron.rotation.set(-Math.PI / 2, 0, Math.PI / 2);
    chevron.position.set(-3.0 - i * 1.0, 7.2 - i * 0.15, 0);
    body.add(chevron);
  }
  const eyeMat = new THREE.MeshStandardMaterial({ color: 0x050505, roughness: 0.05, metalness: 0.6, emissive: 0x330000 });
  const eyes = [[2.95, 4.6, 0.55, 0.42], [2.95, 4.6, -0.55, 0.42], [2.7, 5.1, 1.1, 0.22], [2.7, 5.1, -1.1, 0.22],
    [2.0, 5.6, 0.9, 0.18], [2.0, 5.6, -0.9, 0.18], [1.4, 5.6, 1.2, 0.2], [1.4, 5.6, -1.2, 0.2]];
  for (const [x, y, z, r] of eyes) {
    const e = new THREE.Mesh(new THREE.SphereGeometry(r, 12, 10), eyeMat);
    e.position.set(x, y, z);
    body.add(e);
  }
  for (const s of [-1, 1]) {
    const palp = seg(1.6, 0.22, fur);
    palp.position.set(3.0, 4.0, 0.5 * s);
    palp.rotation.set(0, 0, 0.9);
    body.add(palp);
  }
  const legs = [];
  const ang = [0.55, 0.2, -0.2, -0.6];
  for (let i = 0; i < 4; i++) {
    for (const s of [-1, 1]) {
      const hip = new THREE.Group();
      hip.position.set(1.4 - i * 0.6, 4.0, 1.2 * s);
      const fem = seg(6.2, 0.32, fur);
      const knee = new THREE.Group();
      knee.position.y = -6.2;
      const tib = seg(6.8, 0.24, fur);
      fem.add(knee);
      knee.add(tib);
      hip.add(fem);
      body.add(hip);
      legs.push({ hip, fem, knee, i, s, base: ang[i] });
    }
  }
  root.traverse((o) => { if (o.isMesh) o.castShadow = true; });
  return { root, body, legs, eyeMat };
}

export function poseSpider(sp, st) {
  // alternating tetrapod gait: each leg sweeps back on the ground (stance) and lifts forward
  // (swing); step size scales with how the spider is moving
  const crouch = st.mode === "crouch", lunge = st.mode === "lunge";
  const amp = { patrol: 1.0, stalk: 0.6, search: 0.8, lunge: 1.35 }[st.mode] || 0;
  for (const L of sp.legs) {
    const group = (L.i % 2 === 0) === (L.s > 0) ? 0 : Math.PI;
    const ph = st.leg * Math.PI * 2 + group + L.i * 0.35;
    const swingPhase = Math.sin(ph) > 0;
    const sweep = 0.32 * amp * Math.cos(ph);
    const lift = swingPhase ? 0.45 * amp * Math.sin(ph) : 0;
    L.hip.rotation.set(0, 0, 0);
    L.hip.rotateY(L.s * (Math.PI / 2 - L.base * 1.6) + sweep * L.s);
    const raise = crouch ? 0.35 : lunge ? -0.3 : 0;
    L.fem.rotation.set(L.s * (-2.15 - lift - raise), 0, 0);
    L.knee.rotation.set(L.s * (1.9 + raise * 1.5 + 0.6 * lift), 0, 0);
  }
  const low = crouch || st.mode === "search";
  const bob = amp ? 0.12 * Math.sin(st.leg * Math.PI * 4) : 0;
  sp.body.position.y = (low || lunge ? -1.5 : 0) + bob; // the pounce stays low (as the sim)
  sp.body.rotation.z = lunge ? -0.14 : crouch ? 0.08 : 0;
}

export function makeBird() {
  // stylised raptor, built facing +x; body ~25 mm long, wingspan ~80 mm
  const root = new THREE.Group();
  const body = new THREE.Group();
  root.add(body);
  const plum = new THREE.MeshStandardMaterial({ color: 0x3d4652, roughness: 0.8 });
  const belly = new THREE.MeshStandardMaterial({ color: 0xc9c2b2, roughness: 0.9 });
  const beakMat = new THREE.MeshStandardMaterial({ color: 0xe0a92c, roughness: 0.5 });
  const torso = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), plum);
  torso.scale.set(12, 6.5, 7.5);
  body.add(torso);
  const chest = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), belly);
  chest.scale.set(8, 5, 6);
  chest.position.set(3, -2, 0);
  body.add(chest);
  const head = new THREE.Mesh(new THREE.SphereGeometry(4.6, 20, 14), plum);
  head.position.set(12, 2.5, 0);
  body.add(head);
  const beak = new THREE.Mesh(new THREE.ConeGeometry(1.6, 5, 10), beakMat);
  beak.rotation.z = -Math.PI / 2;
  beak.position.set(17.5, 1.6, 0);
  body.add(beak);
  const eyeMat = new THREE.MeshStandardMaterial({ color: 0x111111, roughness: 0.1, metalness: 0.5 });
  for (const s of [-1, 1]) {
    const e = new THREE.Mesh(new THREE.SphereGeometry(0.9, 10, 8), eyeMat);
    e.position.set(14.5, 3.6, 2.6 * s);
    body.add(e);
  }
  const tail = new THREE.Mesh(new THREE.ConeGeometry(5, 12, 4, 1, true), plum);
  tail.rotation.z = Math.PI / 2;
  tail.scale.set(1, 1, 0.35);
  tail.position.set(-15, 0.5, 0);
  body.add(tail);
  const wingMat = new THREE.MeshStandardMaterial({ color: 0x4a5563, roughness: 0.85, side: THREE.DoubleSide });
  const wings = [];
  for (const s of [-1, 1]) {
    const shoulder = new THREE.Group();
    shoulder.position.set(2, 2.5, 4 * s);
    const inner = new THREE.Mesh(new THREE.BoxGeometry(14, 0.8, 18), wingMat);
    inner.position.z = 9 * s;
    const elbow = new THREE.Group();
    elbow.position.z = 18 * s;
    const outer = new THREE.Mesh(new THREE.BoxGeometry(10, 0.6, 20), wingMat);
    outer.position.set(-3, 0, 10 * s);
    outer.rotation.y = 0.35 * s;
    elbow.add(outer);
    shoulder.add(inner, elbow);
    body.add(shoulder);
    wings.push({ shoulder, elbow, s });
  }
  root.traverse((o) => { if (o.isMesh) o.castShadow = true; });
  const shadow = new THREE.Mesh(new THREE.CircleGeometry(1, 32), new THREE.MeshBasicMaterial({
    map: shadowTexture(), transparent: true, opacity: 0.0, depthWrite: false }));
  shadow.rotation.x = -Math.PI / 2;
  return { root, body, wings, shadow };
}

export function poseBird(b, st, night) {
  const diving = st.mode === "dive";
  for (const w of b.wings) {
    let up;
    if (diving) up = -0.55; // folded back in the stoop
    else if (st.mode === "circle") up = 0.12 + 0.08 * Math.sin(st.flap * 0.8); // soaring
    else up = 0.55 * Math.sin(st.flap * Math.PI * 2); // flapping
    w.shoulder.rotation.set(-w.s * up, diving ? -0.6 * w.s : 0, 0);
    w.elbow.rotation.set(-w.s * up * 0.6, 0, 0);
  }
  b.body.rotation.set(-st.roll, 0, -st.pitch, "YXZ");
  b.root.visible = st.mode !== "away";
  b.shadow.visible = st.mode !== "away";
  const alt = Math.max(1, st.p[2]);
  const size = 18 + alt * 0.12;
  b.shadow.scale.set(size, size, 1);
  b.shadow.material.opacity = (0.55 - Math.min(0.35, alt / 600)) * (1 - 0.8 * night);
}

function shadowTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d");
  const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grd.addColorStop(0, "rgba(0,0,0,0.9)");
  grd.addColorStop(0.6, "rgba(0,0,0,0.45)");
  grd.addColorStop(1, "rgba(0,0,0,0)");
  g.fillStyle = grd;
  g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}
