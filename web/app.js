// Sandbox client: connects to the local brain/world server and renders it.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { W, buildWorld, buildSky, setTimeOfDay, makeFly, poseFly, makeSpider, poseSpider, makeBird, poseBird,
  animateWorld, rimHeight, insideProp } from "./scene.js";
import { HUD } from "./hud.js";
import { makeTextures } from "./textures.js";
import { Perf } from "./perf.js";
import { Interp, wrapPi } from "./interp.js";
import { FlyTrack } from "./view.js";
import { Cascade } from "./cascade.js";

const canvas = document.getElementById("view");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.outputColorSpace = THREE.SRGBColorSpace;
const perf = new Perf(renderer); // Gate 0 telemetry (P toggles the overlay)
window.__perf = perf; // for console inspection
const interp = new Interp(); // smooth motion between server frames

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 4000);
camera.position.set(14, 9, 16);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.minDistance = 3;
controls.maxDistance = 340; // zoomed out, the whole clearing and its rim; no further
const CAM_R_MAX = 260, TARGET_R_MAX = 115; // the orbit stays over the open clearing and its rim
controls.maxPolarAngle = THREE.MathUtils.degToRad(84); // never look up from below the ground
const eyeCam = new THREE.PerspectiveCamera(110, 300 / 190, 0.05, 2000);
// Gate 4 fly-eye POV: the main view from the fly's head. A fly sees almost all the way round
// (the sim's rear blind spot is +-150 deg); one perspective image can show only part of that,
// so it shows the central 140 deg horizontally, and the head is stabilised against body pitch
// and roll (real flies do this), keeping 30% of them so flight still reads as flight.
const POV_HFOV = 140, POV_STAB = 0.3;
const povCam = new THREE.PerspectiveCamera(110, 16 / 9, 0.05, 2000);
const track = new FlyTrack(); // what the cameras follow (Gate 4: no respawn in the void)
const cascade = new Cascade();
const pov = { p: null, yaw: 0, pitch: 0, roll: 0 }; // last drawn head pose (held while carried off)

const env = buildSky(scene);
env.scene = scene;
let world = null, hud = null, fly = null, spider = null, bird = null, frame = null, arena = null;
let camMode = "follow", pip = true, lastFly = new THREE.Vector3(), camReady = false;
// Gate 2 macro framing: the follow camera sits close to the fly; during a strike it eases to
// an over-the-shoulder view (behind the fly, opposite the predator) so both read in frame,
// unless the user has just orbited the camera by hand.
const CAM_OFFSET = new THREE.Vector3(6, 4.2, 7.8), CAM_DIST = 12, CAM_UP = 6;
let userCamAt = -1e9;
controls.addEventListener("start", () => { userCamAt = Infinity; });
controls.addEventListener("end", () => { userCamAt = performance.now(); });
const lookAt = new THREE.Vector3();

function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  povCam.aspect = w / h;
  povCam.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(POV_HFOV / 2)) / povCam.aspect));
  povCam.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();

// ---- connection --------------------------------------------------------------------------
const ws = new WebSocket(`ws://${location.host}/ws`);
const send = (o) => ws.readyState === 1 && ws.send(JSON.stringify(o));
ws.onclose = () => { document.getElementById("conn").style.display = "block";
  document.getElementById("conn").textContent = "disconnected: is the server still running?"; };
ws.onmessage = (ev) => {
  const tParse = performance.now();
  const m = JSON.parse(ev.data);
  const parseMs = performance.now() - tParse;
  if (m.type === "init") {
    document.getElementById("conn").style.display = "none";
    arena = m.arena;
    const tex = makeTextures(renderer.capabilities.getMaxAnisotropy()); // Gate 3: once, shared
    window.__texMs = tex.ms; window.__texParts = tex.parts;
    console.log(`[gate3] procedural textures built in ${tex.ms.toFixed(1)} ms`, JSON.stringify(tex.parts));
    world = buildWorld(scene, m.arena, tex);
    hud = new HUD(m);
    $("h-n").textContent = m.neurons.groups.length.toLocaleString("en-US");
    fly = makeFly(tex); spider = makeSpider(tex); bird = makeBird();
    scene.add(fly.root, spider.root, bird.root, bird.shadow, fly.contact, spider.contact);
    warmShaders();
  } else if (m.type === "frame") {
    frame = m;
    interp.push(m, performance.now());
    perf.onMessage(parseMs, m);
    if (m.telemetry) console.log("[telemetry] server summary saved to", m.telemetry.path, m.telemetry);
  }
};

// ---- controls ----------------------------------------------------------------------------
const $ = (id) => document.getElementById(id);
$("b-play").onclick = () => send({ cmd: "toggle" });
$("b-live").onclick = () => send({ cmd: "live" });
$("b-back").onclick = () => send({ cmd: "back", ms: 2000 });
$("b-gfprev").onclick = () => send({ cmd: "gf_prev" });
$("b-gfnext").onclick = () => send({ cmd: "gf_next" });
$("b-attack").onclick = () => send({ cmd: "attack" });
$("b-swoop").onclick = () => send({ cmd: "swoop" });
$("b-resume").onclick = () => send({ cmd: "resume" });
$("s-dive").oninput = (e) => send({ cmd: "dive_rv", value: +e.target.value });
for (const cb of document.querySelectorAll("[data-sil]")) cb.onchange = () => {
  const v = {}; for (const x of document.querySelectorAll("[data-sil]")) v[x.dataset.sil] = x.checked;
  send({ cmd: "silence", value: v });
};
$("c-bullet").onchange = (e) => send({ cmd: "auto_bullet", value: e.target.checked });
$("c-pip").onchange = (e) => { pip = e.target.checked; $("pip").style.display = pip ? "block" : "none"; };
$("b-details").onclick = () => { const d = $("details"), open = d.style.display === "none";
  d.style.display = open ? "block" : "none"; $("b-details").textContent = open ? "Hide details" : "Show details"; };
$("s-rv").oninput = (e) => { send({ cmd: "lunge_rv", value: +e.target.value }); };
$("s-tod").oninput = (e) => send({ cmd: "tod", value: +e.target.value });
$("s-clock").onchange = (e) => send({ cmd: "clock_rate", value: +e.target.value });
for (const b of document.querySelectorAll(".spd")) b.onclick = () => send({ cmd: "speed", value: +b.dataset.v });
for (const b of document.querySelectorAll(".cam")) b.onclick = () => setCam(b.dataset.v);
$("b-show").onclick = () => setShowcase(!document.body.classList.contains("showcase"));
function setShowcase(on) {
  document.body.classList.toggle("showcase", on);
  $("b-show").classList.toggle("on", on);
  $("b-show").textContent = on ? "Full HUD" : "Clean HUD";
}
let scrubbing = false;
$("timeline").addEventListener("pointerdown", (e) => { scrubbing = true; if (frame) send({ cmd: "seek", t: hud.timeAt(e, frame) }); });
window.addEventListener("pointermove", (e) => { if (scrubbing && frame) send({ cmd: "seek", t: hud.timeAt(e, frame) }); });
window.addEventListener("pointerup", () => { scrubbing = false; });
// a clicked checkbox gives the keyboard back, or the next Space would flip it instead of pausing
document.addEventListener("change", (e) => { if (e.target.type === "checkbox") e.target.blur(); });
window.addEventListener("keydown", (e) => {
  const el = e.target; // a focused control keeps only its own keys; the shortcuts still work
  if ((el.type === "range" && e.key.startsWith("Arrow")) || (el.type === "checkbox" && e.code === "Space")) return;
  if (e.code === "Space") { send({ cmd: "toggle" }); e.preventDefault(); }
  if (e.key === "a") send({ cmd: "attack" });
  if (e.key === "s") send({ cmd: "swoop" });
  if (e.key === "l") send({ cmd: "live" });
  if (e.key === "1") setCam("follow");
  if (e.key === "2") setCam("overview");
  if (e.key === "3") setCam("pov");
  if (e.key === "h") setShowcase(!document.body.classList.contains("showcase"));
  if (e.key === "ArrowLeft") send({ cmd: "back", ms: e.shiftKey ? 100 : 2000 });
});

function setCam(m) {
  camMode = m;
  controls.enabled = m !== "pov";
  document.body.classList.toggle("pov", m === "pov");
  if (m === "overview") {
    controls.target.set(0, 0, 0);
    camera.position.set(0, 210, 230);
  } else if (track.p) {
    snapFollow();
  }
}
// the follow camera straight to its place by the fly (first frame, respawn, back from POV)
function snapFollow() {
  const p = W(...track.p);
  controls.target.copy(p);
  camera.position.copy(p).add(CAM_OFFSET);
  lastFly.copy(p);
}

// ---- Gate 2.5: camera clear of the props ----------------------------------------------------
const camInside = (v, m) => arena && insideProp(arena, v.x, -v.z, v.y, m); // three.js -> world
function sightClear(a, b) {
  const q = new THREE.Vector3();
  for (let k = 1; k <= 10; k++) if (camInside(q.lerpVectors(a, b, k / 10), 0.8)) return false;
  return true;
}
// over-the-shoulder strike view: behind the fly (opposite the predator), turned or raised until
// neither the camera nor its line to the fly is inside a cap, a stem, a rock or a blade
const UP = new THREE.Vector3(0, 1, 0);
function shoulderView(fp, away) {
  for (const up of [CAM_UP, CAM_UP + 6]) {
    for (const da of [0, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6]) {
      const c = fp.clone().addScaledVector(away.clone().applyAxisAngle(UP, da), CAM_DIST);
      c.y += up;
      if (!camInside(c, 1.5) && sightClear(fp, c)) return c;
    }
  }
  return fp.clone().add(new THREE.Vector3(0, CAM_DIST + CAM_UP, 0)); // from straight above
}

// the striking predator (spider crouched or lunging, bird diving), for the framing
function strikeThreat(f, fp) {
  let p = null;
  if (f.spider.mode === "crouch" || f.spider.mode === "lunge") p = W(f.spider.p[0], f.spider.p[1], f.spider.p[2] + 3);
  else if (f.bird.mode === "dive") p = W(...f.bird.p);
  return p && p.distanceTo(fp) < 160 ? p : null;
}

// ---- Gate 2: close-call / escape / bullet-time feedback ---------------------------------------
// A subtle edge vignette: blue while auto bullet-time slows the world, a red pulse when the GF
// fires, an amber pulse on a close call (GF at 3 mV or more during a strike, no spike yet).
const fx = {
  bt: document.getElementById("fx-bt"), pulse: document.getElementById("fx-pulse"),
  lastMark: null, strike: false, closeShown: false,
  fire(kind) {
    const el = this.pulse;
    el.className = "";
    void el.offsetWidth; // restart the animation
    el.className = kind;
  },
  update(f, now) {
    this.bt.classList.toggle("on", f.mode === "live" && f.eff_speed < f.speed - 1e-6);
    const marks = f.gf_marks, last = marks.length ? marks[marks.length - 1] : -Infinity;
    if (this.lastMark !== null && last > this.lastMark && f.mode === "live") this.fire("gf");
    this.lastMark = last; // null until the first frame: no pulse for spikes already on the page
    const striking = ["crouch", "lunge"].includes(f.spider.mode) || f.bird.mode === "dive";
    if (striking && !this.strike) this.closeShown = false;
    this.strike = striking;
    const v = f.trace.r.length ? Math.max(f.trace.r[f.trace.r.length - 1], f.trace.l[f.trace.l.length - 1]) : 0;
    const recentGf = f.t - last < 400;
    if (striking && !this.closeShown && v >= 3 && !recentGf && f.mode === "live") {
      this.closeShown = true;
      this.fire("close");
    }
  },
};

// ---- render loop -------------------------------------------------------------------------
let lastWall = performance.now(), lastTod = -1;
function fmtTod(t) { const h = Math.floor(t * 24), mm = Math.floor((t * 24 - h) * 60); return `${String(h).padStart(2, "0")}:${String(mm).padStart(2, "0")}`; }

let renderMs = 0, hudMs = 0;
function animate(now) {
  requestAnimationFrame(animate);
  perf.frameStart();
  const frameMs = now - lastWall;
  const dtWall = Math.min(0.1, (now - lastWall) / 1000);
  lastWall = now;
  let shown = frame;
  if (frame && world) {
    const f = interp.sample(now) ?? frame; // drawn: blended between the last two frames
    shown = f;
    const fp = W(...f.fly.p), sp = W(...f.spider.p);
    fly.root.position.copy(fp);
    fly.root.rotation.set(0, f.fly.yaw, 0);
    fly.body.rotation.set(-(f.fly.roll || 0), 0, -f.fly.pitch, "YXZ");
    if (f.fly.wing > 0.5) fly.root.position.y += 0.18 * Math.sin(now * 0.025); // hover bob
    poseFly(fly, f.fly, f.t);
    const snap = track.update(f); // false while the fly is carried off (not drawn)
    const flyDrawn = track.shown && camMode !== "pov"; // POV: nothing of the fly in front of its own eye
    fly.root.visible = flyDrawn;
    fly.contact.visible = flyDrawn;
    spider.root.position.copy(sp);
    spider.root.rotation.set(0, f.spider.yaw, 0);
    poseSpider(spider, f.spider);
    const bp = W(...f.bird.p);
    bird.root.position.copy(bp);
    bird.root.rotation.set(0, f.bird.yaw, 0);
    bird.shadow.position.set(bp.x, 0.08, bp.z);
    const near = camMode !== "overview" && track.p; // shadows centred on the drawn fly, never the void
    const light = setTimeOfDay(env, world, f.tod, near ? W(...track.p) : new THREE.Vector3(), near ? 110 : 170);
    renderer.toneMappingExposure = light.exposure;
    // contact shadows under the walkers, fading as they leave the ground
    const gy = rimHeight(Math.hypot(fp.x, fp.z)) + 0.07;
    fly.contact.position.set(fp.x, gy, fp.z);
    fly.contact.rotation.y = f.fly.yaw;
    fly.contact.material.opacity = 0.6 * Math.max(0, 1 - f.fly.p[2] / 6);
    spider.contact.position.set(sp.x, rimHeight(Math.hypot(sp.x, sp.z)) + 0.07, sp.z);
    spider.contact.rotation.y = f.spider.yaw;
    spider.contact.material.opacity = 0.5 * Math.max(0, 1 - f.spider.p[2] / 10);
    spider.eyeMat.emissiveIntensity = 0.3 + 2.5 * light.night;
    poseBird(bird, f.bird, light.night);
    animateWorld(world, now, light.night);
    if (!camReady) { setCam(camMode); camReady = true; }
    if (camMode === "follow" && snap) snapFollow();
    else if (camMode === "follow" && track.shown) {
      camera.position.add(fp.clone().sub(lastFly)); // moves < 40 mm per frame (FlyTrack snaps beyond)
      const thr = strikeThreat(f, fp);
      lookAt.copy(fp);
      if (thr && now - userCamAt > 1500) {
        const away = fp.clone().sub(thr).setY(0);
        if (away.lengthSq() > 1e-6) {
          away.normalize();
          camera.position.lerp(shoulderView(fp, away), 1 - Math.exp(-3 * dtWall));
        }
        const toThr = thr.clone().sub(fp);
        lookAt.addScaledVector(toThr, Math.min(0.3, 4 / Math.max(toThr.length(), 1e-6)));
      }
      controls.target.copy(lookAt);
      lastFly.copy(fp);
    }
    fx.update(f, now);
    // fly-eye camera (held on the last drawn pose while the fly is carried off)
    if (track.shown) Object.assign(pov, { p: f.fly.p, yaw: f.fly.yaw, pitch: f.fly.pitch || 0, roll: f.fly.roll || 0 });
    const q = pov.p, cy = Math.cos(pov.yaw), sy = Math.sin(pov.yaw);
    if (q) {
      eyeCam.position.copy(W(q[0] + 0.83 * cy, q[1] + 0.83 * sy, q[2] + 1.1));
      eyeCam.lookAt(W(q[0] + 10 * cy, q[1] + 10 * sy, q[2] + 1.6));
    }
    if (camMode === "pov" && q) {
      // three.js cameras look down -Z: yaw - 90 deg points it along the fly's heading (see W)
      povCam.position.copy(eyeCam.position);
      povCam.rotation.set(0.05 - POV_STAB * pov.pitch, pov.yaw - Math.PI / 2, POV_STAB * pov.roll, "YXZ");
      povTheta(f);
    }
    cascadeBadge(f, now);
    const tHud = performance.now();
    hud.update(f, dtWall);
    hud.drawTimeline(f);
    status(f);
    hudMs = performance.now() - tHud;
    if (Math.abs(f.tod - lastTod) > 0.002 && document.activeElement !== $("s-tod")) { $("s-tod").value = f.tod; lastTod = f.tod; }
    $("v-tod").textContent = fmtTod(f.tod);
    $("v-rv").textContent = `${f.lunge_rv} ms (${(8 / f.lunge_rv).toFixed(2)} m/s)`;
    $("v-dive").textContent = `${f.dive_rv} ms (${(14 / f.dive_rv).toFixed(2)} m/s)`;
  }
  controls.update();
  // the orbit stays over the open clearing (target inside it, camera over it or its rim)
  const tr = Math.hypot(controls.target.x, controls.target.z);
  if (tr > TARGET_R_MAX) { controls.target.x *= TARGET_R_MAX / tr; controls.target.z *= TARGET_R_MAX / tr; }
  const cr = Math.hypot(camera.position.x, camera.position.z);
  if (cr > CAM_R_MAX) { camera.position.x *= CAM_R_MAX / cr; camera.position.z *= CAM_R_MAX / cr; }
  // hard floor: the camera never dips under the ground, the rim or a low perch's top
  const floor = Math.max(1.5, rimHeight(Math.min(cr, CAM_R_MAX)) + 2)
    + (track.p && camMode === "follow" ? Math.max(0, track.p[2] - 2) : 0); // the drawn fly, not the void
  if (camera.position.y < floor) camera.position.y = floor;
  for (let k = 0; k < 40 && camInside(camera.position, 0.8); k++) camera.position.y += 0.5; // out of a prop
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setScissorTest(false);
  renderer.setViewport(0, 0, w, h);
  const tRender = performance.now();
  renderer.render(scene, camMode === "pov" && pov.p ? povCam : camera);
  if (pip && frame && camMode !== "pov") { // POV: the main view already is the fly's eye
    const r = $("pip").getBoundingClientRect();
    renderer.setScissorTest(true);
    renderer.setScissor(r.left, h - r.bottom, r.width, r.height);
    renderer.setViewport(r.left, h - r.bottom, r.width, r.height);
    fly.root.visible = false;
    renderer.render(scene, eyeCam);
    fly.root.visible = track.shown;
    renderer.setScissorTest(false);
  }
  renderMs = performance.now() - tRender;
  perf.frameEnd(frameMs, renderMs, hudMs, shown);
}
// ---- Gate 4: POV theta readout and the firing-cascade badge ------------------------------------
let lastPovTxt = "", lastBadge = "";
function povTheta(f) {
  const bird = f.threat === "bird", seen = f.view === "visible" && f.theta > 0.5;
  const who = bird ? (f.bird.mode === "dive" ? "Diving bird" : "Bird") : "Spider";
  // bearing of the threat from the fly's heading (deg, + = left): the eye sees +-150 deg, this
  // view only +-70, so the readout names a threat outside it
  const tp = bird ? f.bird.p : f.spider.p;
  const az = THREE.MathUtils.radToDeg(wrapPi(Math.atan2(tp[1] - pov.p[1], tp[0] - pov.p[0]) - pov.yaw));
  const off = seen && Math.abs(az) > POV_HFOV / 2 ? (az > 0 ? "left" : "right") : "";
  const txt = seen
    ? `<b>${who}</b> on the eye &theta; <b class="mono">${f.theta.toFixed(1)}&deg;</b>`
      + (off ? ` <span class="off">${Math.abs(az).toFixed(0)}&deg; to the ${off}, outside this view</span>` : "")
      + ` <span class="dim">&middot; LC4 ${f.lc4.toFixed(0)} Hz &middot; LPLC2 ${f.lplc2.toFixed(0)} Hz</span>`
    : "";
  if (txt !== lastPovTxt) {
    $("pov-theta").innerHTML = txt;
    $("pov-theta").classList.toggle("on", !!txt);
    lastPovTxt = txt;
  }
}
function cascadeBadge(f, now) {
  cascade.update(f, now);
  const b = cascade.badge(now, hud.thr);
  const key = b ? b.cls + b.html : "";
  if (key === lastBadge) return;
  const el = $("cascade");
  if (b) { el.innerHTML = b.html; el.className = `on ${b.cls}`; } else el.className = "";
  lastBadge = key;
}

// Compile every shader program now, not when an object first shows up: a first draw of the bird
// (hidden while away) cost a 138 ms render and a multi-second stall in Chrome (Gate 1, fix F).
// compile() skips invisible objects, so show everything, draw one frame (which also builds the
// shadow-depth programs), then restore visibility and culling.
function warmShaders() {
  const shown = [], culled = [];
  scene.traverse((o) => {
    if (!o.visible) { o.visible = true; shown.push(o); }
    if (o.frustumCulled) { o.frustumCulled = false; culled.push(o); }
  });
  renderer.compile(scene, camera);
  renderer.render(scene, camera);
  for (const o of shown) o.visible = false;
  for (const o of culled) o.frustumCulled = true;
}

requestAnimationFrame(animate);
perf.btn.onclick = () => { const s = perf.summary(); console.log("[telemetry] client", JSON.stringify(s)); send({ cmd: "telemetry", client: s }); };

const ICON = (id) => `<svg class="inline-ico"><use href="#${id}"/></svg>`;
let lastPaused = null;

function status(f) {
  const day = -Math.cos(2 * Math.PI * f.tod) > -0.05;
  $("clock").innerHTML = `${ICON(day ? "i-sun" : "i-moon")}${day ? "Day" : "Night"} &middot; ${fmtTod(f.tod)}`;
  const live = f.mode === "live";
  const sp = f.mode === "replay" ? `Replay at ${f.speed}&times;${f.paused ? " (paused)" : ""}` : f.mode === "paused" ? "Paused"
    : `Live ${f.eff_speed < f.speed - 1e-6 ? `<span class="flash">bullet-time ${f.eff_speed.toFixed(2)}&times;</span>` : `${f.speed}&times;`}`;
  $("modeline").innerHTML = `t = ${(f.t / 1000).toFixed(3)} s &middot; ${sp} &middot; achieved ${f.rtf}&times;`;
  const fl = $("fly-label");
  fl.textContent = f.fly.label;
  fl.classList.toggle("brain", f.fly.label.startsWith("GF"));
  fl.classList.toggle("vigil", f.fly.mode === "alert" || f.fly.mode === "evade");
  fl.title = f.fly.label.startsWith("GF") ? "Triggered by the real connectome: Giant Fiber -> jump legs / wing muscles"
    : f.fly.mode === "alert" || f.fly.mode === "evade" ? "Vigilance: scripted reaction to a visible threat, NOT the Giant Fiber"
    : "Scripted behaviour (not the brain)";
  $("bird-label").textContent = f.bird.label;
  $("b-resume").style.display = f.can_resume ? "inline-flex" : "none";
  for (const x of document.querySelectorAll("[data-sil]")) if (document.activeElement !== x) x.checked = f.silenced.includes(x.dataset.sil);
  $("spider-label").textContent = f.spider.label;
  $("stats").innerHTML = `escape triggers (GF) ${f.stats.gf_spikes} &middot; escapes ${f.stats.escapes} &middot; caught ${f.stats.caught} &middot; attacks ${f.stats.attacks} &middot; swoops ${f.stats.swoops || 0}`;
  $("events").innerHTML = f.events.slice(-3).map(([t, e]) => `${(t / 1000).toFixed(3)} s &nbsp;${e}`).join("<br>");
  if (f.paused !== lastPaused) {
    $("b-play").innerHTML = `<svg><use href="#${f.paused ? "i-play" : "i-pause"}"/></svg>`;
    lastPaused = f.paused;
  }
  $("b-live").classList.toggle("on", live);
  for (const b of document.querySelectorAll(".spd")) b.classList.toggle("on", +b.dataset.v === f.speed);
  for (const b of document.querySelectorAll(".cam")) b.classList.toggle("on", b.dataset.v === camMode);
  $("c-bullet").checked = f.auto_bullet;
  const [cls, msg] = hud.statusLine(f);
  const bs = $("brain-status");
  bs.className = `bstatus ${cls}`;
  bs.textContent = msg;
  const why = f.view === "visible" ? "" : f.view === "blind" ? " (rear blind spot)" : f.view === "occluded" ? " (out of sight)" : "";
  $("rates").innerHTML = `&theta; ${f.theta.toFixed(1)}&deg;${why} &middot; LC4 ${f.lc4.toFixed(1)} Hz &middot; LPLC2 ${f.lplc2.toFixed(1)} Hz`;
}
setCam("follow");
