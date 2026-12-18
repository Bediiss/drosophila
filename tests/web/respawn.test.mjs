// node tests/web/respawn.test.mjs <frames.json>  (written by tests/world/test_web_interp.py)
// Replays server frames of a catch and the respawn after it through the page's own Interp and
// FlyTrack at 60 Hz render times, with the follow camera's rules, and counts void frames:
//   - the fly drawn high up (> 100 mm) and not in the talons of a drawn bird, or
//   - the follow camera left behind (> 40 mm from the fly it follows: lag after a teleport).
// The old rules (fly always drawn, camera floor from the server's fly height, camera follows only
// moves < 50 mm) must show void frames on the same data, or the test proves nothing.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Interp } from "../../web/interp.js";
import { FlyTrack } from "../../web/view.js";

const OFF = [6, -7.8, 4.2]; // CAM_OFFSET in world mm (three.js (6, 4.2, 7.8) through W)
const BIRD_R = 8, VOID_Z = 100, LAG_MM = 40;
const d3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

function voidFrames(frames, rules) {
  const it = new Interp(), track = new FlyTrack();
  let cam = null, last = null, bad = 0, k = 0;
  const dt = 1000 / 60;
  for (let i = 0; i < frames.length; i++) {
    it.push(frames[i], i * dt);
    for (const now of [i * dt + 1, i * dt + dt / 2]) {
      const f = it.sample(now);
      let drawn, follow, snap;
      if (rules === "new") {
        snap = track.update(f);
        drawn = track.shown;
        follow = track.p;
      } else {
        drawn = true;
        follow = f.fly.p;
        snap = !last;
      }
      if (snap) cam = follow.map((v, j) => v + OFF[j]);
      else if (rules === "new" ? drawn : d3(follow, last) < 50) cam = cam.map((v, j) => v + follow[j] - last[j]);
      if (rules === "new" ? drawn || snap : true) last = follow;
      const floorZ = (rules === "new" ? track.p : f.fly.p)[2] - 2;
      cam[2] = Math.max(cam[2], floorZ);
      const p = f.fly.p;
      const held = f.bird.mode !== "away" && d3(p, f.bird.p) < 2 * BIRD_R;
      const flyVoid = drawn && p[2] > VOID_Z && !held;
      const camLag = drawn && d3(cam, follow) > LAG_MM;
      if (flyVoid || camLag) bad++;
      k++;
    }
  }
  return { bad, renders: k };
}

const runs = JSON.parse(readFileSync(process.argv[2], "utf8"));
for (const [kind, frames] of Object.entries(runs)) {
  assert.ok(frames.some((f) => f.fly.mode === "caught"), `${kind}: has a catch`);
  assert.notEqual(frames.at(-1).fly.mode, "caught", `${kind}: ends after the respawn`);
  const now = voidFrames(frames, "new"), old = voidFrames(frames, "old");
  assert.ok(old.bad > 0, `${kind}: the old rules show void frames (${old.bad}), so the check can fail`);
  assert.equal(now.bad, 0, `${kind}: ${now.bad} void frames of ${now.renders}`);
  console.log(`${kind}: 0 void frames of ${now.renders} renders (old rules: ${old.bad})`);
}
console.log("respawn tests passed");
