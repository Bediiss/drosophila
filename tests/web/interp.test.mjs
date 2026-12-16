// node tests/web/interp.test.mjs  (no dependencies)
import assert from "node:assert/strict";
import { Interp, wrapPi } from "../../web/interp.js";

const fr = (t, x, yaw = 0, mode = "live", extra = {}) => ({
  t, mode,
  fly: { p: [x, 0, 0], yaw, pitch: 0, roll: 0 },
  spider: { p: [50, 0, 0], yaw: 0 },
  bird: { p: [0, 0, 150], yaw: 0, pitch: 0, roll: 0 },
  ...extra,
});

// wrapping
assert.ok(Math.abs(wrapPi(3 * Math.PI) - -Math.PI) < 1e-12);
assert.ok(Math.abs(wrapPi(0.5) - 0.5) < 1e-12);

// blends halfway between frames
let it = new Interp();
it.push(fr(0, 0), 0);
it.push(fr(16.7, 1), 1000 / 60);
let s = it.sample(1000 / 60 + 1000 / 120);
assert.ok(Math.abs(s.fly.p[0] - 0.5) < 1e-6, `mid blend ${s.fly.p[0]}`);
assert.equal(it.sample(1000).fly.p[0], 1); // settles on the latest frame

// shortest arc across the +-pi seam: 3.1 -> -3.1 passes through pi, not through 0
it = new Interp();
it.push(fr(0, 0, 3.1), 0);
it.push(fr(16.7, 0, -3.1), 1000 / 60);
s = it.sample(1000 / 60 + 1000 / 120);
assert.ok(Math.abs(Math.abs(wrapPi(s.fly.yaw)) - Math.PI) < 0.01, `yaw ${s.fly.yaw}`);

// snaps: mode change, time going back, time jump, respawn (only that creature)
for (const [a, b, why] of [
  [fr(0, 0), fr(16.7, 1, 0, "replay"), "mode"],
  [fr(5000, 0), fr(3000, 1), "resume / rewind"],
  [fr(0, 0), fr(400, 1), "scrub jump"],
]) {
  it = new Interp();
  it.push(a, 0);
  it.push(b, 16.7);
  assert.equal(it.sample(20).fly.p[0], 1, why);
}
it = new Interp();
it.push(fr(0, 0), 0);
const respawn = fr(16.7, 90); // fly jumped 90 mm
respawn.spider.p = [52, 0, 0];
it.push(respawn, 16.7);
s = it.sample(16.7 + 8.35);
assert.equal(s.fly.p[0], 90, "respawn snaps");
assert.ok(s.spider.p[0] > 50 && s.spider.p[0] < 52, "others still blend");

// uneven arrival: a frame arriving mid-blend starts from what is on screen (no backwards jump)
it = new Interp();
it.push(fr(0, 0), 0);
it.push(fr(16.7, 10), 16.7);
const before = it.sample(25).fly.p[0];
it.push(fr(33.3, 20), 25);
assert.ok(Math.abs(it.sample(25).fly.p[0] - before) < 1e-9, "continuous at arrival");
console.log("interp tests passed");
