// node tests/web/cascade.test.mjs  (no dependencies)
import assert from "node:assert/strict";
import { Cascade, SHOW_MS } from "../../web/cascade.js";

const fr = (t, events, silenced = [], mode = "live") => ({ t, mode, events, silenced });

// a launch: GF (both sides), then TTMn and DLMn, with the real delays from the event log
let c = new Cascade();
c.update(fr(100, [[95.0, "GF spike"], [95.3, "GF spike"]]), 0);
let b = c.badge(10, 4);
assert.equal(b.cls, "fire");
assert.match(b.html, /GF<\/b> fired <span class="ms">\(4\.0 mV\)/);
assert.match(b.html, /class="pending"><b>TTMn/); // not yet
c.update(fr(110, [[95.0, "GF spike"], [95.3, "GF spike"], [95.8, "TTMn -> jump"], [101.4, "DLMn -> wings"]]), 20);
b = c.badge(30, 4);
assert.match(b.html, /TTMn<\/b> jump <span class="ms">\(\+0\.8 ms\)/);
assert.match(b.html, /DLMn<\/b> wings <span class="ms">\(\+6\.4 ms\)/);
assert.equal(c.badge(20 + SHOW_MS + 1, 4), null, "fades after SHOW_MS");

// a GF spike that drives no jump says so once the motor neurons are late (20 ms of world time)
c = new Cascade();
c.update(fr(100, [[95.0, "GF spike"]]), 0);
assert.match(c.badge(1, 4).html, /class="pending"><b>TTMn/);
c.update(fr(116, [[95.0, "GF spike"]]), 1);
assert.match(c.badge(2, 4).html, /TTMn<\/b> did not fire/);
assert.doesNotMatch(c.badge(2, 4).html, /DLMn/);
c = new Cascade();
c.update(fr(130, [[95.0, "GF spike"], [95.8, "TTMn -> jump"]]), 0);
assert.match(c.badge(1, 4).html, /\+0\.8 ms.*DLMn<\/b> did not fire/);

// re-sent events are not read twice; a later spike starts a new launch
c.update(fr(500, [[95.8, "TTMn -> jump"], [480.0, "GF spike"]]), 40);
assert.equal(c.cur.gf, 480.0);
assert.equal(c.cur.ttm, null);

// GF silenced: its spike reaches no motor neuron, and a catch says so plainly
c = new Cascade();
c.update(fr(100, [[90, "GF spike"]], ["GF"]), 0);
assert.match(c.badge(1, 4).html, /output SILENCED/);
c.update(fr(300, [[90, "GF spike"], [300, "caught by the bird"]], ["GF"]), 5);
b = c.badge(6, 4);
assert.equal(b.cls, "silenced");
assert.match(b.html, /GF SILENCED &mdash; NO ESCAPE TRIGGER/);
assert.match(b.html, /caught by the bird/);
// a catch without silencing shows nothing new
c = new Cascade();
c.update(fr(300, [[300, "caught by the spider"]]), 0);
assert.equal(c.badge(1, 4), null);

// replay frames are ignored; after a resume (time goes back) new events are read again
c = new Cascade();
c.update(fr(5000, [[4990, "GF spike"]]), 0);
c.update(fr(3000, [[2995, "GF spike"]], [], "replay"), 1);
assert.equal(c.cur.gf, 4990);
c.update(fr(3000, [[2900, "GF spike"]]), 2); // resumed at 3000: the old badge goes, 2900 is history
assert.equal(c.cur, null);
c.update(fr(3020, [[3010, "GF spike"]]), 3);
assert.equal(c.cur.gf, 3010);

// the drawn time lags the event log by a few ms (frame blending): the launch is still shown
c = new Cascade();
const log = [[95.0, "GF spike"], [95.1, "TTMn -> jump"], [97.4, "DLMn -> wings"]];
for (let t = 90; t < 110; t += 0.8) c.update(fr(t - 3, log.filter(([te]) => te <= t)), 0);
assert.match(c.badge(1, 4).html, /jump <span class="ms">\(\+0\.1 ms\).*wings <span class="ms">\(\+2\.4 ms\)/);
console.log("cascade tests passed");
