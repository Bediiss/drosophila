// What the cameras follow (Gate 4). Pure logic, no three.js, so tests/web can run it in Node.
//
// Respawn-in-the-void bug: once a bird has climbed away with the fly ("carry" -> "away"), the
// server parks the hidden bird at (0, 0, 400) mm and the caught fly stays in its talons until it
// respawns 2.5 s after the catch, so the fly was drawn ~1.7 s floating 394 mm above the arena, and
// the follow camera, whose floor rises with the fly's height, was dragged up after it. After a
// respawn the fly teleports >40 mm, more than the camera would follow, so the camera stayed
// where it was. Now: a fly carried off is not drawn and the cameras hold still; when the fly
// reappears or jumps (respawn), the cameras snap to it instead of lagging behind.
import { JUMP_MM } from "./interp.js";

export const carriedOff = (f) => f.fly.mode === "caught" && f.bird.mode === "away";
export const flyShown = (f) => !carriedOff(f);

export class FlyTrack {
  constructor() {
    this.p = null; // world mm of the fly the cameras follow (held while it is not drawn)
    this.shown = false;
  }

  // -> true when the cameras must snap to the fly (first frame, reappearance, teleport)
  update(f) {
    const shown = flyShown(f);
    let snap = false;
    if (shown) {
      const q = f.fly.p;
      snap = !this.p || !this.shown || Math.hypot(q[0] - this.p[0], q[1] - this.p[1], q[2] - this.p[2]) > JUMP_MM;
      this.p = [q[0], q[1], q[2]];
    }
    this.shown = shown;
    return snap;
  }
}
