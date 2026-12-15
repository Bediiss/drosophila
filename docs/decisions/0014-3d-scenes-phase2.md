# ADR 0014: 3D phase 2 scenes: perch, slope, ceiling, rolling sphere

Date: 2026-12-15. Status: accepted (owner's phase-2 instructions; brain frozen, body/arena only).

## Context

The owner asked for three scenes and asked that each be matched to its own sphere geometry:

- the head-on sphere on an elevated perch;
- a rolling sphere (centre at z = r) on the flat floor;
- a 30° slope as an adhesion stress test;
- a colliding overhead obstacle.

## Decision

- **Colliding boxes.** FlyGym creates explicit contact pairs between every fly geom and each of
  the world's ground geoms. Boxes are therefore added to the world's ground geoms *before* the
  fly is attached (`ArenaConfig.add_surfaces`), and they get the ground's contact parameters.
  Each box has a role:
  - "substrate" (floor, perch, slope): stood on and landed on;
  - "obstacle" (ceiling).
- **Liftoff and landing with surfaces.** FlyGym's leg contact sensors exist only with a single
  ground geom. With surfaces, "on the substrate" means any active contact with a substrate geom.
  Obstacle contacts are recorded separately, as the first contact time, so hitting the ceiling
  isn't mistaken for landing. Flat runs keep the sensors (the calibration trial is unchanged:
  5.09 ms, 427.638 mm/s).
- **Perch:** 12 mm high, a narrow ledge (x in [−3, 2] mm, y in [−4, 4] mm), so a backward hop
  leaves it. The head-on r = 5 mm sphere aimed at the eye (13.2 mm up) stays above the floor.
- **Slope:** 30°, with the fly facing downhill (nose 30° down; spawn pose rotated with the
  surface). Ahead of the fly the surface falls away, so a level head-on sphere clears it until
  it is within a few mm of the fly. Facing uphill, the sphere would run through the rising slope
  for its whole approach.
- **Ceiling:** the perch plus a translucent slab whose underside is 6.5 mm above the perch top
  (about 4.7 mm above the fly's back). It spans x in [−15, 4] and y in [−8, 8] mm, over the ledge
  and the jump path. The r = 5 mm sphere passes under it (sphere top 18.2 mm, slab underside
  18.5 mm).
- **Rolling sphere:** flat floor, sphere centre at z = r, aimed at (eye x, eye y, r). θ is still
  the exact projection from the live eye, so the fly sees it partly from above. Its brain input
  differs from the eye-aimed sphere's, so its brains aren't paired with phase 1.
- **Clips:** physics stays continuous from t = 0. Videos are trimmed to start 50 ms before the
  loom onset, and two cameras are shown side by side (3/4 side + top-down; side + 3/4 for the
  ceiling).

## Consequences

- **The kinematic sphere enters the substrate near contact.** A sphere larger than the eye's
  height above a surface must pass through the surface in front of the fly. On the perch and
  slope this happens only within a few mm of the fly.
- **The extra contact pairs slow the physics:** RTF 0.4–0.8 with boxes, against about 1.2 flat.
