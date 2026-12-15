# ADR 0013: 3D arena, phase 1: adhesion, continuous physics, a visible sphere, exact contact

Date: 2026-12-15. Status: accepted (owner's 3D phase-1 instructions; brain frozen).

## Context

The owner asked for 3D environment simulations on top of the closed loop of M4 (ADR 0012):

- continuous physics from t = 0 (no joining the body at the motor onset), so the standing creep
  had to go;
- a visible 3D threat with exact geometric contact, no artificial collision wall;
- frontal and dorsal-frontal approaches only, inside binocular overlap, so the frozen bilateral
  encoder stays valid.

`load_baseline()`, `lif.py` and M2/M3 stay frozen.

## Decision

- **Tarsal adhesion:**
  - FlyGym 2.1.1 `add_leg_adhesion`, gain **10 µN per leg**: the middle of the 5–20 plateau
    with ~0 drift (step 1A sweep). At 40 and above, drift returns (110 µm at 40, 610 µm at 100).
  - All six legs adhere while standing and are released at the TTM muscle onset.
  - Off by default, so M4 steps 1–3 are unchanged.
- **Continuous closed loop from t = 0:**
  - The body is simulated from the start of the brain run.
  - The brain is advanced in 50-step chunks. This is exact: rates depend only on θ at least
    9 ms old, and motor onsets come ≥ 0.71 ms after their spike. Tested equal to per-step
    stepping.
- **The threat:**
  - A sphere of radius r, kinematic: a mocap body, no collisions, passes through the ground.
  - It is aimed at the standing eye, at elevation 0°, 30° or 60° in the fly's sagittal plane,
    at speed v = r/(r/v).
  - It appears at 10° from the standing eye at the loom onset (400 ms).
- **What the encoder sees: the exact sphere projection.** θ = 2 arcsin(r/D), with D the
  live-eye-to-centre distance; 180° once the eye is inside the sphere. It is capped at 90° in
  the causal encoder (ADR 0012).
  - From the standing eye this gives 90° at τ = √2 r/v and surface contact at τ = r/v (τ = time
    until the centre reaches the eye).
  - ADR 0011's disc law, 2 arctan(r/v / τ), agrees within 1% below 25° but is not used here, so
    rendering and encoder match.
- **Contact and escape:**
  - Contact is the signed distance between the sphere and every geom of the fly (MuJoCo
    `mj_geomDistance`), every 0.1 ms while the sphere is within r + 4 mm of the centre of mass.
  - Escape = no contact.
  - A trial stops 20 ms after contact, or once the fly is provably clear: the sphere farther
    than r + 4 mm and receding, while the fly is grounded or flying straight under the DLM force
    (linear relative motion, so the distance only grows).
  - Anything else runs to a cap (the sphere centre r + 15 mm past the aim point), followed by a
    linear extrapolation check ("unresolved"; 0 of 384 in the phase-1 run).
- **Paired seeds:** trial seeds depend on (r/v, trial) only. From the standing eye, θ(t) depends
  only on r/v, so cells with the same r/v share their brain until the fly moves. Size and
  elevation effects are therefore purely geometric.
- **Cameras:** world-fixed 3/4 side views: `cam34` for level approaches, `cam34_high` for dives.
  `body/arena.py` builds them, and phase 2 adds obstacles, slopes and cameras through the same
  `ArenaConfig`.
- **Body weight** (the DLM force unit) is the fly's own subtree mass. MuJoCo gives a mocap body
  about 1 µg; summing the world's mass had raised the DLM force by 0.1%. With the fix, the
  sphere leaves the physics bit-identical (tested). The plain model's value is unchanged.

## Consequences

- **The sphere is a harder stimulus than the disc at the same r/v:** surface contact comes only
  0.41 r/v after θ = 90°, while the disc's front reaches the eye r/v after its 90° point.
- **A head-on sphere larger than the eye height (1.16 mm) is mostly below the floor** in a level
  approach. That is geometrically correct for a kinematic threat but looks like a dome. A
  ground-skimming variant (centre at height r) is a different stimulus, left for phase 2.
- **The encoder still drives every LC4/LPLC2 cell with one rate**, valid only while the threat
  stays frontal or dorsal-frontal.
