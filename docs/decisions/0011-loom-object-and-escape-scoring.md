# ADR 0011: A physical looming object, and how an escape is scored

Date: 2026-12-15. Status: accepted (owner, M4 step 2; reused in step 3's closed loop).

## Context

M2/M3 looms are defined only by r/v (object half-size ÷ approach speed). Deciding whether the
fly got out of the way needs a physical object.

## Decision

- **The object:** a disc of radius **r = 5 mm** (assumed) approaches head-on along the fly's long
  axis (+x is the fly's forward direction), centred at the fly's standing head height, at speed
  v = r / (r/v). Its front reaches the fly's initial head position at the projected collision
  time. It sweeps a horizontal cylinder of radius r around that axis. r = 2.5 and 10 mm are
  scored as sensitivity checks on the same trajectories. `configs/m4_suite.yaml`.
- **Contact** is when the object's front passes the fly's **centre of mass** along the axis. A
  fly that jumps towards the object meets it sooner; one that jumps away, later. **Clearance** is
  the centre of mass's radial distance from the axis at contact, minus r.
- **Escape** = takeoff before contact, and clearance ≥ 0.5 mm (thorax half-width).
- **If the simulated window ends before contact,** the centre of mass is extrapolated:
  - at rest if the fly is grounded;
  - in a straight line if the DLM force (1 body weight, net force 0) is still on;
  - ballistically otherwise, until it reaches the ground.

  If the object never reaches it within 5 s, the fly has out-run it, which counts as an escape.
  Without this, flies that out-flew slow objects were wrongly scored as failures (found and fixed
  in step 2).
- **Physics window:** from 5 ms before the first motor spike to max(100 ms after it, collision +
  30 ms).

## Consequences

- **The 5 mm radius is an assumption,** and escape rates depend on it (sensitivity table in the
  M4 report). P(takeoff) doesn't.
- **The geometry ignores the fly's own size,** apart from the 0.5 mm margin, and any lateral
  extent of the object beyond a disc.
- **The closed loop (M4 step 3) uses this same object,** so its angular size seen from the fly's
  head drives the encoder.
