# 3D phase 1: flat-arena predator approaches

Date: 2026-12-15. ADR 0013, assumption G16. Brain frozen: `load_baseline()`, `lif.py` and M2/M3
are untouched. The causal encoder and coupled mapping are as in ADR 0010 and 0012.

- Run: `data/runs/3d/phase1_20261215` (git `772a903`, clean tree), 384 trials in **311 s on 8
  workers**.
- Reproduce: `uv run python scripts/threat3d_run.py configs/threat3d_phase1.yaml --workers 8`
  (add `--smoke` for 1 trial per cell, about 30 s).
- Figure: `figures/3d/escape_envelope.png`. Clips: `media/3d/`.

## Step 1A: continuous physics from t = 0 (the gate)

**Adhesion** (FlyGym 2.1.1 `add_leg_adhesion`, all legs, released at the TTM muscle onset).
Standing for 2.2 s (an r/v 140 loom), then a synthetic bilateral jump:

| gain (µN per leg) | max head drift, 2.2 s | TTM → liftoff | takeoff speed | physics RTF |
|---|---|---|---|---|
| 0 (M4) | 936 µm | 5.09 ms | 427.6 mm/s | 1.03 |
| 1 | 56 µm | 4.89 ms | 417.3 mm/s | 1.13 |
| 5 | 0.0 µm | 4.89 ms | 416.1 mm/s | 1.34 |
| **10 (chosen)** | **0.0 µm** | **4.99 ms** | **418.9 mm/s** | about 1.2 |
| 20 | 0.3 µm | 4.99 ms | 418.7 mm/s | 1.20 |
| 40 | 110 µm | 4.89 ms | 417.9 mm/s | n/a |
| 100 | 610 µm | 5.09 ms | 421.3 mm/s | n/a |

- **The gate holds:**
  - drift < 0.05 mm;
  - TTM → liftoff within ±0.2 ms of 5.09 ms (liftoff is detected in 0.1 ms steps);
  - takeoff speed about 418 mm/s;
  - physics is no slower with adhesion.
- **The jump no longer depends on how long the fly stood:** after 100, 540 or 1,790 ms it is
  4.89 ms / 418.1 mm/s / 65.4° every time. Without adhesion it drifted to 422.8 mm/s.
- **In the full run** (384 trials): standing drift max 0.06 µm; TTM → liftoff 4.99 ms in every
  takeoff; speed 417–426 mm/s (median 421).
- **Cost of the whole loop** (brain + body + contact checks, one thread): RTF about 0.3–0.4,
  6.2 worker-seconds per trial.

**The visible sphere** (ADR 0013):
- a mocap sphere, without collisions, synced 1:1 to the threat path;
- what the encoder sees is the **exact sphere projection**, θ = 2 arcsin(r/D) from the live eye,
  capped at 90°, so rendering and encoder math match;
- contact is exact: the sphere-to-geom distance for all 75 fly geoms.

## Step 1B: escape envelope

![escape envelope](figures/3d/escape_envelope.png)

**Level frontal approach, 24 trials per cell** (P(escape) with 95% CI; P(takeoff) in brackets):

| r \ r/v | 8 ms | 14 ms | 40 ms | 140 ms |
|---|---|---|---|---|
| 2.5 mm | 0.04 [0.01, 0.20] (0.38) | 0.12 [0.04, 0.31] (0.42) | 0.08 [0.02, 0.26] (0.21) | 0.04 [0.01, 0.20] (0.04) |
| 5 mm | 0.04 [0.01, 0.20] (0.38) | 0.12 [0.04, 0.31] (0.42) | 0.08 [0.02, 0.26] (0.21) | 0.04 [0.01, 0.20] (0.04) |
| 10 mm | 0.00 [0.00, 0.14] (0.38) | 0.04 [0.01, 0.20] (0.42) | 0.08 [0.02, 0.26] (0.21) | 0.04 [0.01, 0.20] (0.04) |

**Dorsal-frontal dives (r = 5 mm):**

| elevation | r/v 14 ms | r/v 40 ms |
|---|---|---|
| 0° | 0.12 | 0.08 |
| 30° | 0.04 | 0.08 |
| 60° | 0.00 | 0.04 |

Takeoff: 0.42 at r/v 14 and 0.21 at r/v 40, the same at every elevation (paired brains).

- **Takeoff is as before, escape is rare.**
  - P(takeoff) is set by the brain alone: identical across r and elevation (paired seeds).
  - It is close to the closed-loop disc values of M4 step 3. With 24 trials per cell the CIs
    are wide.
  - P(escape) is 0–0.12 everywhere.
- **Why, in one number: the GF fires at about θ = 90°.** Median θ at the first GF spike (from
  the standing eye) is 74°, 80° and 94° at r/v 8, 14 and 40. That is −2.0, −1.9 and +2.0 ms
  relative to the 90° point.
  - For a sphere, the surface reaches the eye only 0.41 r/v after 90°: 3.3, 5.8 and 16.6 ms.
  - GF spike → liftoff takes about 5.7 ms (0.71 ms neuromuscular delay plus 4.99 ms of push).
  - So most takeoffs come within a few ms of contact (median takeoff relative to
    surface-at-eye: +0.5 ms at r/v 8, −1.9 ms at 14, −8.8 ms at 40).
  - **All 22 escapes took off at least 9.8 ms before the surface reached the eye.**
  - In this model the escape envelope is set by GF timing, not by jump mechanics.
- **Size matters only at the edges:**
  - r = 10 mm removes the remaining fast-loom escapes (r/v 8: 0/24; r/v 14: 1/24 vs 3/24).
  - From r/v 40 on, any takeoff early enough clears all three sizes.
  - At r/v 140 the one early responder (θ 44°, 234 ms before contact) escapes every size.
- **Dives hurt.** The fly jumps up and back at about 65°, while a 60° dive comes down and back
  from above-front, so the jump goes up into the threat's path. Same brains, same takeoff times:
  - At r/v 14, takeoffs 9.8–26.9 ms before contact escape a level sphere (3/24). At 30° only the
    26.9 ms one escapes; at 60° even that one is hit (0/24).
  - At r/v 40, takeoffs 30.8 and 72.5 ms ahead escape level and 30°; at 60° only the 72.5 ms one
    escapes.
- **Disc vs sphere at the same r/v:** the sphere is harder. The disc's front reaches the eye r/v
  after its 90° point, the sphere's surface only 0.41 r/v after. The M4 step 3 escape rates
  (disc) are therefore not directly comparable.

## Clips (`docs/media/3d/`; continuous from t = 0, 20× slow motion, r = 5 mm)

| clip | trial | what happens |
|---|---|---|
| `fast_escape.mp4` | r/v 8, trial 21 | takeoff 469.7 ms, never touched |
| `ttmn_only_failure.mp4` | same seed, DLM force off | jumps at 469.8 ms; without the wing force it is caught at 488.4 ms |
| `gf_silenced_no_escape.mp4` | same seed, GF silenced | never takes off; hit at 483.2 ms |
| `fast_hit.mp4` | r/v 8, trial 0 | hit at 483.2 ms, before its takeoff at 490.7 ms |
| `dive60_hit.mp4` | 60° dive, r/v 14, trial 2 | hit at 545.6 ms, before its takeoff at 550.3 ms |

- The first 400 ms of each clip are the pre-loom standing period.
- The sphere passes through the fly in hits: it is visual only, and contact is scored
  geometrically.
- The camera is a world-fixed 3/4 side view (`cam34`; `cam34_high` for the dive).

## Checks

Tests (`tests/test_threat3d.py`):
- path landmarks (10° at onset, 90° at √2 r/v, surface at r/v, all elevations);
- the sphere projection;
- camera axes;
- adhesion parity (drift, timing, speed);
- the sphere leaves the physics bit-identical;
- 50-step chunked brain identical to per-step: θ, spikes, takeoff, contact, trajectory.

147 tests pass.

## Limitations and phase-2 notes

- **Same brain, same caveats:** the causal encoder (ADR 0012) and GF readout (ADR 0007). A
  single shared LC4/LPLC2 rate is valid only for frontal and dorsal-frontal threats.
- **The kinematic sphere passes through the floor.** In a level approach with r ≥ eye height,
  most of it is underground (a dome in the clips). A ground-skimming sphere (centre at height r)
  would be a different, partly dorsal stimulus.
- **No wings, constant 1-body-weight DLM force, and no steering after takeoff.** The jump
  direction is fixed: back and up, about 65°.
- **24 trials per cell gives wide CIs.** The size and elevation comparisons are paired (same
  brains), which makes them sharper than the CIs suggest.
