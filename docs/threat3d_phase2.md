# 3D phase 2: perch, slope, ceiling and rolling-sphere scenes

Date: 2026-12-15. ADR 0014, assumption G17. Body and arena only: `load_baseline()`, `lif.py` and
M2/M3 are untouched (causal encoder, ADR 0012; adhesion, ADR 0013).

- Run: `data/runs/3d/phase2_20261215b` (git `9ab0723`, clean tree), 300 trials in **219 s on 8
  workers**.
- Reproduce: `uv run python scripts/threat3d_phase2.py configs/threat3d_phase2.yaml --workers 8`
  (add `--smoke` for 1 trial per cell, about 20 s).
- **Paired design:** seeds are phase 1's. The perch, slope and ceiling brains equal phase 1's
  flat-level brains trial by trial: identical takeoff decisions in 100% of trials. Outcome
  differences between these scenes are therefore purely physical. The rolling sphere looks
  different to the fly, so its brains differ.

## Body checks (no brain; standing 2.2 s, then a synthetic bilateral jump)

| scene | standing drift | adhesion released | TTM → liftoff | launch (world) | launch (re surface) | ceiling contact | physics RTF |
|---|---|---|---|---|---|---|---|
| perch | 0.04 µm | at TTM onset | 5.09 ms | 65.4° | 65.4° | none | 0.61 |
| **slope 30°, adhesion** | **0.06 µm** | **at TTM onset** | 5.09 ms | **79.7°** | **70.2°** | none | 0.61 |
| slope 30°, no adhesion (control) | **6.5 mm** (slides) | n/a | 5.29 ms | 74.3° | 75.2° | none | 0.52 |
| ceiling | 0.04 µm | at TTM onset | 5.09 ms | 65.4° | 65.4° | **14.1 ms after TTM onset** | 0.43 |
| rolling (flat) | 0.05 µm | at TTM onset | 4.89 ms | 65.4° | 65.4° | none | 0.79 |

- **The slope check passes:**
  - Adhesion holds the fly to 0.06 µm in 2.2 s, against the 0.1 mm target; without it the fly
    slides 6.5 mm.
  - Release happens on the first step at or after the TTM muscle onset (100.71 → 100.8 ms) in
    the check and in all 300 trials.
  - TTM → liftoff stays within 4.89–5.09 ms everywhere.
- **How the slope changes the launch:**
  - The body is pitched 30° nose-down, so the same leg push launches more steeply in the world
    (79.7° vs 65.4°) and 70.2° relative to the surface.
  - It also launches slightly *forward* (+0.18 of the direction is +x, towards the threat),
    where on flat ground the fly jumps back (−0.42).
- **Physics speed:** the extra contact pairs cost speed (RTF 0.4–0.8 against about 1.2 on flat
  ground).

## Scenario outcomes (r = 5 mm, 30 trials per cell)

![escape by scene](figures/3d/escape_by_scene.png)

| scene | r/v 14: P(takeoff) / P(escape) | r/v 40: P(takeoff) / P(escape) | escape given takeoff (14 / 40) |
|---|---|---|---|
| flat level, phase 1 (24 trials) | 0.42 / 0.12 | 0.21 / 0.08 | 0.30 / 0.40 |
| perch | 0.43 / 0.13 | 0.23 / 0.10 | 0.31 / 0.43 |
| perch, TTMn only | 0.43 / **0.00** | 0.23 / **0.03** | 0.00 / 0.14 |
| slope 30° | 0.43 / 0.03 | 0.23 / 0.07 | 0.08 / 0.29 |
| ceiling | 0.43 / **0.00** | 0.23 / **0.00** | 0.00 / 0.00 |
| rolling sphere (flat) | 0.40 / 0.03 | 0.30 / 0.07 | 0.08 / 0.22 |

The paired comparison below uses the 15 trials that took off in both the scene and phase 1's
flat run, of which 5 escaped on the flat (trials 0–23).

- **Perch: no change.** The same 5 escape. The wing-assisted (DLM force) escape climbs away from
  the ledge (median end height 20 mm, against the 12 mm perch top), and nothing on the ledge
  gets in the way.
- **Perch, TTMn only: 4 of the 5 escapes become hits.** Without the wing force the hop is
  ballistic: slower (397 vs 415 mm/s at takeoff) and falling back. The sphere catches the fly
  after it leaves the ledge.
- **Slope: 2 of the 5 become hits.** The steeper, slightly forward launch spends longer near the
  sphere's path than the flat back-and-up jump.
- **Ceiling: all 5 become hits; 0 of 60 escape.**
  - 19 of 20 takeoffs hit the ceiling 9.4 ms after liftoff.
  - The jump stops there, and the sphere, which passes just under the slab, catches the fly.
  - The ballistic GF jump has no way around overhead clutter.
- **Rolling sphere:** escape is about as rare as for the head-on sphere. Among the 15 trials
  that took off on the flat, 3 escape here, but its brains aren't paired. A sphere on the floor fills the space the backward-upward jump moves through less,
  but the fly also sees it differently (P(takeoff) 0.40 and 0.30).
- **No trial is unresolved.** Standing drift is at most 0.06 µm in every scene.

## Multi-camera clips (`docs/media/3d/`; trimmed to 50 ms before the loom onset, 20× slow motion; about 5.5 s each)

Left and right panels are two synchronised cameras: 3/4 side + top-down, or side + 3/4 for the
ceiling.

| clip | trial | what happens |
|---|---|---|
| `p2_perch_coupled_escape.mp4` | r/v 14, trial 9 | takeoff 536.8 ms off the ledge, never touched |
| `p2_perch_ttmn_only_hit.mp4` | same brain, no wing force | ballistic hop 536.9 ms, caught 547.2 ms |
| `p2_ceiling_coupled_hit.mp4` | same brain, ceiling | takeoff 536.8 ms, hits the ceiling 546.2 ms, caught 548.0 ms |
| `p2_slope_coupled_escape.mp4` | r/v 14, trial 12 | 30° slope, takeoff 519.8 ms, escapes |
| `p2_rolling_coupled_escape.mp4` | r/v 14, trial 12 | rolling sphere on the floor, takeoff 519.7 ms, escapes |

Takeoff frames: `figures/3d/p2_*_frame.png`.

## Checks

- **Tests** (`tests/test_scenes.py`):
  - scene geometry: perch top, slope angle and spawn on the surface, the ceiling clear of the
    sphere, the top camera;
  - slope adhesion holds (and the fly slides without it), with release at the TTM onset;
  - the slope launch is steeper;
  - the ceiling is a real obstacle (and the open perch isn't);
  - rolling drift measured from the eye (regression).
- **155 tests pass.**
- **One bug fixed during the run:** the rolling re-aim leaked into the drift reference (a
  constant 3.84 mm). It's fixed and the run repeated from the clean commit; outcomes are
  identical.

## Limitations

- **The kinematic sphere passes through the substrate near contact,** in front of the fly on
  the perch and slope, and through the fly in hits (visual only). Contact is scored
  geometrically.
- **One body behaviour:** a fixed, ballistic GF jump plus a constant 1-body-weight DLM force. No
  steering, no wings, and no long-mode escape, which in flies avoids exactly the ceiling and
  slope problems.
- **30 trials per cell** gives wide CIs. The scene comparisons are paired, which is why they are
  reported trial by trial.
