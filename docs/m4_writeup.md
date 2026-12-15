# M4 write-up: the frozen brain drives a FlyGym body, open and closed loop

Date: 2026-12-15. Closes M4. ADRs 0009–0012; assumptions G14–G15; step-by-step record in
`docs/STATUS.md` ("M4 step 0" to "M4 step 3"). Figures are in `docs/figures/m4/` and clips in
`docs/media/m4/`, copied from the run folders (which stay gitignored under `data/`).

## What was built

The frozen M2 brain (`configs/m2_baseline.yaml`, read-only through `load_baseline()`) now moves
a physics fly, NeuroMechFly v2 in FlyGym 2.1.1 / MuJoCo 3.16 (ADR 0009). In the escape it was
calibrated for, a GF-driven takeoff, the fly sees the looming object from where it actually is.

- **Motor coupling (ADR 0010):**
  - The first TTMn spike extends both middle legs after 0.71 ms. Gain and torque limit are
    calibrated to von Reyn 2014's 5.4 ms short-mode duration; the model gives TTM → liftoff
    5.09 ms.
  - The first DLMn spike switches on an upward thorax force of 1 body weight. Wings are not
    modelled.
  - "Literal" one-sided TTMn → one leg is run as a sensitivity check.
- **Object and scoring (ADR 0011):**
  - A 5 mm disc approaches head-on at v = r/(r/v); 2.5 and 10 mm as sensitivity checks.
  - Escape = takeoff before the object's front passes the centre of mass, with clearance
    ≥ 0.5 mm.
- **Open loop (step 2):** the body replays M3's output spikes (`scripts/m4_run.py`).
- **Closed loop (step 3, ADR 0012):** brain and body are stepped together every 0.1 ms:
  1. θ from the fly's live eye position;
  2. a causal LC4/LPLC2 encoder;
  3. one brain step;
  4. motor onsets;
  5. one body step.

  `scripts/m4_closed_loop.py`.

## Results

**Open loop** (`data/runs/m4/m4_open_loop_20261215b`, git `6151508`, clean tree; 1,086 trials
simulated in 49 s plus 4,964 no-spike trials scored analytically):

![takeoff and escape vs r/v](figures/m4/takeoff_escape_vs_rv.png)

| r/v (ms) | 8 | 14 | 40 | 70 | 140 |
|---|---|---|---|---|---|
| P(takeoff) = P(GF), 300 trials | 0.28 | 0.40 | 0.20 | 0.11 | 0.12 |
| P(escape), r = 5 mm, coupled | 0.16 | 0.40 | 0.20 | 0.11 | 0.12 |
| P(escape \| takeoff) | 59% | 98% | 100% | 100% | 100% |
| P(escape), literal one-sided | 0.01 | 0.26 | 0.20 | 0.11 | 0.12 |

- **Takeoffs follow the GF:**
  - every TTMn trial takes off;
  - GF silenced gives 0 takeoffs; LC4 or LPLC2 silenced gives 0.00–0.08;
  - without the DLM force the fly falls back, and P(escape) is 0.00–0.07.
- **Kinematics** are identical in every coupled trial: 418 mm/s (attributed escape value
  480 mm/s, Das et al. 2026), launch 64°, nose-up pitch −47°. The fly jumps backward and up,
  away from the object.
- **Standing controls:** 0 false takeoffs in 10.

**Closed loop** (`data/runs/m4/closed_loop_20261215b`, git `3c4a963`, clean tree; 5 r/v × 10
trials in 106 s on 8 workers):

![closed vs open P(takeoff)](figures/m4/closed_loop_p_takeoff.png)

| r/v (ms) | closed loop (n = 10) | open loop, causal encoder (n = 300) | open loop, NNLS, step 2 (n = 300) |
|---|---|---|---|
| 8 | 0.70 [0.40, 0.89] | 0.45 [0.39, 0.51] | 0.28 [0.23, 0.33] |
| 14 | 0.20 [0.06, 0.51] | 0.49 [0.43, 0.54] | 0.40 [0.35, 0.46] |
| 40 | 0.30 [0.11, 0.60] | 0.21 [0.16, 0.26] | 0.20 [0.16, 0.25] |
| 70 | 0.30 [0.11, 0.60] | 0.13 [0.10, 0.18] | 0.11 [0.08, 0.15] |
| 140 | 0.10 [0.02, 0.40] | 0.13 [0.10, 0.17] | 0.12 [0.09, 0.17] |

P(takeoff), 95% Wilson CIs.

- **(a) Identical while standing:**
  - Before the first motor spike, θ is identical to the open-loop loom in all 50 trials.
  - Every spike train equals the same seed's open-loop causal run up to the motor onset.
  - The 34 trials without motor output are identical throughout.
- **(b) θ diverges after liftoff:** the fly jumps away, so the disc shrinks in its view. For the
  9 takeoffs before the 90° stop, θ at the open-loop stop time is 2.8–81° instead of 90°.

  ![live θ vs open-loop θ](figures/m4/closed_loop_theta.png)
- **(c) Agreement:**
  - Within CIs of the open-loop runs with the same (causal) encoder, at every speed (Fisher
    p 0.11–1.0).
  - Against step 2 only r/v 8 differs (p = 0.008), which is the encoder effect below.
  - In every trial, the closed loop's first GF spike and takeoff equal its same-seed open-loop
    run.

## 1. The causal encoder vs the frozen NNLS encoder, and r/v 8

The frozen M2/M3 encoder is untouched. M3's numbers stand, and the causal encoder is used only
inside the closed loop (ADR 0012). The trade-off between them:

- **Why NNLS ends early:** NNLS deconvolves the whole loom offline, so it knows the loom will
  stop at 90°. To make the membrane response stop with the stimulus, it ends LC4 drive early.
- **What the causal readout does instead:** it can't look ahead. It keeps driving until the
  stop has passed through the von Reyn delays (about 9 ms for LC4), and only undoes the membrane
  leak.
- **Effect on the encoder output** (deterministic, frozen 15/10 Hz gains):

  | r/v (ms) | LC4 spikes per cell, NNLS → causal | LC4 drive ends, re collision | LC4 drive in the 20 ms around the stop |
  |---|---|---|---|
  | 8 | 0.62 → 0.82 (+32%) | −15.0 → +1.1 ms | 0.02 → 0.36 |
  | 14 | 0.76 → 0.95 (+25%) | −21.6 → −5.0 ms | 0.01 → 0.34 |
  | 40 | 0.93 → 1.11 (+19%) | −46.8 → −31.0 ms | 0.02 → 0.31 |
  | 70 | 0.90 → 1.03 (+14%) | −76.7 → −61.0 ms | 0.01 → 0.22 |
  | 140 | 0.81 → 0.87 (+7%) | −146.8 → −131.0 ms | 0.00 → 0.10 |

- **Why this lifts r/v 8:**
  - The extra LC4 drive arrives exactly when the GF is closest to threshold, near the stop.
  - Fast looms are LC4-dominated (at r/v 8, LPLC2 gives 0.39–0.45 spikes per cell), so the
    extra drive matters most there.
  - The GF's noise then crosses threshold more often in that longer high-drive window.
  - With GF spikes blocked, the trial-mean peak V_GF barely changes (2.97 vs 2.99 mV at r/v 14;
    2.32 vs 2.33 mV at r/v 40). The peak comes 10–19 ms later, after the stop
    (`figures/m4/causal_vs_nnls_vgf.png`).
  - **Our reading:** the gain comes from more time near threshold, not a higher peak. We
    didn't test this mechanism directly.
- **What it does to spiking** (300 trials per r/v, M3's E1 seeds, only the encoder swapped,
  `scripts/m4_causal_e1.py`):
  - P(GF) rises at fast looms: 0.28 → 0.45 at r/v 8 (CIs disjoint), 0.40 → 0.49 at r/v 14.
  - Slower looms are unchanged: 0.20 → 0.21, 0.11 → 0.13, 0.12 → 0.13.
  - The median first GF spike comes later by 10, 8, 8, 15 and 33 ms (r/v 8 to 140).
- **The cost at r/v 8:**
  - Takeoff follows the first GF spike by about 5.6 ms (GF → TTMn, 0.71 ms, then 5.09 ms to
    liftoff).
  - With the causal median first spike at 8.3 ms before collision, many r/v 8 takeoffs land
    near or after the projected collision.
  - In the closed loop, 2 of 7 r/v 8 takeoffs came after it and 3 within 9 ms before it. Only 2
    of 7 escaped, vs 59% of takeoffs in step 2.
- **Neither encoder is "right":**
  - Von Reyn 2014's short-mode fraction at r/v 8 (0.37) falls between them (0.28 NNLS,
    0.45 causal).
  - A real LC4 population can't look ahead, so the causal readout is the more physical one for
    a closed loop.
  - It drops the second-order (τs) part of the inverse and was not refitted. Refitting the
    gains for it would be a model change, which the frozen baseline rules out.

## 2. Standing creep, and why joining the body at the first motor spike is exact here

The simulated standing fly isn't static. With no leg adhesion (ADR 0010) it creeps forward at
about **0.46 mm/s**, also visible in step 2's standing controls (62 µm in 134 ms).
- Left to run from the loom onset, the creep would move the eye up to about 0.7 mm towards the
  object by the end of an r/v 140 loom.
- That would shift late θ by up to about 20 ms: a body artefact, not a closed-loop effect.

So the body joins at the brain's first motor spike (ADR 0012, G15). For the behaviour modelled
here, a stationary fly making a GF-driven ballistic takeoff, this is exact:

- Before any motor command the modelled fly does nothing, so its eye sits in the settled
  standing pose. The brain's only input is θ, and θ from that pose is exactly the open-loop
  loom (the spike trains match bit for bit).
- From the first motor spike on, everything is simulated: the body starts in the same settled
  pose as step 2 (which also starts physics 5 ms before the motor onset), and θ comes from the
  live eye.
- The brain can't react to its own movement before the takeoff decision: the encoder delay
  (9–10 ms) is longer than the motor-spike-to-liftoff time.

It would **not** be exact for behaviour where the fly moves before the jump. Two examples:
- pre-takeoff postural adjustments, which aim the jump away from the threat (Card & Dickinson
  2008);
- long-mode escapes, which last about 13 ms, raise the wings before takeoff and don't need the
  GF (von Reyn 2014).

**Fixing the creep is a prerequisite for either.** Options: tarsal adhesion released at takeoff
(FlyGym 2.1.1 has `add_leg_adhesion` / `set_leg_adhesion_states`), or friction and stance-gain tuning. Either must keep the
calibrated 5.09 ms TTM → liftoff.

## 3. M4 exit criteria

CLAUDE.md §4: "**M4** — Closed loop with body. Done when: GF/descending output drives FlyGym fly
(jump/takeoff); stimulus responds to fly position."

| Criterion | Evidence |
|---|---|
| **GF/descending output drives the FlyGym fly (jump/takeoff)** | Body + coupling: `body/takeoff.py`, `configs/m4_body.yaml`, ADR 0009 (engine), ADR 0010 (coupling, calibrated TTM → liftoff 5.09 ms). Open-loop run `data/runs/m4/m4_open_loop_20261215b` (git `6151508`): P(takeoff) = P(GF), GF silenced → 0 takeoffs. Figures `figures/m4/takeoff_escape_vs_rv.png`, `takeoff_timing.png`, `kinematics.png`, `trajectories.png`. Clips `media/m4/coupled_rv40_trial4.mp4`, `literal_rv40_trial4.mp4`, `coupled_ttmn_only_rv40_trial4.mp4`, `standing_control_rv8_trial180.mp4` (takeoff frames in `figures/m4/*_takeoff_frame.png`). Tests: `tests/test_body.py` (no motor output → no takeoff, bilateral jump, coupled vs literal one-sided, DLM force once, M3 spike format; skipped without FlyGym). |
| **The stimulus responds to the fly's position** | Closed loop `body/closed_loop.py`, ADR 0011 (object), ADR 0012 (causal encoder, live θ, stepping order), G15. Run `data/runs/m4/closed_loop_20261215b` (git `3c4a963`): θ identical while standing, diverges after liftoff (`figures/m4/closed_loop_theta.png`); P(takeoff) within CIs of the open loop (`figures/m4/closed_loop_p_takeoff.png`). Encoder check `figures/m4/causal_vs_nnls_vgf.png`, `scripts/m4_causal_e1.py`. Tests: `test_lif.py::test_chunked_advance_matches_run_bit_for_bit`, `test_looming.py` (causal encoder: delays, causality, 90° cap), `test_escape_geometry.py` (scoring, live θ on and off the axis, near miss). |
| **Project rules (CLAUDE.md §8)** | Config-driven: `configs/m4_suite.yaml`, `configs/m4_closed_loop.yaml`. Seeded: trial seeds from (base seed, r/v, trial). Manifests record config, git hash and a clean tree. `sim/` stays headless (no FlyGym import). Frozen M2/M3 unchanged (M3 smoke outputs identical after the LIF refactor). Measured vs assumed: G14, G15. |
| **Tests** | 139 passed, 1 network test deselected (`uv run pytest`, 1 min 46 s, Python 3.12); CI green on `1edc14b`. |

**M4 is done.**

## Limitations

- **One escape mode.** Only the GF-driven short mode is modelled. In this setup, closing the
  loop can't change P(takeoff) or its timing, because the decision comes before any visual
  feedback. The loop only changes what happens after the jump.
- **No wings.** DLM is a constant 1-body-weight force, switched on once.
- **No trial-to-trial body variability.** Kinematics are identical in every trial.
- **Standing creep** (section 2).
- **Coupled bilateral jump** stands in for electrical left–right paths missing from the EM
  connectome (GF–GCI, PSI–TTMn; Phelan et al. 2008). With the literal mapping, one-sided jumps
  roll about 45°.
- **The object is a synthetic disc** with an assumed 5 mm radius, and the encoder treats the
  whole LC4/LPLC2 population as seeing it at once (not retinotopic).
- **Speed:** physics runs at about 0.7–0.9× real time; a closed-loop trial took 4–11 s of
  wall time in the final run.
