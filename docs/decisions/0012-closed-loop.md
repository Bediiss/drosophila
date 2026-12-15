# ADR 0012: The closed loop: causal encoder, live θ, stepping order

Date: 2026-12-15. Status: accepted (owner, M4 step 3 instructions).

## Context

In M4 step 2 the body replayed M3's spikes (open loop). Closing the loop means the brain's
visual input must depend on where the fly is, step by step. The frozen M2 encoder can't do this:
its NNLS deconvolution is solved over the whole loom offline, so it is non-causal. It "knows"
the loom will stop at 90° and ends LC4 drive about 18 ms early. The owner's instructions:
- test stepping parity separately;
- use a strictly causal readout of the von Reyn shapes at the frozen 15/10 Hz gains, with no
  refit;
- compute θ live from the fly's head and the moving disc;
- keep the 90° visual cap apart from the physical collision.

## Decision

- **Resumable brain:** `LIFNetwork.start()` + `advance(state, n_steps, rates)`; `run()` is
  `start` plus one `advance`. Chunked advancing is bit-identical to `run()` (tested), and M3's
  smoke outputs are unchanged.
- **Causal encoder** (`sim.encoder.CausalLoomEncoder`):
  - same von Reyn 2017 velocity and size shapes, same delays (von Reyn − 1.8 ms) and gains as
    the frozen encoder, applied step by step;
  - instead of NNLS: one-sided exponential smoothing (1 ms), then the inverse of the membrane
    leak only, r = y + τm dy/dt (τm 20 ms), clipped at 0. The second-order τs term of the
    analytic inverse is dropped because it rebounds after the stop;
  - θ is capped at 90° before the shapes, and dθ/dt comes from the capped θ, so the drive stops
    when the cap is reached, as with the open-loop loom.

  No parameter was refitted.
- **Live θ:** the disc (r = 5 mm, ADR 0011) moves on to collision whatever the fly does. θ is
  its angular extent along the meridian through the eye: atan2(r + ρ, d) − atan2(ρ − r, d),
  where d is the axial distance to the disc face and ρ the eye's offset from the approach axis.
  On the axis this is exactly the open-loop 2 atan(r/d). When the disc face reaches the eye's
  plane, θ is 180° if the eye is inside the disc's cylinder (a hit; capped to 90° for the encoder)
  and 0° if the disc went past beside the fly.
- **Stepping order, every 0.1 ms** (shared timestep):
  1. θ from the eye;
  2. one encoder step;
  3. one brain step;
  4. new TTMn/DLMn spikes set the body's onsets (coupled mapping, ADR 0010; delays 0.71 ms > 0,
     so an onset always acts on a later body step);
  5. one body step.
- **The body joins at the first motor spike.** Until then the fly stands in its settled pose,
  eye on the axis, so θ is exactly the open-loop loom's. This matches step 2, whose physics
  windows also start at the motor onset.

  Reason: the simulated standing fly is not static. With no leg adhesion it creeps forward at
  about 0.46 mm/s (also present in step 2's standing controls: 62 µm in 134 ms). At r/v 140
  (approach 36 mm/s), creeping from the loom onset would shift late θ by up to about 20 ms. That
  would be a body artefact, not a closed-loop effect.
- **Comparison design:** each closed-loop trial's brain is rerun open loop with the same seed and
  the same causal encoder, fed the open-loop θ. The two spike trains must be identical until the
  body moves. This isolates the loop's effect trial by trial, separately from the
  encoder's effect (causal vs NNLS).

## Consequences

- The closed loop uses a different (causal) encoder from the frozen M2/M3 baseline.
  - Peak V_GF matches within 0.02 mV at r/v 14 and 40.
  - The peak comes 10–19 ms later, just after the 90° stop instead of just before it.
  - `docs/figures/m4/causal_vs_nnls_vgf.png`.

  So closed-loop takeoff timing is compared with step 2 within CIs, not bit for bit.
- Only the coupled mapping is implemented in the loop (`literal` raises).
- The standing creep is a known body limitation (no adhesion), documented in
  `docs/assumptions.md` G15.
