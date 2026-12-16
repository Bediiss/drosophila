# Gate 2 spec: sandbox pacing and close calls

Status: spec only (2026-12-16). Gate 2 work starts in a fresh session, with a plan for approval first.
The loop stays the same: measure, diagnose, fix, verify.

## Baseline (Gate 0 audit and Gate 1b diagnostic, default sliders)

Source: `scripts/sandbox_pacing_audit.py` and `scripts/sandbox_encounter_diag.py`, seeds 0 1 2, 3 simulated minutes
each. JSON in `data/runs/sandbox_telemetry/` (not committed).

| Metric | Baseline |
|---|---|
| Escape rate driven by the GF | **6%**: 2 of 32 attacks (spider 1/16, bird 1/16) |
| Caught | 20 / 32 (spider 11/16, bird 9/16) |
| GF fired | 4 / 32 encounters; 2 bird spikes came only 12.0 and 5.7 ms before contact (caught anyway) |
| Near misses: GF peak 3.0–3.99 mV, no spike | **18 / 32** (spider 8, bird 10); median peak 3.2 mV |
| Attacker on the eye before contact (median) | spider 499 ms, bird 1,027 ms; none shorter than the encoder delays (LC4 9.0 ms, LPLC2 10.1 ms) |
| Visibility at attack start | spider: 9 visible, 6 occluded, 1 blind spot; bird: 15 visible, 1 occluded |
| Strike start to contact | spider 87–250 ms, bird 742–1,341 ms |
| Time share | **hiding 43–46%**, idle 9–17%, active 30–39%, caught 8–11% |
| Gap between attacks | mean 13–20 s, **max 35–55 s** |
| Gap between any interesting events | mean 4.9–6.7 s, max 34–35 s |

The 1b data shows visibility and encoder delay are not the limit. The GF usually gets close and stops short. The
likely lever is how the predators loom (how fast their angular size grows) compared with what the frozen circuit
responds to. That is a hypothesis to test first, not a finding.

## Gate 2 targets (pass / fail)

1. **Escape rate 40–60%** at default sliders, pooled over the same 3 seeds × 3 min audit.
   - Every escape is driven by a real GF spike of the frozen v1.0.0 brain (GF → TTMn), never scripted.
   - Allowed levers: predator approach profiles, effective looming size (body radius seen on the eye), and strike
     cadence and timing.
   - Not allowed: any change to the brain, the encoder, the weights, the thresholds or `load_baseline()`.
2. **Pacing:**
   - Max gap between encounters ≤ 15–18 s.
   - Hiding share ≤ 25% of the time.
3. **Presentation:**
   - Tighter default follow camera (macro framing on the fly).
   - Clear visual feedback for close calls (GF peak ≥ 3 mV without a spike) and for bullet-time.
4. **Regression parity:**
   - v1.0.0 untouched: `src/drosophila/sim/`, `src/drosophila/body/`, `load_baseline()`, the M1–M4 tests, configs.
   - 0 emojis in `web/`.
   - All tests pass, and ruff is clean.
   - The Gate 1 frame-delivery metrics hold (scripted phase driver plus the headless Chrome dump):
     - server send gap p50 16.7 ± 1 ms, p95 ≤ 20 ms, max ≤ 50 ms in every phase;
     - client arrival gap ≤ 100 ms;
     - an auto bullet-time lasts ≥ 0.9 s of wall time;
     - unchanged-world frames ≤ 5%;
     - no shader compiles and no frames over 100 ms after startup.

Gate 2 deliberately changes gameplay, so the pacing audit's Gate 0 numbers are no longer a parity target. The
encounter diagnostic is rerun to show where the change came from: GF peaks, spike lead before contact.

## Known open item, accepted

Fix C reached 0.91–0.99× world speed during 0.1 ms ticks on the dev laptop, short of the 0.95× target. Accepted
as is; no numba port of `World.step()`. Any Gate 2 change must not make ticks slower: compare
`tick_ms@0.1` in the phase driver.
