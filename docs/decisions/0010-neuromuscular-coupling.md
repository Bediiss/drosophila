# ADR 0010: How motor-neuron spikes drive the body (TTMn jump, DLMn wing force)

Date: 2026-12-15. Status: accepted (owner decided the mapping order; calibrated in M4 step 1).

## Context

The frozen brain (M2/M3, read-only) outputs spikes of the GF, TTMn, PSI and DLMn. The body is
FlyGym's `NeuroMechFlyWithSeparateTrochanterFemur` (ADR 0009). The fly escapes by jumping with
its middle legs (TTM muscle, driven by TTMn) and starting to fly (DLM, driven by DLMn through
PSI).

**One-sided GF responses.** In M3's full run, 308 of 335 responding control trials (92%) fire
the GF and TTMn on one side only; when both sides fire, they're a median 7.4 ms apart. Two model
facts cause this: each GF has its own independent noise (ADR 0007), and GF → TTMn is ipsilateral.

## Decision

### TTMn → jump

- **Main mode, "coupled":** the first TTMn spike on either side extends **both** middle legs.
- **Sensitivity mode, "literal":** each side's TTMn extends only its own middle leg.
- **Extension:** after the delay, the coxa–trochanter pitch and femur–tibia pitch position
  targets of the extended leg(s) switch from the standing pose (−2.43, 1.80 rad) to 0, 0, and
  stay there.
- **Delay `ttm_delay_ms` = 0.71 ms,** from the TTMn spike to muscle force: GF → TTM muscle
  0.81 ± 0.07 ms (von Reyn et al. 2014, citing earlier work) minus the model's GF → TTMn
  latency of 0.1 ms.
- **Gain 3,000 and torque limit 300 µN·mm, calibrated** (`scripts/m4_calibrate_jump.py`) so
  that TTM onset → liftoff matches von Reyn 2014's short-mode escape duration: mean 5.4 ms, mode
  < 7 ms. Grid: gains 1,000–5,000 × limits 150–1,000 µN·mm. The latency is set by the torque
  limit; the gain barely matters.
- **Stance:** all other leg joints hold the neutral pose (position actuators, kp 50; tarsi
  actuated). No leg adhesion, so the feet aren't sticky.

### DLMn → wing force (abstraction)

- NeuroMechFly has no wing degrees of freedom. The **first** DLMn spike of the trial, on either
  side, switches on an upward thorax force of **1.0 body weight** (10.07 µN) after the same
  0.71 ms delay. It stays on until the end of the window.
- **It's applied once:** later DLMn spikes, including the other side's (median 7.4 ms later),
  add nothing (owner).
- The force size and the delay are **assumed**. One body weight stands for flight that just
  supports the fly; there's no aerodynamics.

### Why coupled is the main mode (owner, 2026-12-15)

- **The one-sided split is plausibly an artefact of what the model lacks: electrical
  synapses.** Phelan et al. 2008 (Curr Biol 18:1955–1960, PMC2663713) is verified on each
  point below:
  - GF–GCI (giant commissural interneuron) synapses in the brain are homotypic ShakB(N+16) gap
    junctions, "believed to synchronize activity of right and left GFs" (citing earlier work).
  - Dye fills show "weak coupling to the contralateral GF" (Fig. 3).
  - "The PSI axons and terminal tips of the TTMn medial dendrites synapse with one another at
    the midline" (Fig. 1). The paper doesn't report direct TTMn–TTMn coupling.
  - EM connectomes don't capture these electrical paths. Together with ADR 0007's independent
    per-GF noise, that leaves the two sides uncoupled in the model.
- **M2/M3 already define a response as "either GF fires".** Calibrating the jump against
  published, symmetric takeoffs also needs a two-sided jump as the main mode.
- **The literal mode stays as a labelled sensitivity check,** which makes the effect of the
  missing midline coupling (weaker, rolling takeoffs) visible.
- **Parked brain-side item:** shared or correlated GF noise, or a literature GF–GF / GCI
  electrical layer, would change the frozen M2 model, so it isn't M4 work.

## Calibration results (synthetic TTMn at t = 100 ms; DLMn 2.3 ms later, as in the frozen model)

| Case | TTM → liftoff | Takeoff speed | Launch angle | Pitch / roll at takeoff | Back on the ground within 100 ms |
|---|---|---|---|---|---|
| Coupled, both TTMn, with DLM force | 5.09 ms | 428 mm/s | 66° | −47° / −0.6° | no |
| Coupled, left TTMn only | identical (both legs extend) | | | | |
| Literal, left TTMn only, with DLM | 4.99 ms | 224 mm/s | 61° | −12° / **45°** | no |
| Coupled, no DLM force | 5.09 ms | 401 mm/s | 63° | −47° / −1.3° | **yes** (max height 5.2 mm) |
| Literal, left only, no DLM force | 5.09 ms | 205 mm/s | 57° | −12° / 45° | **yes** (2.1 mm) |

- Pitch uses MuJoCo's convention; roll is about the body's long axis.
- After takeoff the body tumbles at about 10.7°/ms (coupled).

## Consequences

- **Timing:** GF → DLM muscle onset is the model's 2.4 ms (GF → DLMn) plus 0.71 ms = 3.1 ms,
  against 1.25 ms in the fly (G7). Wing force still starts before liftoff (about 5.9 ms after
  the GF spike: 0.1 + 0.71 + 5.09 ms), but about 1.9 ms later than in the fly. In short-mode
  escapes the wings stay down during the jump (Card & Dickinson 2008, J Exp Biol), so this
  matters little for the jump itself.
- **Takeoff speed is not validated:** Card & Dickinson 2008 (J Exp Biol) reports takeoff
  velocities, but the full text wasn't reachable.
- **Every parameter here is assumed or calibrated (G14),** not measured in the connectome.
