# ADR 0006: Balanced, fluctuation-driven background input for central interneurons

Date: 2026-12-14. Status: accepted (owner approved; resting-stability gate pending).

## Context

With in-degree normalisation (ADR 0005), LC4 and LPLC2 fire at realistic rates, but the GF's
inhibitory interneurons stay silent. v1 holds only 5–11% of their real input
(`scripts/m2_interneuron_drive.py`). Loom drive brings 40% of the top-17 types' GF synapses to
1–2 mV and 6% to near threshold. The missing input is excitation-heavy for every top-17 cell,
but 140 of 747 other v1 cells are inhibition-heavy. A single shared rate split by transmitter
would therefore depolarise some cells and hyperpolarise others, so a balanced,
fluctuation-driven baseline was chosen instead (owner, 2026-12-14).

## Decision

- An Ornstein–Uhlenbeck current I_bg enters the membrane equation of selected neurons:
  τ_m v' = −(v − v_0) + g + I_bg, with τ_I I_bg' = −(I_bg − μ) + noise, and τ_I = 5 ms (same as
  the synapse).
- **Two global parameters:** μ_V, the mean depolarisation above rest, and σ_V, the voltage SD of
  a free membrane. The current's SD is set analytically,
  σ_I = σ_V √((τ_I + τ_m) / τ_I). There are no per-cell fits. An optional per-target scale on μ
  (e.g. missing-input fraction) exists for a sensitivity variant.
- **I_bg evolves every step, including while a neuron is refractory.** Only v is clamped.
  Freezing I_bg at the value that triggered a spike would cause artificial post-refractory
  rebound bursts (owner).
- **Who gets it:** central interneurons only. That means superclasses `cb_intrinsic`,
  `vnc_intrinsic`, `ascending_neuron`, `descending_neuron` (except the GF) and
  `visual_centrifugal`, plus the 3 untyped orphan fragments: 536 of 1,099 v1 cells.
- **Never:**
  - the GF, which misses only 18% of its input and should be silent at rest;
  - LC4/LPLC2, which are encoder-driven;
  - sensory neurons;
  - motor and efferent outputs: TTMn, PSI, DLMn and the other 237 `vnc_motor` / `vnc_efferent`
    cells, which should stay silent until the GF fires. This is wider than the three types the
    owner named, by the owner's own rationale.
- **Determinism:** seeded and deterministic (same generator as the Poisson input); off by
  default, so earlier runs reproduce exactly.

## Consequences

- **What it stands in for:** I_bg is a Gaussian stand-in for many weak, balanced inputs from
  outside the circuit (a diffusion approximation). It is an assumption (G11), not a
  measurement. It carries no loom signal.
- **Gate before use:** a resting-stability gate checks settings before any loom run. It
  requires a 1–5 Hz median rate, no runaway, zero GF spikes, and a GF baseline shift between
  −2.5 and +0.5 mV.
- **Expected limitation:** background can make cells fire tonically, but loom-locked inhibition
  still needs loom input. The 54% of the top-17's GF synapses that LC4/LPLC2 barely reach are
  mostly non-visual (`scripts/m2_barely_driven_inputs.py`).
