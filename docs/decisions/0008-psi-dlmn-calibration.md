# ADR 0008: Calibrate PSI → DLMn as a fixed per-connection weight

Date: 2026-12-15. Status: accepted; **frozen at W = 300 mV** (owner, 2026-12-15).

## Context

Under in-degree normalisation (ADR 0005) the DLM flight motor neurons never fired. The GF
readout check (`scripts/m2_gf_confirm.py`) gave 0 DLMn spikes in every condition.

- **PSI still follows 100% of GF spikes** (electrical jump, ADR 0003/M2). The loss is at
  PSI → DLMn.
- **Each DLMn gets input from a single PSI** through 17–68 synapses. With DLMn in-degrees of
  7,444–11,260, normalisation scales these connections by 0.06–0.09, so one PSI spike moves a
  DLMn by only 0.05–0.23 mV.
- **In the fly the GF → PSI → DLMn route follows 1:1** (Tanouye & Wyman 1980). PSI → DLMn is
  cholinergic and needs Dα7 (Fayyazuddin et al. 2006).
- **A uniform per-synapse weight can't fit:** it would leave the 17-synapse DLMn a,b silent or
  overdrive the 68-synapse DLMn c-f.

## Decision

- **Fixed weight per connection:** each chemical PSI → DLMn connection (to `DLMn a, b` and
  `DLMn c-f`) gets the same weight W, in mV, sign kept, whatever its synapse count and outside
  the normalisation. This is the same treatment as the calibrated electrical jumps (GF → TTMn,
  GF → PSI, 8 mV). Implemented as `from_subgraph(fixed_chemical_mv=...)`.
- **The uniform 1.8 ms chemical delay and synaptic kinetics stay** (τ_syn 5, τ_m 20 ms), with
  no custom delay for this synapse (owner).
- **Calibration** (`scripts/m2_psi_dlmn_calibrate.py`, `configs/m2_psi_dlmn.yaml`; GF readout
  of ADR 0007; looms r/v 14 and 40, 60 trials each; 34 PSI spikes, 170 PSI–DLMn target pairs):

  | W (mV) | 40 | 50 | 60 | 80 | 100 | 150 | 200 | 300 |
  |---|---|---|---|---|---|---|---|---|
  | DLMn targets following each PSI spike | 0% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
  | DLMn spikes per target per PSI spike | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
  | PSI → DLMn latency, median (ms) | – | 7.1 | 5.5 | 4.2 | 3.6 | 2.9 | 2.6 | 2.3 |

- **Pre-set rule:** the smallest W with ≥ 99% follow and ≤ 1 DLMn spike per PSI spike gives
  **W = 50 mV**. GF → DLMn latency is 7.2 ms (range 6.5–7.2).
- **Checks at W = 50 mV:**
  - DLMn follow 100%; GF → TTMn and GF → PSI follow 100% (same-side pairs);
  - at rest (no loom, GF noise on, 50 × 1 s): 0 GF, PSI, TTMn and DLMn spikes;
  - GF silenced (looms): 0 PSI, TTMn and DLMn spikes.

## Frozen value: W = 300 mV (owner, 2026-12-15)

At 50 mV the PSI-evoked PSP (about 7.9 mV peak) sits just above the 7.0 mV threshold, and the
7.2 ms GF → DLMn latency is too slow for M4 takeoff timing. At 300 mV following stays exactly
1:1 with no bursting. Verification at 300 mV (`configs/m2_psi_dlmn_300.yaml`):
- 100% DLMn follow, one DLMn spike per PSI spike;
- PSI → DLMn latency 2.3 ms; GF → DLMn latency 2.4 ms median (the 1.7 ms minimum is timed
  against the other GF's spike);
- GF → TTMn and GF → PSI follow 100%;
- 0 GF, PSI, TTMn and DLMn spikes at rest (50 × 1 s), and 0 PSI/TTMn/DLMn spikes with the GF
  silenced.

The smallest-weight rule (50 mV) is kept above as the calibration record.

## Consequences

- **Latency is set by the uniform kinetics.** Every chemical synapse shares τ_syn 5 ms and
  τ_m 20 ms, so a DLMn crosses threshold on a slow PSP. Latency falls with W towards the delay
  floor (1.8 ms plus rise), with no bursting even at 300 mV. Von Reyn 2014 reports a GF → DLM
  latency of about 1.25 ms (citing earlier work), which this model can't reach with a chemical
  synapse (G7).
- **Assumption (G13):** a calibrated weight, not a measured one.
