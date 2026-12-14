# ADR 0007: GF-specific spike threshold and noise

Date: 2026-12-15. Status: accepted (owner approved step 3; full-network confirmation in STATUS).

## Context

With in-degree normalisation (ADR 0005) and the NNLS encoder, LC4/LPLC2 gains fitted to von Reyn
2017's GF voltage give peaks of 2–3 mV. With Shiu et al.'s generic 7 mV threshold gap and no
noise, the GF never fires at any loom speed (`scripts/m2_fit2gain.py`), so von Reyn 2014's
spiking trend can't be met. The 7 mV gap is a generic, uniform LIF value. Von Reyn's 2–3 mV
peaks come from soma recordings in tethered flies, attenuated relative to the spike
initiation zone.

An exact offline sweep (`scripts/m2_gf_record.py`, `scripts/m2_gf_threshold_sweep.py`; spike-
blocked recordings, first-spike statistics for any GF threshold and noise) covered threshold
1.5–7.0 mV × noise SD 0–2.0 mV.

- **No-background point (4.0 mV, 0.9 mV):** 0% false alarms in the 400 ms before the loom;
  speed trend −18.1%/decade (von Reyn 2014: −19.3); RMSE 0.054 against von Reyn 2014 Fig. 1f;
  first-spike size threshold 39° (earlier extraction from von Reyn 2014: about 40°).
- **What it can't reach:** 85% of the remaining error is r/v 8 vs 14. GF peak height is flat
  there in both von Reyn's voltage model and ours, so a GF readout can't produce it.
- **Noise is needed:** a deterministic GF (no noise) makes the trend step-like and too steep.

## Decision

- **Threshold:** the GF gets its own spike threshold, **4.0 mV above rest** (v_th = −48 mV)
  instead of 7.0 mV.
- **Noise:** the GF gets its own OU noise current, mean 0, free-membrane SD **0.9 mV**,
  τ 5 ms, with the same mechanism as ADR 0006. It keeps evolving while the GF is refractory.
- **No interneuron background** in the active baseline. It didn't improve the voltage fit or
  the speed trend (owner, 2026-12-15).
- **Gains:** LC4/LPLC2 15/10 Hz (2-gain fit, no background).
- **Simulator:** `LIFNetwork.run` takes per-neuron thresholds (`v_th_mv`) and several
  `Background`s with disjoint targets; `experiments.loom.gf_readout` builds both for the GF.
  Defaults are unchanged.

## Consequences

- **Assumption, not measurement (G12).** The GF threshold and noise stand in for soma
  attenuation and for spontaneous fluctuations the model otherwise lacks.
- **Known limits:**
  - r/v 8 vs 14 (behavioural; plausibly the race against the GF-independent long-mode
    pathway, von Reyn 2014);
  - the sustained −0.63 mV after the loom stop and the early slow-loom peak of von Reyn's
    model, which the GF readout can't address.
