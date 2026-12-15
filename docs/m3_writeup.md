# M3 write-up: the frozen escape-circuit model against the literature

Date: 2026-12-15. Run: `data/runs/m3/m3_full_20261215` (git `5ce2a53`, clean tree; report rebuilt
with the final agreement rule at `f78e6f2`). Figures are copied to `docs/figures/m3/`.

## What was run

The frozen M2 baseline (`configs/m2_baseline.yaml`) is the MaleCNS v1.0 escape subgraph (1,099
neurons). It uses:

- Shiu et al. 2024's LIF neurons, with weights normalised by each target's full-CNS in-degree;
- a synthetic LC4/LPLC2 encoder built on von Reyn et al. 2017's response shapes;
- a GF-specific spike readout (threshold 4 mV above rest, 0.9 mV noise);
- calibrated GF → TTMn / GF → PSI electrical jumps and a calibrated PSI → DLMn synapse.

M3 is read-only on this model: `scripts/m3_run.py` only calls `load_baseline()`.

Reproduce with `uv run python scripts/m3_run.py configs/m3_suite.yaml --workers 6`. That takes
334 s on 6 workers × 4 threads for 35 jobs (4,415 simulated trial-seconds). Seeds come from
each job's identity, so outputs don't depend on the worker count (tested). Output format:
`docs/m3_outputs.md`.

## E1: GF response vs loom speed (von Reyn et al. 2014)

![P(GF) vs r/v](figures/m3/p_gf_vs_rv.png)

| r/v (ms) | 8 | 14 | 40 | 70 | 140 |
|---|---|---|---|---|---|
| Model P(GF), 300 trials | 0.28 [0.23, 0.33] | 0.40 [0.35, 0.46] | 0.20 [0.16, 0.25] | 0.11 [0.08, 0.15] | 0.12 [0.09, 0.17] |
| von Reyn 2014 Fig. 1f, short-mode % | 0.37 | 0.24 | 0.21 | 0.18 | 0.09 |

- **Speed dependence matches.** The model's P(GF) falls by 19.6% per decade of r/v (95% CI
  15.0–24.1); von Reyn 2014's short-mode fraction falls by 19.3%. RMSE 0.090 (0.044 without
  r/v 8 and 14).
- **Size-threshold law holds.** First GF spike times fit a constant angular threshold plus a
  fixed delay: 45°, 5 ms, R² 0.79, n = 335. Von Reyn 2014 report a constant threshold per
  escape mode; our earlier extraction gives about 40° (weakly constrained).
- **Responses are loom-locked, not noise.**
  - Zero GF spikes in the 400 ms before any loom (1,500 trials).
  - 99–100% of first spikes come before the loom stops.
  - First spikes cluster at the noise-free voltage peak, against 11–26% expected if uniform:
    62–100% fall within ±50 ms (fast looms) or ±100 ms (slow looms).
  - The GF fires once per responding loom (at most 2 spikes per GF).
- **Not matched: r/v 8 vs 14.** Von Reyn's short-mode share drops from 0.37 to 0.24 between
  r/v 8 and 14. The model rises slightly. The GF's peak voltage is flat there in von Reyn's
  own 2017 model too, so a GF voltage readout can't produce the drop. It is plausibly the
  behavioural race with the slower, GF-independent long-mode takeoff (von Reyn 2014), which the
  model lacks.
- **Reproducibility against frozen M2:** two-proportion tests per speed (z = −0.44, 1.68,
  −0.81, −0.25, 0.01) and overall χ² 3.74 (5 df, p = 0.59). Not flagged.

![first spikes](figures/m3/first_spike_hist.png)

## E2: GF membrane potential (von Reyn et al. 2017)

![Vm traces](figures/m3/vm_traces.png)

| r/v (ms) | 10 | 20 | 40 | 80 |
|---|---|---|---|---|
| Peak, model / vR 2017 model (mV) | 2.97 / 3.25 | 2.82 / 3.17 | 2.30 / 2.36 | 1.58 / 1.81 |
| Peak time re collision, model / vR (ms) | −17 / −10 | −29 / −25 | −48 / −59 | −88 / −172 |
| RMSE (mV) | 0.59 | 0.54 | 0.46 | 0.37 |
| Post-stop 50–150 ms, model / vR (mV) | +0.04 / −0.63 | +0.04 / −0.63 | +0.03 / −0.63 | +0.02 / −0.63 |

- **Peak amplitudes** are within 0.1–0.35 mV of von Reyn's linear model and fall with r/v
  the same way.
- **Two shape gaps remain** (parked):
  1. No sustained hyperpolarisation after the loom stops. Von Reyn's model attributes it to
     inhibition growing with angular size. In the connectome, loom-driven inhibition onto the
     GF is small and fast (a copy of LC4), and no angular-size pathway exists up to 3 synapses
     upstream.
  2. Slow-loom peaks come too late (r/v 80: −88 vs −172 ms), because the model's size drive
     doesn't peak early.

## E3: silencing (von Reyn et al. 2017; Ache et al. 2019)

![silencing](figures/m3/silencing.png)

| Condition | r/v 8 | 14 | 40 | 70 | 140 |
|---|---|---|---|---|---|
| Control | 0.28 | 0.40 | 0.20 | 0.11 | 0.12 |
| LC4 silenced | 0.02 | 0.00 | 0.02 | 0.08 | 0.03 |
| LPLC2 silenced | 0.05 | 0.08 | 0.00 | 0.02 | 0.01 |
| GF silenced (outputs removed) | 0.28 | 0.36 | 0.25 | 0.16 | 0.09 |

- **The directions match the literature:** both LC4 and LPLC2 are needed for the GF response.
  Silencing LC4 removes the fast-loom response almost completely, consistent with LC4 carrying
  angular velocity.
- **Magnitudes aren't compared.** The papers' numbers weren't extracted (Ache 2019 is
  paywalled).
- **Silencing the GF removes every GF-driven output** (0 TTMn, PSI and DLMn spikes).

## E4: motor outputs (Tanouye & Wyman 1980; von Reyn 2014)

![latency](figures/m3/motor_latency.png)

- **Following:** TTMn and PSI follow 100% of GF spikes (367 spikes), and every DLMn target
  follows 100% of PSI spikes. In the fly this route follows 1:1.
- **Latency:** after the GF spike, TTMn and PSI fire 0.1 ms later (electrical) and DLMn 2.4 ms
  later. The fly's GF → DLM latency is about 1.25 ms. The model's uniform 1.8 ms chemical delay
  and τ_syn 5 / τ_m 20 ms kinetics set a floor (G7).
- **At rest:** 0 spikes from the GF, TTMn, PSI or DLMn (50 × 1 s).

## Not covered

- **Short vs long escape modes.** The long-mode pathway is GF-independent and not in the
  circuit; it's the likely cause of the r/v 8 vs 14 residual and needs the body (M4) or a
  non-GF route.
- **Klapoetke et al. 2017's negative controls** (receding loom, darkening without motion). The
  encoder gates the size pathway to expansion by construction, so these would test the
  encoder, not the connectome.

## Conclusion

On the speed trend, size threshold, silencing directions and motor following, the frozen model
reproduces the published escape-circuit behaviour. The rest is documented as known limitations:
- the r/v 8 vs 14 behavioural residual;
- the post-stop voltage shape;
- the GF → DLM timing floor;
- about 0.3× real-time speed.

M3's "done when" is met: config-driven, seeded, reproducible runs; metrics and plots; this
write-up.
