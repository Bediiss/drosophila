# Validation targets

What the model must reproduce, with the published numbers and where they come from. Write
targets here **before** tuning anything (CLAUDE.md §5).

Each entry has a verification status:

- **verified (full text):** read in the paper itself.
- **verified (code):** read in the authors' released code.
- **verified (abstract):** only the abstract or highlights were read. Numbers must be
  extracted from the full text before use.
- **TODO:** not yet extracted.

Started 2026-12-10 (M0 task 7).

---

## 1. von Reyn et al. 2014: two escape modes (verified, full text)

von Reyn CR, Breads P, Peek MY, et al. (2014). A spike-timing mechanism for action selection.
*Nat Neurosci* 17:962–970. doi:10.1038/nn.3741.

**Stimulus:** a looming disk described by its size-to-speed ratio **r/v** (object half-width ÷
approach speed). The same r/v gives the same retinal expansion over time. Values used:
r/v = 8, 14, 40, 70 and 140 ms. The stimulus theoretically reaches 180° at contact.

**What was measured:** escape duration, the time from first wing motion until the legs leave
the ground, filmed at 6,000 frames per second.

| Target | Value | Source in paper |
|---|---|---|
| Escape duration is bimodal | short mode µ ≈ **5.4 ms**, long mode µ ≈ **13.2 ms** | Results, Fig. 1b |
| Mode boundary | **7 ms** (relative minimum of a Gaussian mixture fit: 6.87 ms) | Fig. 1 legend |
| Wing elevation | long mode: 94.4% raise wings >45° (n = 355); short mode: 5.6% (n = 95) | Results |
| Speed dependence | short-mode fraction rises as r/v falls; linear in log(r/v), slope −19.27, R² = 0.903 (n = 108, 115, 202, 133, 102 for r/v = 8, 14, 40, 70, 140 ms) | Fig. 1f legend |
| **Short-mode % per r/v** (read exactly from the figure's vector points) | r/v 8: **36.8%**, 14: **24.1%**, 40: **21.0%**, 70: **17.8%**, 140: **8.5%**. A refit gives a slope of −19.29%/decade and R² 0.903, matching the legend, so the slope is per log₁₀ unit. | Fig. 1f (digitized 2026-12-12) |
| **GF silenced (Kir2.1)** | takeoff **rate unchanged** (r/v = 40 ms, χ² P = 0.196); takeoff **timing unchanged**; **short mode eliminated** (no escape <7 ms; n = 218) | Fig. 2c–e |
| **GF activated (CsChrimson)** | produces only short-mode escapes | Fig. 2 legend |
| Estimated neural delay to takeoff (size-threshold model) | short **30.1 ms**, long **45.7 ms**, GF-silenced **44.5 ms** | Results, Fig. 5 |
| Estimated neural delay to wing elevation | short 24.6, long 31.7, GF-silenced 28.6 ms | Results, Fig. 5 |
| Angular size threshold | constant across r/v within each mode; **higher for the GF (short) pathway** than for long or GF-silenced escapes | Fig. 5b |
| GF → muscle latency | TTM 0.81 ± 0.07 ms, DLM 1.25 ± 0.10 ms (cited from earlier work, ref. 18) | Results |

**Model reading:** two parallel circuits. The GF pathway has a higher angular-size threshold
but a shorter delay; the non-GF pathway drives wing elevation, then takeoff. Which fires first
selects the mode.

**M2 targets derived from this:**
- With the GF silenced in the model, GF-driven output must be 0. The fly-level "short-mode
  probability" goes to 0 (needs M4, or a proxy for the non-GF pathway, which this subgraph
  doesn't contain yet).
- GF spike time should follow a size-threshold law: spike time ≈ time at which the angle
  crosses θ_GF, plus a constant delay. Check across r/v = 8–140 ms that the implied threshold
  is roughly constant.

## 2. von Reyn et al. 2017: LC4 and LPLC2 feature integration (verified, abstract)

von Reyn CR, et al. (2017). Feature integration drives probabilistic
behavior in the *Drosophila* escape response. *Neuron* 94:1190–1204.
doi:10.1016/j.neuron.2017.05.036. A model is on ModelDB (accession 230400).

- The GF's looming response integrates **angular velocity** (from LC4) and **angular size**
  (from LPLC2 / other lobula columnar input). Both synapse directly onto the GF.
- The ModelDB entry describes a four-component GF model: two excitatory (size, velocity) and
  two inhibitory.
- Integration in the GF sets the **probability** of short versus long escape.
- **TODO (before M2):** extract the component shapes and parameters from the full text or the
  ModelDB code, and the effect of silencing LC4.

## 3. Ache et al. 2019: size and velocity encoding (verified, abstract)

Ache JM, et al. (2019). Neural basis for looming size and velocity
encoding in the *Drosophila* giant fiber escape pathway. *Curr Biol* 29(6):1073–1081.e4.

- **LPLC2 provides the entire size component** of the GF looming response. Silencing LPLC2
  removes the size component in GF patch-clamp recordings and leaves only the velocity component.
- **LC4 provides the velocity component.**
- **GF model:** a linear function of angular velocity (LC4) plus a Gaussian function of
  angular size (LPLC2) reproduces GF looming responses and predicts the time of the peak response.
- **This is the basis for the synthetic encoder** (CLAUDE.md §2).
  **TODO (before M2):** extract the fitted coefficients (velocity gain, Gaussian centre and
  width) and the GF membrane-potential traces to compare against.
- Connectome check (ours, task 3): LC4 (6,362 synapses) and LPLC2 (4,862) are the top two GF
  inputs in MaleCNS. This is consistent with both pathways being direct.

## 4. Klapoetke et al. 2017: LPLC2 looming selectivity (verified, abstract)

Klapoetke NC, Nern A, Peek MY, et al. (2017). Ultra-selective looming detection from radial
motion opponency. *Nature* 551:237–241. doi:10.1038/nature24626. PMC7457385.

- LPLC2 responds strongly to **outward (expanding) motion** from its receptive-field centre.
  Its four dendritic arms sit in the four T4/T5 layers, each along that layer's preferred direction.
- **No response** to wide-field motion, receding dark looms, or luminance-matched darkening
  without motion.
- Optogenetic activation of LPLC2 causes **immediate jumping**.
- **Use:** the synthetic encoder must give LPLC2 ≈ 0 for non-looming controls (receding,
  darkening, wide-field). That gives a negative-control stimulus set for M2.

## 5. Shiu et al. 2024: whole-brain LIF model, our M1 baseline (verified, code and paper)

Shiu PK, et al. (2024). A *Drosophila* computational brain model reveals
sensorimotor processing. *Nature* 634:210–219. doi:10.1038/s41586-024-07763-9.
Code: https://github.com/philshiu/Drosophila_brain_model (`model.py`, `main` branch).

LIF parameters, read verbatim from `default_params` in `model.py`:

| Parameter | Value |
|---|---|
| Resting potential `v_0` | −52 mV |
| Reset potential `v_rst` | −52 mV |
| Threshold `v_th` | −45 mV |
| Membrane time constant `t_mbr` | 20 ms |
| Synaptic time constant `tau` | 5 ms |
| Refractory period `t_rfc` | 2.2 ms |
| Synaptic delay `t_dly` | 1.8 ms |
| Weight per synapse `w_syn` | 0.275 mV (the single free parameter) |
| Poisson input rate `r_poi` | 150 Hz default (scaled by `f_poi` = 250) |
| Trial length, trials | 1,000 ms, 30 runs |
| Timestep | not set in `model.py`, so Brian2's default applies |

- **Equations:** `dv/dt = (v_0 − v + g) / t_mbr` and `dg/dt = −g / tau`. A presynaptic spike
  adds `w` to `g`. Weight = signed synapse count × `w_syn`.
- **Signs** (paper Methods, via a summary of the page). Not needed for M1, since their
  connectivity file already carries signed counts; check the full text before relying on it:
  glutamate is inhibitory by default; dopamine, octopamine and serotonin are **excitatory**.
  This differs from our assumption C5 (`docs/assumptions.md`).
- **How `w_syn` was set** (summary of Methods; confirm at M1): sugar-receptor activation at
  100 Hz gives about 80% of maximal MN9 firing.
- **Headline result:** "the computational model can predict the activation phenotypes of a
  non-biased sample of cell types at greater than 90% accuracy" (paper Results).
- **M1 target, met on 2026-12-11:** the sugar-receptor → MN9 result, reproduced on FlyWire
  630 with their code (Brian2 2.9.0) and with our PyTorch LIF. MN9 rates:
  - 200 Hz stimulation: authors' stored 93.3 Hz, Brian2 rerun 94.2 Hz, ours 93.6 Hz;
  - 100 Hz stimulation: 67.0 / 66.8 / 67.6 Hz;
  - per-neuron rates correlate at r ≥ 0.999 between any two of the three.

  Details are in `docs/STATUS.md` (M1) and `data/reference/comparison.json`. The paper's own
  shuffled-connectome control was not re-run.

---

## M2 results against these targets (2026-12-11)

Full numbers are in `docs/STATUS.md` (M2) and `data/runs/m2/summary.json`.

| Target | Source | Result | Pass? |
|---|---|---|---|
| GF voltage matches von Reyn 2017 at the fitting speed | vR 2017 | r = 0.89; peak 1.85 vs 2.36 mV; peak time within 5 ms | fitted, not a test |
| Same, at held-out speeds (10, 20, 80 ms) | vR 2017 | r = 0.76–0.92; **speed dependence reversed**; fast-loom peaks 10 ms late | **no** |
| Inhibition below rest after the loom | vR 2017 | absent | **no** |
| GF spikes more often for faster looms | vR 2014 | P(GF) 0.03 → 0.23 from fast to slow, **reversed**; rare overall | **no** |
| Constant angular threshold plus a fixed delay | vR 2014 | about 40° and 6 ms, R² 0.86, from 15 spikes | weak |
| Silencing LPLC2 removes the size component | Ache 2019 | GF voltage peak falls 80–90% at every speed | **yes** (direction) |
| Silencing LC4 removes velocity drive | vR 2017, Ache 2019 | peak falls about 27% for fast looms, unchanged for slow | **yes** (direction) |
| Silencing the GF removes GF-driven output | vR 2014 | TTMn and PSI: no spikes | **yes** |
| GF → TTM follows 1:1 | Tanouye & Wyman 1980 | with a 10 mV electrical jump; impossible without it | calibrated |
| GF → TTM 0.81 ms, GF → DLM 1.25 ms | vR 2014 (cited) | DLM latency unreachable (1.8 ms chemical delay); DLMn never fire | **no** |
| No LPLC2 drive for receding looms | Klapoetke 2017 | built into the encoder (G2), so not a test | n/a |

**Revision 2026-12-12** (w_syn fitted too, `data/runs/m2b`):
- **Spiking:** P(GF) 0.17 / 0.07 / 0.20 / 0.17 / 0.27 against 0.37 / 0.24 / 0.21 / 0.18 / 0.09.
  **Still reversed.**
- **Held-out voltage:** r = 0.77 and 0.81.
- **DLMn now fire**, and all silencing directions still hold.
- **The reversal is traced to the encoder:** our GF's membrane smooths away the brief size
  signal of fast looms (see STATUS).

**Revision 2 (inverse-filter encoder, `data/runs/m2c`):**
- **Spiking:** P(GF) 0.27 / 0.10 / 0.27 / 0.13 / 0.27 against 0.37 / 0.24 / 0.21 / 0.18 / 0.09.
  **Flat, not reversed.** RMSE 0.117.
- **Voltage peaks 20–114 ms late,** because no inhibition is available to shape the falling
  phase.
- **Silencing directions hold.**
- **Rare GF bursts** (about 1% of trials) through excitatory feedback loops.

## Metrics for M2 (CLAUDE.md §5)

| Metric | Definition | Target / expected direction |
|---|---|---|
| GF spike probability | fraction of trials with ≥1 GF spike for each r/v | increases as r/v falls (faster looms) |
| GF spike latency | time from stimulus onset to first GF spike | consistent with a constant angular-size threshold plus a fixed delay (von Reyn 2014) |
| TTMn / DLMn output | spikes in TTMn and DLMn (via PSI) after a GF spike | present when GF spikes; TTMn before DLMn (0.81 vs 1.25 ms in the fly) |
| Silence LPLC2 | | size component lost; GF response driven by velocity only (Ache 2019) |
| Silence LC4 | | velocity component lost (von Reyn 2017, Ache 2019); TODO: magnitude |
| Silence GF | | no GF-driven output (von Reyn 2014) |
| Negative controls | receding loom, darkening without motion | no LPLC2 drive, so GF should not spike (Klapoetke 2017) |
| Glutamate sign | re-run with glutamate = +1 | report the change; conclusions should not flip |
