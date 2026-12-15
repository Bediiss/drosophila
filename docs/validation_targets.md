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

## 6. Visual projection neuron (VPN) types feeding the GF's inhibition (M2 step 1, 2026-12-14)

Purpose: decide which VPN types the inhibition expansion may drive with a loom, before the
subgraph is touched. Data: `scripts/m2_vpn_paths.py` (output in `data/runs/m2_vpn/`).

**Scope of the GF's inhibition.** Of 12,629 inhibitory synapses onto the GF, about 1,400
synapse-equivalents carry visual signal within two steps. The rest is mostly antennal
mechanosensory (Johnston's organ) and nerve-cord input, which a visual loom shouldn't drive.
The top 17 inhibitory types carry 70% of the visual part: SAD073, PVLP010, PVLP024, CB3513,
GNG300, CL038, LHAD1g1, SAD023, CL367, PVLP026, CB3544, PVLP100, PVLP027, PS001, PLP018,
PVLP017, SAD013.

### Classification

Classes: **loom (data)** = a published recording shows a loom response; **non-loom** =
published recordings show no loom response or a small-object/optic-flow preference (keep
silent); **unknown** = no loom data we could read. "Drive" = summed effective drive onto the
17 inhibitory types' cells (fraction of the target's input, summed over paths; LC4 = 2.92 for
scale). "Feedback" = synapses from the central-brain circuit (subgraph v1 plus 2-hop
intermediates) as % of the type's total input.

| Type | Cells | Drive (net inhib. / disinhib.) | Feedback | Class | Evidence |
|---|---|---|---|---|---|
| LC12 | 498 | 1.74 / 0.10 | 6.6% | **loom (data)**, also object motion; *updated below* | Object-motion detector, "mostly independent of size" (secondary summary of a UC eScholarship thesis, not verified). No loom data read. |
| LC17 | 353 | 0.04 / 0.09 (+0.08 sign 0) | 7.0% | **loom (data)**; *updated below* | No source read. |
| LC16 | 182 | 0.03 / **0.14** | 7.7% | **loom (data)** | Wu et al. 2016 Fig. 12D: dark-loom response, larger for slower looms (r/v 550 ms tested); GCaMP6m, 10 Hz. |
| LC18 | 208 | 0.52 / 0.01 | 3.8% | **non-loom** (confirmed below) | Klapoetke et al. 2022 abstract: detector for objects smaller than lens resolution. Full text paywalled; loom response not read. |
| LC11 | 143 | 0.13 / 0.05 | 1.2% | **non-loom** | Wu et al. 2016 Fig. 12D: no response to any loom; strong to a 9° spot. |
| LC15 | 126 | 0.16 / 0.03 | 2.5% | **non-loom** (confirmed below) | Bar/object-motion detector (same secondary summary as LC12, not verified). No loom data read. |
| LPLC1 | 134 | 0.05 / 0.02 | 1.8% | **loom (data)** | Tanaka & Clark 2022 Fig. 3B: responds vigorously to dark expanding disks; tuned to collision geometry. GCaMP6f per Results text (Methods may say jGCaMP7b; unverified). |
| LLPC1 | 285 | 0.12 / 0.10 | 1.4% | **unknown** | No source read. |
| LPC1 | 224 | **2.63** / 0.02 | 3.9% | **unknown** (optic flow) | Isaacson et al. 2023 (bioRxiv) abstract: detects translational optic flow, regulates forward walking. Loom response not stated. |
| *LC4 (ref.)* | 126 | 2.86 / 0.06 | 10.2% | in model | von Reyn 2017, Ache 2019 |
| *LPLC2 (ref.)* | 185 | 0.21 / 0.08 | 15.6% | in model | Klapoetke 2017, von Reyn 2017 |
| *LC6 (ref.)* | 124 | 0.01 / 0.00 | 1.3% | loom (data) | Wu et al. 2016 Fig. 12D; negligible drive onto these targets |

All nine types are predicted cholinergic (excitatory).

### Findings

- **The two strongest new drivers aren't loom detectors as far as we know.** LPC1 (2.63) and
  LC12 (1.74) together carry most of the new inhibitory drive. The literature describes them
  as an optic-flow detector and an object-motion detector, with no loom data that we could
  read. Under the "no assumed loom curve" rule they stay silent.
- **The loom-responsive new types add little inhibition.** LPLC1's drive is small (0.05).
  LC16's main route is **disinhibition** (0.14 against 0.03 net inhibition), so driving it
  would mostly *excite* the GF.
- **The routes are almost all direct (VPN → inhibitory GF input).** Intermediates missing from
  v1 carry at most 0.27 for any type. LC4 already drives these inhibitory types directly (2.81)
  in the current model.
- **Feedback onto the new VPN types is low,** at 1–8% of their input, against 10% (LC4) and
  16% (LPLC2). Treating them as feedforward population drives is justified.

### Calcium kinetics against GF electrophysiology

- The loom recordings above are calcium imaging: GCaMP6m at 10 Hz (Wu 2016) and GCaMP6f or
  jGCaMP7b (Tanaka & Clark 2022). The GF targets come from whole-cell recordings at 10–40 ms
  r/v.
- A 10° → 90° loom takes about 104 ms at r/v 10 ms and 417 ms at r/v 40 ms. That's about 1
  and 4 frames at 10 Hz, and shorter than the indicators' rise and decay times (tens to
  hundreds of ms; Chen et al. 2013, not yet checked against the paper). Wu 2016 tested
  r/v 550 ms only.
- **Handling:** calcium data is used **only for classification** (responds to looms or not,
  and the direction of any speed preference). It is never used for response time courses or
  latencies. A loom-class type gets its time course from an electrophysiology-measured shape
  (von Reyn 2017's LC4/LPLC2 components), tagged `assumed`, with a fitted gain. Deconvolving
  GCaMP traces isn't viable at one to four frames per loom.

### Gaps

- **Klapoetke et al. 2022 (Neuron 110:1700–1711)** imaged 10 LC glomeruli with looms and
  objects and most likely settles LC12, LC15, LC17 and LC18. Every open route we tried was
  blocked (paywall, cookie walls). Getting the paper is the single biggest improvement to this
  table.
- **LLPC1** and LC17: no recordings found.

### Update from open-access papers (2026-12-14, owner-suggested sources)

| Type | New class | Evidence |
|---|---|---|
| LC12 | **loom (data)**, and an object-motion detector | Turner et al. 2022 Fig. 5E: in the set of glomeruli responding to a dark looming spot (pan-glomerulus imaging; magnitude per glomerulus not given in the text). Städele et al. 2020: responds to small objects and bars, horizontal motion, amplitude flat with bar width (Fig. 6B), not direction-selective (Fig. 5A), bar responses suppressed by background motion (Fig. 7A). Cowley et al. 2024 imaged LC12 with looms at r/v 10–80 ms (Fig. 2); per-type result not yet read. |
| LC17 | **loom (data)** | Turner 2022 Fig. 5E (loom set); also in the small-object group (Fig. 5). Cowley 2024 imaged it with looms; result not yet read. |
| LC15 | **non-loom** | Turner 2022: not in the loom set, small-object group. Städele 2020 Fig. 6B: strongest for bars narrower than 8.8°, below half-maximum at ≥18°. |
| LC18 | **non-loom** | Turner 2022: not in the loom set, small-object group; strongly suppressed by natural images at all non-zero speeds (Fig. 7C). |
| LPC1 | **unknown, primary ablation candidate** | No loom data. Owner's hypothesis (not tested): the trailing edge of an expanding disc moves back-to-front, matching LPC1's translational optic-flow tuning (Isaacson 2023). |
| LLPC1 | unknown | Not in any of these papers. |
| LC16, LPLC1 | loom (data), confirmed | Also in Turner 2022's loom set (Fig. 5E). |

Kinetics of these sources: syt1-GCaMP6f at about 7 Hz (Turner 2022), GCaMP6f at 10 Hz
(Städele 2020), GCaMP6f at 50 Hz (Cowley 2024). The classification-only rule above still
applies. Cowley's 50 Hz recordings at r/v 10–80 ms are the closest to GF timescales and the
best candidate for time courses if Fig. 2 and Extended Data Fig. 7 are read.

**Consequence:** LC12 (drive 1.74, the largest missing type after LPC1) is loom-responsive, so
it becomes a measured, not assumed, candidate. LC17's drive is small. LPC1 stays the main
unknown.

Sources added:
- Turner MH, Krieger A, Pang MM, Clandinin TR (2022). Visual and motor signatures of
  locomotion dynamically shape a population code for feature detection in *Drosophila*.
  *eLife* 11:e82587. PMC9651947. **Verified (Results text through Fig. 9; Methods not read).**
- Cowley BR, Calhoun AJ, Rangarajan N, Ireland E, Turner MH, Pillow JW, Murthy M (2024).
  Mapping model units to visual neurons reveals population code for social behaviour.
  *Nature* 629:1100–1108. PMC11136655. **Verified (citation, methods; per-type loom results
  not read).**
- Städele C, Keleş MF, Mongeau JM, Frye MA (2020). Non-canonical receptive field properties
  and neuromodulation of feature detecting neurons in flies. *Curr Biol* 30(13):2508–2519.
  PMC7343589. **Verified (text).**

### Sources (verification status)

- Wu M, Nern A, Williamson WR, Morimoto MM, Reiser MB, Card GM, Rubin GM (2016). Visual
  projection neurons in the *Drosophila* lobula link feature detection to distinct behavioral
  programs. *eLife* 5:e21022. PMC5293491. **Verified (full text; figure images not read).**
- Tanaka R, Clark DA (2022). Neural mechanisms to exploit positional geometry for collision
  avoidance. *Curr Biol* 32(11):2357–2374.e6. doi:10.1016/j.cub.2022.04.023. PMC9177691.
  **Verified (Results text; Methods not read).**
- Klapoetke NC, Nern A, Rogers EM, Rubin GM, Reiser MB, Card GM (2022). A functionally ordered
  visual feature map in the *Drosophila* brain. *Neuron* 110(10):1700–1711.
  doi:10.1016/j.neuron.2022.02.013. **Verified (abstract only).**
- Isaacson M, Eliason J, Nern A, Rogers E, Lott G, Tabachnik T, Rowell W, Edwards A, Korff W,
  Rubin G, Branson K, Reiser M (2023). Small-field visual projection neurons detect
  translational optic flow and support walking control. *bioRxiv*
  doi:10.1101/2023.06.21.546024. **Verified (abstract only; preprint).**
- LC12/LC15 object-motion descriptions: UC eScholarship item 0z859782 (authors not readable).
  **Unverified** (secondary model summary of section titles).

## 7. M4 body targets: escape takeoff (2026-12-15)

| Target | Value | Source | Status |
|---|---|---|---|
| Short-mode escape duration (first wing motion → legs leave ground) | mean **5.4 ms**; short mode **< 7 ms** (boundary 6.87 ms) | von Reyn et al. 2014, Fig. 1b | verified (full text, M0) |
| GF → TTM muscle latency | **0.81 ± 0.07 ms** | von Reyn 2014 (citing earlier work) | verified (citation of earlier work) |
| GF → DLM muscle latency | **1.25 ± 0.10 ms** | von Reyn 2014 (citing earlier work) | verified (citation of earlier work) |
| Wings in short-mode escapes | raised > 45° in only 5.6% of short-mode escapes (long mode 94.4%) | von Reyn 2014 | verified (full text, M0) |
| Escape vs voluntary takeoff | escapes: wings pulled down, faster but tumbling flight, more leg power | Card & Dickinson 2008, *J Exp Biol* 211:341–353 | abstract only (full text unreachable, 403) |
| Escape takeoff speed | **0.48 m/s** (escape) vs 0.28 m/s (voluntary), attributed to Card & Dickinson 2008 | Das S, Patel Y, Wang K, Tower J (2026) *Insects* 17(6):624, PMC13299798, §2.6.2 | **attributed** (secondary source, verified; primary paper and thesis not read) |
| Upjump takeoff speed (not escapes) | about 610 mm/s, an *estimate* assuming a 45° jump angle | Zumstein et al., as cited by Das et al. 2026, §4.3 | verified as cited; the 45° is an assumption, not a measured escape angle |
| Escape launch angle; pitch at takeoff; peak accelerations | owner-supplied (about 45°; 39 of 43 head-up; 112 / 107 m/s²) | Card thesis (Caltech 2009, doi:10.7907/PR7S-Y618) | **not verified**: thesis PDF > 10 MB, not fetched |
| Jump direction | flies adjust posture about 200 ms before takeoff so that leg extension carries them away from the loom | Card & Dickinson 2008, *Curr Biol* 18:1300–1307 | verified (full text); not modelled (GF short mode has no planning) |
| GF-driven escapes are shorter | GF-driven (short-mode) escapes end sooner after a fast loom (r/v 10), which promotes survival | Chai et al. 2025, *Proc R Soc B* 292:20241724, PMC12115834 | verified (Results text; values in figures) |
| Left–right coupling in the GF system | GF–GCI ShakB(N+16) gap junctions "believed to synchronize" the GFs; weak contralateral GF dye coupling; PSI axons and TTMn medial dendrites synapse at the midline | Phelan et al. 2008, *Curr Biol* 18:1955–1960, PMC2663713 | verified (text, figure legends) |

## M2 final results, frozen baseline (2026-12-15)

Model: `configs/m2_baseline.yaml` (see STATUS, "M2 frozen baseline"). Earlier M2 rows below are
kept as history.

| Target | Source | Value | Model (frozen) | Met? |
|---|---|---|---|---|
| GF spike probability vs loom speed | vR 2014 Fig. 1f | 0.37 / 0.24 / 0.21 / 0.18 / 0.09 at r/v 8 / 14 / 40 / 70 / 140 | 0.29 / 0.34 / 0.23 / 0.12 / 0.12 (300 trials) | **trend yes; r/v 8 vs 14 no** |
| Speed trend (slope of short-mode % on log r/v) | vR 2014 Fig. 1f (refit) | −19.3%/decade | −17.7, 95% CI [−22.2, −13.4] | **yes** |
| Constant angular-size threshold | vR 2014 | about 40° | about 39° (offline fit, R² 0.69) | **yes (approx.)** |
| Silence LC4 → less GF response, mostly fast looms | vR 2017, Ache 2019 | direction | P 0.00–0.08 (control 0.12–0.46 at 100 trials) | **yes** |
| Silence LPLC2 → GF response mostly lost | Ache 2019 | direction | P 0.00–0.03 | **yes** |
| Silence GF → no GF-driven output | vR 2014 | no TTMn/DLM | 0 TTMn, PSI, DLMn spikes | **yes** |
| TTMn / DLM follow GF spikes | Tanouye & Wyman 1980 | 1:1 | 100% / 100% | **yes** |
| GF → DLM latency | vR 2014 (citing earlier work) | about 1.25 ms | 2.4 ms | **no** (delay floor, G7) |
| GF Vm peak (spikes blocked) | vR 2017 model | 3.20 / 3.31 / 2.36 mV at r/v 8 / 14 / 40 | 2.88 / 2.92 / 2.33 mV | **approx.** |
| Sustained post-stop Vm | vR 2017 model | −0.63 mV | +0.01 to +0.05 mV | **no** (parked) |
| Slow-loom Vm peak timing (r/v 80) | vR 2017 model | −172 ms re collision | −88 ms | **no** (parked) |

**Parked limitations** (not M2 blockers):
- r/v 8 vs 14: GF peak height is flat there in von Reyn's own model, so this is plausibly the
  race with the GF-independent long-mode pathway.
- Missing sustained size-dependent inhibition (post-stop Vm, slow-loom peak timing).
- Timing floor from the uniform delay and kinetics.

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
