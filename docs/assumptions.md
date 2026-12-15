# Modelling assumptions

Every choice below changes what the model can say. Each one is tagged with how it is
supported:

- **measured**: read directly from the connectome data.
- **literature**: taken from a cited paper.
- **assumed**: our modelling choice, to be tested by sensitivity runs.

Last updated 2026-12-10 (end of M0 task 6). The approval dates are the owner's.

## A. Data

| # | Assumption | Basis | Where |
|---|---|---|---|
| A1 | The dataset is **MaleCNS v1.0** (`male-cns:v1.0`, neuPrint server 1.9.8), one male animal. | measured | `neuprint_client.DATASET` |
| A2 | Only proofread **Neurons** are modelled. Unnamed fragments ("Segments") are dropped. They carry 14% of GF_R's and 17% of GF_L's input synapses. | measured (task 3) | `NeuprintSource` |
| A3 | Cell identities are the dataset's `type` strings, which we confirm by query, never assume. Lookalike names (`LC40`, `LPLC4`, …) are different types. | measured | `scripts/dnp01_*.py` |
| A4 | A connection's weight is its **synapse count** (neuPrint `weight` = postsynaptic sites). A global scale factor gets fitted in M1. | assumed (CLAUDE.md §3.4) | `edges.parquet` |
| A5 | The bulk flat files (`data/raw/male-cns-v1.0/`, generation-pinned) and neuPrint give identical connection weights, types and `consensusNt`. Checked for every Giant Fiber connection on 2026-12-10 (`scripts/check_bulk.py`). Either source can be used. | measured | `configs/male-cns-v1.0-manifest.json` |

## B. Which connections are kept

| # | Assumption | Basis | Where |
|---|---|---|---|
| B1 | A chemical connection counts only with **≥5 synapses**. On GF inputs this keeps 97.2% of synapses but 62% of connections. Approved 2026-12-10. | assumed, from task 3 data | `min_synapses` in the config |
| B2 | The subgraph is 1 hop upstream and 2 hops downstream of DNp01. Hops beyond the first keep only `vnc_motor` and `vnc_efferent` neurons (otherwise hop 2 adds ~6,600 neurons). This may miss interneurons involved in coordinated (long-mode) escape. | assumed | config; ADR 0002 |
| B3 | Every chemical connection **among** the selected neurons is kept (the induced subgraph), including recurrent ones within a layer. | assumed | ADR 0002 |

## C. Signs (approved 2026-12-10)

| # | Assumption | Basis | Where |
|---|---|---|---|
| C1 | The neurotransmitter label is `consensusNt`: the cell-type prediction, overridden by experimental ground truth where it exists. No further confidence cutoff. Its confidence is kept on every edge as `nt_confidence`. | literature (MaleCNS paper, PMC12636603) | `signs.label_column` |
| C2 | Acetylcholine → +1, GABA → −1. | literature (standard in fly CNS models) | `signs.nt_sign` |
| C3 | **Glutamate → −1.** Inhibitory through GluClα in the fly CNS, but context-dependent. Affects 5% of GF input synapses and 9% of its output. Planned sensitivity run in M2: glutamate = +1. | **assumed** | `signs.nt_sign` |
| C4 | Histamine → −1 (histamine-gated chloride channels). | **assumed** | `signs.nt_sign` |
| C5 | Dopamine, octopamine and serotonin → 0. They are neuromodulators, left out of fast dynamics. This differs from Shiu et al. 2024, who reportedly treated them as excitatory (to confirm in M1). | **assumed** | `signs.nt_sign` |
| C6 | `unclear` or missing → 0, unless a literature override exists. | **assumed** | `signs.default` |
| C7 | **PSI → acetylcholine (+1)**, overriding `unclear` (confidence 0.37). This also makes PSI→GF feedback excitatory (94 synapses in our subgraph, 95 in neuPrint, all in `LTct` in the thorax). **Reviewed 2026-12-13, kept.** Physiology supports a cholinergic PSI: PSI → DLMn transmission needs the nicotinic receptor Dα7 (Fayyazuddin et al. 2006). The connectome's synapse-level classifier disagrees (on PSI's 95 synapses onto the GF: ACh 0.09, histamine 0.34, serotonin 0.30), which isn't plausible for this cell, so it's not used. No study we found records PSI → GF feedback physiologically, so its strength is unvalidated. It doesn't cause the GF bursts (`scripts/m2_psi_loop.py`; STATUS.md, "PSI → GF review"). | literature: Allen & Murphey 2007; Gorczyca & Hall 1984; Fayyazuddin et al. 2006 | `signs.nt_overrides` |
| C8 | A neuron's sign applies to all its outgoing chemical synapses (Dale's principle). Co-transmission is ignored. | **assumed** | `assign_nt()` |

## D. Electrical synapses (literature layer)

| # | Assumption | Basis | Where |
|---|---|---|---|
| D1 | GF → TTMn is a mixed synapse (gap junctions plus acetylcholine). An electrical edge links each GF to the TTMn on its own side. | literature: Blagburn et al. 1999; Allen & Murphey 2007; Phelan et al. 2008. Pairing measured (R→R 70 synapses, L→L 20) | `literature_edges` |
| D2 | GF → PSI is mixed (electrical plus chemical). Each GF is paired with the PSI on its own side. | literature: Blagburn et al. 1999; Tanouye & Wyman 1980. **Pairing assumed:** the chemical counts (3, 2, 9, 2) don't decide it. | `literature_edges` |
| D3 | GF ↔ GFC1–4 coupling (Kennedy & Broadie 2018) is **left out** until it's confirmed that the dataset's `GFC1`–`GFC4` are the same cells. | — | config comment |
| D4 | Electrical edges have no weight or sign. In the simulator (M1) they are symmetric couplings of strength k, **off by default and uncalibrated until M2**. Rectification (Phelan et al. 2008) is not modelled. Only `source: literature` edges with a citation are accepted. | assumed | `sim/network.py`, ADR 0003 |
| D5 | Endpoints of electrical edges are always in the subgraph, whatever the synapse threshold. | assumed | ADR 0002 |
| D6 | The **chemical** part of these mixed synapses is in the connectome: **GF→TTMn = 90 synapses** (GF_R→TTMn_R 70, GF_L→TTMn_L 20) and **GF→PSI = 16 synapses** (3, 2, 9 and 2 over the four GF/PSI pairs; only GF_L→PSI_L passes the ≥5 threshold). With gap junctions off, these are the GF's only drive onto TTMn and PSI, so the model underestimates it. | measured (MaleCNS v1.0, task 4; recorded at the owner's request, M1) | `scripts/dnp01_outputs.py` |

## E. Known issues in the data

- **Left/right asymmetry.** GF_L gets about 30% more attributed input than GF_R.
  `JO-B1_a` sends 518 synapses to GF_L and 27 to GF_R. GF_R→TTMn has 70 synapses, GF_L→TTMn
  only 20. `DNp11` gets GF input only from GF_L. Unresolved whether this is biology or
  uneven proofreading.
- `class` is almost always empty in this dataset. Use `superclass` and `subclass`.

## F. Simulator (M1; ADR 0003)

| # | Assumption | Basis | Where |
|---|---|---|---|
| F1 | Neuron model and constants are Shiu et al. 2024's: v_rest = v_reset = −52 mV, v_th = −45 mV, τ_m = 20 ms, τ_syn = 5 ms, refractory 2.2 ms, delay 1.8 ms, w_syn = 0.275 mV per synapse, dt = 0.1 ms. | literature (their `model.py` at 91bdd1e, which cites the sources for each constant) | `sim/lif.py` `LIFParams` |
| F2 | **Input that arrives while a neuron is refractory is lost**, not stored. This reproduces Brian2's behaviour in the reference model (conditional writes on `unless refractory` variables). It is a simulator detail, not a stated modelling choice. Revisit in M2. | assumed (matches reference) | `sim/lif.py`, ADR 0003 |
| F3 | Stimulated ("Poisson") neurons have no refractory period, and each input event adds 68.75 mV straight to v, so it usually fires the neuron on the next step. | literature (reference model) | `LIFNetwork.run` |
| F4 | Silencing a neuron removes its synaptic output. The neuron itself keeps spiking. | literature (reference model) | `LIFNetwork.run(silenced=…)` |
| F5 | Electrical synapses are a symmetric coupling k, **off by default and uncalibrated until M2** (see D4). | assumed | `sim/network.py` |

## G. Looming stimulus and encoder (M2)

| # | Assumption | Basis | Where |
|---|---|---|---|
| G1 | The loom is a dark disk expanding from 10° to 90°, then held, described by its r/v. This is the stimulus of the von Reyn 2017 model; von Reyn 2014's behaviour experiments may differ. | literature (ModelDB 230400) | `sim/stimulus.py`, `configs/m2_escape.yaml` |
| G2 | LC4 firing rate follows the shape of von Reyn 2017's velocity component. LPLC2 firing rate follows the shape of its size component, but only while the disk expands (Klapoetke 2017). Both are baseline-subtracted, rectified and scaled to a peak of 1. | literature (shapes); **assumed** (mapping a GF voltage component onto a population firing rate) | `sim/encoder.py` |
| G3 | **The two gains (peak rate per neuron) are free parameters.** First fit, to the voltage at r/v = 40 ms: LC4 0.15 Hz, LPLC2 0.6 Hz. **Revision (2026-12-12), with w_syn also fitted against voltage and spiking: w_syn 0.55 mV, LC4 0.105 Hz, LPLC2 0.15 Hz** (`data/runs/m2b`). These rates are far below how fast real looming-detector neurons fire. Together with w_syn = 0.275 mV, this suggests the GF is too sensitive to its ~11,000 LC4/LPLC2 synapses (see A4). | **assumed / fitted** (approved M2 decision 2) | `scripts/m2_calibrate.py` |
| G4 | Every LC4 neuron gets the same rate, and every LPLC2 neuron gets the same rate: a frontal loom seen by the whole population on both sides. Their retinotopy is ignored. | **assumed** | `experiments/loom.py` |
| G5 | Encoder delays are von Reyn's (10.8 ms and 11.9 ms) minus our 1.8 ms synaptic delay. | literature + **assumed** | `sim/encoder.py` |
| G6 | Electrical spike transmission: when the GF spikes, TTMn's and PSI's voltage jumps instantly by a fixed amount, in that direction only. It was set to the smallest value tested, **10 mV**, at which TTMn and PSI followed every GF spike within 0.5 ms (target from Tanouye & Wyman 1980, who report 1:1 following). Silencing a neuron also removes its electrical output. | **assumed / calibrated** | `sim/lif.py`, `scripts/m2_escape.py` |
| G8 | **P(GF spikes during a loom) stands in for von Reyn 2014's short-mode fraction.** Short-mode escapes are GF-driven, but the paper's denominator is flies that took off, not all loom presentations. | **assumed** | `scripts/m2_calibrate2.py` |
| G9 | **Inverse-filter encoder (revision 2):** LC rates = von Reyn's components passed through the inverse of the GF's synaptic filter (τ_m 20, τ_syn 5 ms), after a fixed 1 ms Gaussian smoothing, clipped at 0. Fit: w_syn 0.55 mV, LC4 0.075 Hz, LPLC2 0.15 Hz. Clipping means rates can't produce the falling phase of the voltage. | **assumed** (no free parameters added) | `sim/encoder.py`, `data/runs/m2c` |
| G10 | **In-degree weight normalisation (2026-12-14, ADR 0005):** w = sign × count × w_syn × N_ref / (N_in,full + N0), w_syn pinned at 0.275 mV (Shiu), N_ref 730 and N0 311 (central-brain median and P10 of full-CNS in-degree, body-stats `post`, all incoming chemical synapses at confidence ≥ 0.5). LC4/LPLC2 rates of "tens of Hz, several spikes per cell per loom" are an owner-stated assumption, not a measurement (Ache 2019 recorded the GF, not LC4). Encoder: regularised NNLS deconvolution (second-difference penalty 0.1, 1 ms bins) replaces the clipped analytic inverse. | **assumed** | `sim/network.py`, `sim/encoder.py`, `configs/m2_gate.yaml` |
| G11 | **Background input (2026-12-14, ADR 0006):** central interneurons (536 of 1,099 v1 cells; never the GF, LC4/LPLC2, sensory or motor/efferent cells) get an Ornstein–Uhlenbeck current (τ 5 ms) with two global parameters, mean depolarisation μ_V and free-membrane voltage SD σ_V, standing in for the 89–95% of their input that lies outside v1. Gaussian diffusion approximation; no loom signal; I_bg keeps evolving while a cell is refractory. | **assumed** | `sim/lif.py` (`Background`), `experiments/loom.py` (`background_targets`) |
| G12 | **GF spike readout (2026-12-15, ADR 0007):** the GF alone has threshold 4.0 mV above rest (others 7.0, Shiu) and its own OU noise (mean 0, free-membrane SD 0.9 mV, τ 5 ms), standing in for soma attenuation in von Reyn's recordings and for unmodelled fluctuations. Chosen by an exact offline sweep against von Reyn 2014's speed trend with a ≤ 1% pre-loom false-alarm gate. No interneuron background in the active baseline. | **assumed / fitted** | `sim/lif.py` (`v_th_mv`), `experiments/loom.py` (`gf_readout`) |
| G13 | **PSI → DLMn calibrated (2026-12-15, ADR 0008):** each chemical PSI → DLMn connection has a fixed weight , **frozen at 300 mV** (owner, 2026-12-15; the smallest-weight rule gave 50 mV), outside in-degree normalisation, so DLMn follow GF → PSI spikes 1:1 with no bursting (Tanouye & Wyman 1980). With the uniform delay and kinetics the GF → DLMn latency is 2.4 ms (7.2 ms at 50 mV) against about 1.25 ms in the fly. | **assumed / calibrated** | `sim/network.py` (`fixed_chemical_mv`), `configs/m2_psi_dlmn.yaml` |
| G14 | **Body coupling (M4, ADR 0010):** the first TTMn spike on either side extends both middle legs (coupled, main; literal one-sided = sensitivity) after 0.71 ms (GF → TTM 0.81 ms, von Reyn 2014, minus the model's 0.1 ms); jump gain 3,000 and torque limit 300 µN·mm calibrated to von Reyn 2014's 5.4 ms short-mode duration. The first DLMn spike switches on an upward thorax force of 1 body weight after 0.71 ms (wings not modelled). Coupled mode stands in for electrical left–right paths missing from the EM connectome (GF–GCI ShakB junctions, PSI–TTMn midline contacts; Phelan et al. 2008). | **assumed / calibrated** | `body/takeoff.py`, `configs/m4_body.yaml` |
| G15 | **Closed loop (M4 step 3, ADR 0012):** a causal encoder replaces the frozen NNLS one in the loop. It uses the same von Reyn 2017 shapes, delays and 15/10 Hz gains, one-sided 1 ms smoothing and the leak-only inverse r = y + τm dy/dt, with no refit. θ is the disc's live angular extent along the meridian through the eye (2 atan(r/d) on the axis), capped at 90° for the encoder only; the disc moves on to collision. The body joins at the first motor spike. Before that the fly stands in its settled pose, because the simulated standing fly creeps forward about 0.46 mm/s (no leg adhesion), a body artefact. | **assumed** | `sim/encoder.py` (`CausalLoomEncoder`), `body/closed_loop.py` |
| G16 | **3D arena, phase 1 (ADR 0013):** tarsal adhesion, gain 10 µN per leg, on while standing and released at the TTM onset (stops the 0.46 mm/s creep; jump 4.89–4.99 ms, 418 mm/s). The threat is a kinematic sphere aimed at the standing eye (level, or diving at 30° or 60°), passing through the ground. The encoder sees its exact projection, 2 arcsin(r/D) from the live eye, capped at 90°. Contact is the exact geometric sphere-to-fly-geom distance; escape = no contact. Valid only for frontal and dorsal-frontal threats, because every LC4/LPLC2 cell gets one shared rate. | **assumed** | `body/threat3d.py`, `body/arena.py`, `configs/threat3d_phase1.yaml` |
| G17 | **3D phase 2 scenes (ADR 0014):** 12 mm perch (narrow ledge); 30° slope with the fly facing downhill; translucent ceiling 6.5 mm above the perch; rolling sphere with its centre at z = r. Boxes collide with the fly using the ground's contact parameters. Liftoff and landing with surfaces = any substrate contact; ceiling contacts are logged separately. The kinematic sphere passes through the substrate near contact. | **assumed** | `body/scenes.py`, `body/arena.py`, `configs/threat3d_phase2.yaml` |
| G7 | All chemical synapses keep Shiu's single 1.8 ms delay. That can't reproduce the GF → DLM muscle latency of 1.25 ms (von Reyn 2014, citing earlier work): PSI → DLMn alone takes 1.8 ms. | **assumed** (known conflict) | `sim/lif.py` |

## References

- Allen MJ, Murphey RK (2007). The chemical component of the mixed GF-TTMn synapse in
  *Drosophila melanogaster* uses acetylcholine as its neurotransmitter. *Eur J Neurosci*.
  PMC1974813.
- Blagburn JM, Alexopoulos H, Davies JA, Bacon JP (1999). Null mutation in *shaking-B*
  eliminates electrical, but not chemical, synapses in the *Drosophila* giant fiber system:
  a structural study. *J Comp Neurol* 404:449–458.
- Fayyazuddin A, Zaheer MA, Hiesinger PR, Bellen HJ (2006). The nicotinic acetylcholine
  receptor Dα7 is required for an escape behavior in *Drosophila*. *PLoS Biol* 4(3):e63.
  PMC1382016.
- Gorczyca M, Hall JC (1984). Identification of a cholinergic synapse in the giant fiber
  pathway of *Drosophila* using conditional mutations of acetylcholine synthesis.
  *J Neurogenet*. (Verified from its title, abstract and the citing paper only.)
- Kennedy T, Broadie K (2018). Newly identified electrically coupled neurons support
  development of the *Drosophila* giant fiber model circuit. *eNeuro* 5(6).
  doi:10.1523/ENEURO.0346-18.2018.
- Phelan P, et al. (2008). Molecular mechanism of rectification at identified electrical
  synapses in the *Drosophila* giant fiber system. *Curr Biol* 18(24):1955–1960. PMC2663713.
- Tanouye MA, Wyman RJ (1980). Motor outputs of giant nerve fiber in *Drosophila*.
  *J Neurophysiol* 44:405–421. (Verified from the abstract and secondary citations only.)
- MaleCNS paper: "Sexual dimorphism in the complete connectome of the *Drosophila* male
  central nervous system", *Cell* (2026). PMC12636603. (Defines `consensusNt`.)
