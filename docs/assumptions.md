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
| C7 | **PSI → acetylcholine (+1)**, overriding `unclear` (confidence 0.37). This also makes PSI→GF feedback (94 synapses) excitatory. | literature: Allen & Murphey 2007; Gorczyca & Hall 1984 | `signs.nt_overrides` |
| C8 | A neuron's sign applies to all its outgoing chemical synapses (Dale's principle). Co-transmission is ignored. | **assumed** | `assign_nt()` |

## D. Electrical synapses (literature layer)

| # | Assumption | Basis | Where |
|---|---|---|---|
| D1 | GF → TTMn is a mixed synapse (gap junctions plus acetylcholine). An electrical edge links each GF to the TTMn on its own side. | literature: Blagburn et al. 1999; Allen & Murphey 2007; Phelan et al. 2008. Pairing measured (R→R 70 synapses, L→L 20) | `literature_edges` |
| D2 | GF → PSI is mixed (electrical plus chemical). Each GF is paired with the PSI on its own side. | literature: Blagburn et al. 1999; Tanouye & Wyman 1980. **Pairing assumed:** the chemical counts (3, 2, 9, 2) don't decide it. | `literature_edges` |
| D3 | GF ↔ GFC1–4 coupling (Kennedy & Broadie 2018) is **left out** until it's confirmed that the dataset's `GFC1`–`GFC4` are the same cells. | — | config comment |
| D4 | Electrical edges have no weight or sign in M0. Their conductance (and rectification, Phelan et al. 2008) becomes a model parameter in M1. | assumed | `edges.parquet` |
| D5 | Endpoints of electrical edges are always in the subgraph, whatever the synapse threshold. | assumed | ADR 0002 |

## E. Known issues in the data

- **Left/right asymmetry.** GF_L gets about 30% more attributed input than GF_R.
  `JO-B1_a` sends 518 synapses to GF_L and 27 to GF_R. GF_R→TTMn has 70 synapses, GF_L→TTMn
  only 20. `DNp11` gets GF input only from GF_L. Unresolved whether this is biology or
  uneven proofreading.
- `class` is almost always empty in this dataset. Use `superclass` and `subclass`.

## References

- Allen MJ, Murphey RK (2007). The chemical component of the mixed GF-TTMn synapse in
  *Drosophila melanogaster* uses acetylcholine as its neurotransmitter. *Eur J Neurosci*.
  PMC1974813.
- Blagburn JM, Alexopoulos H, Davies JA, Bacon JP (1999). Null mutation in *shaking-B*
  eliminates electrical, but not chemical, synapses in the *Drosophila* giant fiber system:
  a structural study. *J Comp Neurol* 404:449–458.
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
