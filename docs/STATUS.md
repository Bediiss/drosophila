# Project status and handoff

Last updated: 2026-12-15. Read this together with `CLAUDE.md` (the project brief) and
the ADRs in `docs/decisions/` before starting work.

## Where we are

**Milestone M1 (baseline simulator) is complete** (2026-12-11). Both items in its "done when"
are met:

- **One published result reproduced:** Shiu et al. 2024's sugar-receptor → MN9 result
  (FlyWire 630), with their own Brian2 code and then with our PyTorch simulator. The criteria
  pass (see "M1" below).
- **Our PyTorch LIF runs on the M0 subgraph,** with unit tests, deterministically.

**M2 (escape experiment) is complete and its baseline is frozen** (2026-12-15). Synthetic
looming input drives GF spiking; silencing LC4, LPLC2 or the GF changes the output in the
literature-predicted direction; and GF spike probability now falls with loom speed as in von
Reyn 2014 (−17.7%/decade, 95% CI [−22.2, −13.4], target −19.3). The frozen model is
`configs/m2_baseline.yaml` (`experiments.baseline.load_baseline`). See "M2 frozen baseline"
below.

**M3 (experiment runner + report) is complete** (2026-12-15). `scripts/m3_run.py` runs the
seeded, config-driven suite on the frozen model (334 s on 6 workers). It writes trial-level data,
including per-trial output spikes for M4 (`docs/m3_outputs.md`), plus figures and a report.
The write-up against the papers is `docs/m3_writeup.md`. **Next: propose the M4 plan.**

**Milestone M0 (data access and circuit extraction) is complete** (2026-12-10). Every item in
its "done when" is met:

- Bulk data downloaded via script: `scripts/download_data.py`, pinned and MD5-verified.
- DNp01 inputs queried.
- LC4 and LPLC2 confirmed as the #1 and #2 inputs.
- The escape subgraph extracted to Parquet and plotted.

CI runs ruff and the offline tests.

## Product goal (from the owner, 2026-12-12)

The long-term aim is an accurate virtual fly that works well in a **3D environment alongside
other simulated beings**: "gamey but scientific". You can follow its brain and **see it light up
in real time** as it sees threats. This makes two technical goals that are tracked from now on:

- **Real-time speed.** Measured 2026-12-12: one fly (1,099 neurons) runs at **0.3× real time**
  (3.3 s of wall time per simulated second). Extra threads don't help, because the cost is Python
  overhead in each of the 10,000 tiny steps per second. Fix it after M4, with a benchmark.
- **A live 3D brain view.** The simulator stays headless and streams its activity to a separate
  view (CLAUDE.md §8). Planned after M4, with the game layers from CLAUDE.md after that.

## Done

| Commit | What |
|---|---|
| `38ceb82` | Project setup with uv: Python 3.11 pinned, `uv.lock` committed, ruff, pytest, Apache-2.0 `LICENSE`, README with the scientific caveats and the Janelia FlyEM data attribution, `.gitignore` (excludes `data/` and `.env`), and `.gitattributes` (LF line endings). |
| `8f9a8e6` | `src/drosophila/connectome/neuprint_client.py`: `get_client()`, plus `DATASET = "male-cns:v1.0"`. `connectome/cache.py`: a Parquet cache of query results. Offline tests, plus one live test marked `network`. |
| `438a65f` | `scripts/check_neuprint.py`: checks the dataset is on the server, prints the server version, dataset and query date, fetches DNp01, and lists the annotation columns. |
| `c13f189` | ADR `docs/decisions/0001-tooling.md`. |

To check the setup: `uv sync`, then `uv run ruff check .`, `uv run pytest` (6 offline tests pass),
`uv run pytest -m network` (1 live test passes, needs the token), and
`uv run python scripts/check_neuprint.py`.

### Facts confirmed from the data (2026-12-10)

- The neuPrint server is at version 1.9.8, and `male-cns:v1.0` is available.
- **DNp01 (Giant Fiber) has 2 neurons, both `Traced`:**
  - bodyId `10001`, instance `DNp01(GF)_R`
  - bodyId `10010`, instance `DNp01(GF)_L`
- Each neuron has 53 annotation columns. These matter for the next tasks:
  - **Neurotransmitter:** `predictedNt` and `predictedNtConfidence` (per neuron),
    `celltypePredictedNt` and `celltypePredictedNtConfidence` (per cell type),
    `consensusNt`, `totalNtPredictions` and `celltypeTotalNtPredictions`.
  - **Cell class:** `superclass`, `class` and `subclass`. Use these to find motor neurons
    rather than guessing names.
  - **Cross-links to other datasets:** `mancType` and `mancBodyid` (MANC, a nerve-cord
    connectome), `flywireType` (FlyWire), `hemibrainType`, `vfbId` (Virtual Fly Brain) and `synonyms`.
  - **Body side and nerves:** `somaSide`, `rootSide`, `entryNerve`, `exitNerve`,
    `inputRois` and `outputRois`.

### Task 3: inputs to DNp01 (2026-12-10)

Run with `uv run python scripts/dnp01_inputs.py`. The aggregation code is in
`connectome/partners.py`, with offline tests in `tests/test_partners.py`.

- **Coverage:** 86.4% of GF_R's input synapses (16,054 of 18,582) and 83.3% of GF_L's
  (20,727 of 24,896) come from named Neurons. The rest come from small unproofread fragments
  ("Segments", about 1.5 synapses each) that have no type, so they can't be attributed.
- **Exact type strings confirmed:** `LC4` (126 neurons in the dataset) and `LPLC2` (185).
  The similar-looking types `LC40`, `LC41`, `LC43`, `LC44`, `LC46b` and `LPLC4` are different
  cell types. Never match these by substring.
- **LC4 ranks #1 and LPLC2 ranks #2** of 454 upstream types. LC4 has 6,362 synapses (17.3% of
  the attributed input) and LPLC2 has 4,862 (13.2%). Every LC4 and LPLC2 neuron in the dataset
  synapses onto the Giant Fiber. Ranks #3–6 are DNp70, PVLP122, SAD064 and SAD073, each about 3–4%.
- **Left/right asymmetry:** GF_L receives about 30% more attributed input than GF_R.
  `JO-B1_a` (Johnston's organ mechanosensory neurons) sends 518 synapses to GF_L and only 27 to
  GF_R. This may be biology or uneven proofreading; it's unresolved. Keep it in mind for the
  symmetry checks.
- **Synapse-threshold numbers** for the 1,465 neuron→GF connections:

  | min synapses per connection | connections kept | synapses kept |
  |---|---|---|
  | 1 | 100% | 100% |
  | 3 | 72% | 98.5% |
  | 5 | 62% | 97.2% |
  | 10 | 50% | 93.9% |

  **Default: 5** (approved by the owner on 2026-12-10). It drops 38% of connections but only
  2.8% of synapses. It gets recorded in `docs/assumptions.md` at task 7.

### Task 4: outputs of DNp01 in the nerve cord (2026-12-10)

Run with `uv run python scripts/dnp01_outputs.py`. The VNC synapse count per connection comes
from `roi_weight()` in `connectome/partners.py`, which sums `conn_roiInfo` over the VNC's
primary ROIs.

- **The chemical output is small.** GF_R has 1,186 output synapses onto Neurons and GF_L has
  1,357, compared with 16–21k inputs. About 61% of each lies in the VNC; the rest is in the brain.
- **Exact type strings confirmed:** `TTMn` (2 neurons), `PSI` (2), `GFC1`–`GFC4`, `DLMn a, b`
  and `DLMn c-f`. These were found by `superclass` (`vnc_motor` / `vnc_efferent`), not guessed.
  `class` is almost always empty in this dataset; use `superclass` and `subclass`.
- **Top VNC targets by chemical synapses:** GFC2 (144), GFC4 (112), IN06B008 (101), GFC3 (97),
  TTMn (90). These are the GF's classic partners, so the chemical side of the circuit is present.
- **Motor and efferent targets:** `TTMn` (90 synapses; GF_R→TTMn 70, GF_L→TTMn 20), `PSI` (16)
  and `DVMn 1a-c` (4). DLM motor neurons get **no** direct GF synapses, as expected. They are
  reached through PSI, and PSI→DLMn is strong: 406 synapses onto `DLMn c-f` and 43 onto
  `DLMn a, b`.
- **Asymmetries to watch:** GF_R→TTMn has 70 synapses but GF_L→TTMn only 20. `DNp11` gets 65
  synapses, all from GF_L.

#### Known Giant Fiber electrical synapses (missing from the connectome)

EM connectomes show chemical synapses only. The GF's fast outputs are **mixed synapses**:
gap junctions (made of the innexin protein Shaking-B) sitting alongside cholinergic chemical
synapses. The connectome counts only the chemical part, so it **underestimates how strongly
the GF drives these targets**. Each of these becomes a `literature` edge with its citation in task 6.

| Connection | Electrical? | Evidence |
|---|---|---|
| GF → TTMn | Yes (mixed with ACh chemical) | Blagburn et al. 1999 (EM); Allen & Murphey 2007 (chemical part is ACh); Phelan et al. 2008 |
| GF → PSI | Yes (mixed) | Blagburn et al. 1999 (EM); Tanouye & Wyman 1980 (GF→PSI→DLMn, disynaptic) |
| GF ↔ GFC1–4 | Yes (dye-coupled) | Kennedy & Broadie 2018 |
| PSI → DLMn | Chemical | Tanouye & Wyman 1980. Present in the connectome (above). |

- Blagburn JM, Alexopoulos H, Davies JA, Bacon JP (1999). Null mutation in *shaking-B*
  eliminates electrical, but not chemical, synapses in the *Drosophila* giant fiber system:
  a structural study. *J Comp Neurol* 404:449–458.
- Allen MJ, Murphey RK (2007). The chemical component of the mixed GF-TTMn synapse in
  *Drosophila melanogaster* uses acetylcholine as its neurotransmitter. *Eur J Neurosci*.
  [PMC1974813](https://pmc.ncbi.nlm.nih.gov/articles/PMC1974813/)
- Phelan P, et al. (2008). Molecular mechanism of rectification at identified electrical
  synapses in the *Drosophila* giant fiber system. *Curr Biol* 18(24):1955–1960.
  [PMC2663713](https://pmc.ncbi.nlm.nih.gov/articles/PMC2663713/)
- Tanouye MA, Wyman RJ (1980). Motor outputs of giant nerve fiber in *Drosophila*.
  *J Neurophysiol* 44:405–421. *Verified from the abstract and secondary citations only.*
- Kennedy T, Broadie K (2018). Newly identified electrically coupled neurons support
  development of the *Drosophila* giant fiber model circuit. *eNeuro* 5(6),
  doi:10.1523/ENEURO.0346-18.2018. [PMC6325540](https://pmc.ncbi.nlm.nih.gov/articles/PMC6325540/)

**Unverified:** that the dataset's `GFC1`–`GFC4` are the same cells Kennedy & Broadie named.
The names match (and match MANC's `mancType`), but I haven't found a paper that confirms
the correspondence. Find one before adding GFC gap-junction edges.

**For task 5:** Allen & Murphey 2007 shows the GF itself is cholinergic. Check that the
dataset's NT prediction for DNp01 agrees.

### Task 5: neurotransmitter fields (2026-12-10)

Run with `uv run python scripts/dnp01_nt.py`, after the task 3 and 4 scripts. The helpers are
in `connectome/nt.py`, with offline tests in `tests/test_nt.py`. Covers 1,413 partner neurons
(inputs and outputs).

- **What `consensusNt` is:** the MaleCNS paper defines it as `celltypePredictedNt`, overridden
  where experimental ground truth exists for the cell type. Octopamine and serotonin are set to
  `unclear` because of thin validation data. The authors recommend it for most analyses
  ([MaleCNS paper, PMC12636603](https://pmc.ncbi.nlm.nih.gov/articles/PMC12636603/)).
  In our partners a handful of neurons still carry octopamine or serotonin in `consensusNt`;
  presumably these are ground-truth overrides, but that's unverified.
- **The columns mostly agree:** the three label columns agree on 97–98% of partners. Most
  disagreements are `consensusNt` either setting `unclear` where the prediction was serotonin
  (14 neurons), or resolving an `unclear` prediction to acetylcholine (16).
- **Confidence:** the median `celltypePredictedNtConfidence` is 0.94. Only 0.8% of partners are
  below 0.5 and 4.7% below 0.7. Neurons whose `consensusNt` is `unclear` have a median of 0.52,
  so `consensusNt` already filters out low-confidence types.
- **Literature cross-checks:**
  - DNp01 is `acetylcholine` (prediction confidence only 0.53), which agrees with Allen &
    Murphey 2007.
  - LC4, LPLC2 and GFC2–4 are acetylcholine with confidence ≥0.95.
  - TTMn is predicted histamine (0.52), but its `consensusNt` is glutamate. TTMn's output is
    to muscle, not to neurons, so this doesn't affect CNS signs.
- **GF synapses by partner `consensusNt`:**

  | | ACh | GABA | Glu | unclear | other |
  |---|---|---|---|---|---|
  | Inputs (partner → GF) | 63.8% | 30.4% | 5.2% | 0.5% | <0.1% |
  | Outputs (GF → partner) | 59.7% | 29.1% | 9.1% | 2.0% | <0.1% |

- **The one `unclear` type that matters is `PSI`** (confidence 0.37; 111 synapses with the GF).
  It's the only route to the flight-muscle motor neurons. Allen & Murphey 2007 state that PSI
  drives the DLM motor neurons through cholinergic synapses, citing Gorczyca & Hall 1984
  (*J Neurogenet*, "Identification of a cholinergic synapse in the giant fiber pathway of
  *Drosophila* using conditional mutations of acetylcholine synthesis"; verified from its
  title and abstract and the citing paper only).

#### Sign rule (approved by the owner on 2026-12-10)

1. **NT label:** use `consensusNt`. No extra confidence cutoff, because `consensusNt` already
   marks low-confidence types `unclear`. Keep `celltypePredictedNtConfidence` on every edge so
   sensitivity runs can filter on it later.
2. **NT → sign:**

   | NT | Sign | Basis |
   |---|---|---|
   | acetylcholine | +1 | Standard in fly CNS models |
   | gaba | −1 | Standard |
   | glutamate | −1 | **Assumption:** inhibitory through GluClα in the fly CNS, but context-dependent (CLAUDE.md §3). Shiu et al. 2024 also used inhibitory, per a review; confirm in their methods at M1. In M2, run a sensitivity check with glutamate = +1. |
   | histamine | −1 | **Assumption** (histamine-gated chloride channels). Affects 2 synapses here. |
   | dopamine, octopamine, serotonin | 0 | Neuromodulators, left out of fast LIF dynamics. **Differs from Shiu et al. 2024**, who reportedly treated them as excitatory. Affects 5 synapses here. |
   | unclear / missing | 0 | Unless a literature override exists. |

3. **Literature overrides:** `PSI` → acetylcholine (+1), citing Allen & Murphey 2007 and
   Gorczyca & Hall 1984.
4. **Provenance on every edge:** `nt`, `nt_source` (`connectome` for `consensusNt`,
   `literature` for an override), `sign`, and `sign_source` (`connectome` for ACh/GABA,
   `assumed` for glutamate, histamine and the zeroed classes). This sits alongside the edge's
   own `source` field from CLAUDE.md §3.

Implementation goes in task 6, in `connectome/subgraph.py`, with the table as YAML config.
It gets recorded in `docs/assumptions.md` at task 7.

### Task 6: subgraph extraction (2026-12-10)

Run with `uv run python scripts/extract_subgraph.py` (about 2 minutes), driven by
`configs/escape_subgraph.yaml`. Re-plot the saved tables without querying with `--plot-only`.
The code is in `connectome/subgraph.py` and `connectome/plot.py`, with offline tests on a toy
graph in `tests/test_subgraph.py` and `tests/test_plot.py`. The design choices are in
`docs/decisions/0002-subgraph-extraction.md`.

Output goes to `data/processed/escape_subgraph/` (not committed): `nodes.parquet`,
`edges.parquet`, `meta.json` (config, dataset, server version, query time, git commit,
counts) and `subgraph.png`.

- **Size:** 1,099 neurons of 332 cell types. That's 2 seeds, 810 inputs (hop 1), 117 outputs at
  hop 1 and 233 motor/efferent neurons at hop 2. There are 23,561 chemical connections (444,769
  synapses) and 4 literature electrical edges (GF_R→TTMn_R, GF_L→TTMn_L, GF_R→PSI_R, GF_L→PSI_L).
- **Signs of chemical connections:** 16,593 are +1, 6,913 are −1 and 55 are 0. 973 of them
  rest on an assumed mapping (mostly glutamate = −1).
- **The plot** shows the strongest cell types per hop: LC4 and LPLC2 dominate the inputs.
  Outputs reach the flight motor neurons through PSI (dashed electrical edge, then PSI→DLMn
  c-f with 406 synapses) and through the GFCs, and reach the jump muscle through TTMn.
- **Worth knowing:** PSI also sends 94 chemical synapses back to the GF. With the PSI
  acetylcholine override, those are +1 (excitatory feedback). This follows directly from the
  approved rule, but it is a consequence of an override, so keep an eye on it in M1.
- **Hop 2 is filtered to motor and efferent neurons.** Unfiltered, it would add about 6,600
  neurons (ADR 0002).

### Task 7: docs (2026-12-10)

- `docs/assumptions.md` lists every modelling assumption. Each is tagged measured,
  literature or assumed, with where it lives in code or config.
- `docs/validation_targets.md` covers the five papers:
  - **von Reyn 2014:** read in full. Short mode 5.4 ms and long mode 13.2 ms, split at 7 ms.
    GF silencing removes the short mode but not takeoff; neural delay to takeoff is 30.1 ms vs
    45.7 ms.
  - **Shiu 2024:** LIF parameters read verbatim from the authors' `model.py`: v_rest −52 mV,
    v_th −45 mV, τ_m 20 ms, τ_syn 5 ms, refractory 2.2 ms, delay 1.8 ms, w_syn 0.275 mV.
  - **von Reyn 2017, Ache 2019 and Klapoetke 2017:** abstract-level only. Their response-curve
    numbers are marked **TODO before M2**, since the synthetic encoder needs them.
- The README now points to the docs and the M0 scripts.

### Bulk data download (2026-12-10)

`scripts/download_data.py` downloads the files listed in `configs/male-cns-v1.0-manifest.json`
to `data/raw/male-cns-v1.0/` (gitignored). The manifest pins each file's GCS **generation**
and records its size and MD5 from the bucket listing. A download is written to `.part`, checked
for size and MD5, then renamed, so a corrupt file never looks valid. Valid files are skipped
on re-runs. Standard library only, no new dependencies. The code is in `connectome/download.py`,
with tests in `tests/test_download.py`.

- **Groups:** `core` (default, 1.89 GB: body annotations, body neurotransmitters, body
  stats, full connection weights), `weights-variants` (1.0 GB, not downloaded) and `synapses`
  (28 GB, not downloaded).
- **Core downloaded and MD5-verified** on 2026-12-10, at about 5 MB/s.
- **Schemas:** the weights table has 151.9M rows (`body_pre`, `body_post`, `weight`).
  Annotations have 211,577 bodies, with columns matching neuPrint's (`type`, `instance`,
  `superclass`, `status`, …). Neurotransmitters use snake_case (`consensus_nt`,
  `celltype_predicted_nt`, …).
- **`scripts/check_bulk.py`** compares bulk against our neuPrint results for the GF. They
  **agree exactly**:
  - Total input: GF_R 18,582 and GF_L 24,896 in both.
  - All 1,465 input and 655 output connections with Neurons match one to one, with equal weights.
  - Partner `type` and `consensusNt` match 100%.
  - Bulk weights cover all segments, unnamed fragments included.
- **GF input by partner status (bulk):** Traced 84.5%, not annotated (fragments) 13.5%,
  **Glia 1.2% (515 synapses)**, Unimportant 0.6%, Orphan 0.2%. Synapses "from glia" are likely
  segmentation or synapse-detection artefacts. They are excluded anyway, because we keep
  only Neurons.
- **Still unknown:** what "-significant-only" and "-traced-only" mean. The download page doesn't
  say. The status breakdown suggests "traced-only" keeps Traced bodies, but that's untested.
  We don't need either file: the full table plus annotations can reproduce any filter.

### CI (2026-12-10)

`.github/workflows/ci.yml` runs on pushes to `main` and on pull requests. It uses
`actions/checkout@v7` and `astral-sh/setup-uv` v10.4.2, pinned by commit hash, because setup-uv
has no floating `v10` tag and the first CI run on GitHub failed on that. It then
runs `uv sync --locked`, `ruff check`, `ruff format --check` and `pytest` (offline: `network`
tests are deselected by default). No secrets, no data. The steps were checked locally on a
fresh clone with no `data/` and no token: 43 passed. The repo is public at
https://github.com/Bediiss/drosophila (pushed 2026-12-11).

### M1: baseline simulator (2026-12-10 to 2026-12-11)

The plan was approved with four owner conditions:
1. torch (CPU) at runtime, Brian2 only in the optional `reference` group, not in CI;
2. Shiu's repository cloned (not vendored) into `external/` at a pinned commit, sizes and
   licence checked first, and the FlyWire result reproduced before anything moves to MaleCNS;
3. gap junctions as a mechanism only, off and uncalibrated;
4. push to GitHub as appropriate.

- **Dependencies:**
  - `torch` 2.15.0+cpu, taken from the PyTorch CPU index on every platform.
  - The `reference` group holds `brian2>=2.9,<2.10`, `numpy<2.4` and `joblib`. Brian2 2.9 is
    the last release for Python 3.11, and it breaks on NumPy 2.4.
  - **Brian2 runs here with the `numpy` code-generation target.** Cython needs the MSVC Build
    Tools, which aren't installed. This affects speed only.
- **Shiu's repository** is cloned into `external/Drosophila_brain_model` (gitignored) at
  **`91bdd1e7dcf193f3e7ca5a8933497fcef63b7960`**. That's about 190 MB, including the FlyWire
  630 data (90 MB) and the 783 data (104 MB). The code is MIT-licensed. **The FlyWire data is CC
  BY-NC 4.0 (non-commercial)**: it stays in `external/`, is never committed, and requires
  citing the FlyWire papers (see README). `sez_neurons.pickle` is not loaded, since pickles
  can run code.
- **Simulator:** `sim/lif.py` and `sim/network.py` implement exactly Shiu's model (ADR 0003),
  with optional symmetric gap junctions, off by default.
- **A bug found and fixed during validation.** Brian2 drops any input that arrives while a
  neuron is refractory: `unless refractory` variables get a conditional write. Our first
  version kept that input and was 17–28% too active. Now our simulator and Brian2 produce
  **identical spike trains** on deterministic test networks (`tests/test_brian2_equivalence.py`,
  run with the `reference` group).
- **Reproduction** (FlyWire 630; 21 right sugar receptors; 30 trials × 1 s; `scripts/reference/`):

  | Experiment | MN9, authors' stored | MN9, Brian2 rerun | MN9, PyTorch | PyTorch vs Brian2 | rate r |
  |---|---|---|---|---|---|
  | sugar 200 Hz | 93.3 ± 3.2 Hz | 94.2 ± 4.3 | 93.6 ± 5.4 | −0.7% | 1.000 |
  | sugar 100 Hz | 67.0 ± 6.7 | 66.8 ± 4.8 | 67.6 ± 4.5 | +1.2% | 1.000 |
  | 100 Hz, silence …937543 | 63.3 ± 4.8 | 63.6 ± 4.4 | 64.1 ± 4.0 | +0.8% | 1.000 |
  | 100 Hz, silence …754367 | 66.9 ± 6.2 | 67.5 ± 4.7 | 68.5 ± 5.5 | +1.4% | 1.000 |
  | 100 Hz, silence …695448 | 71.2 ± 4.5 | 70.1 ± 5.0 | 70.3 ± 4.2 | +0.3% | 0.999 |

  The criteria were MN9 within ±10% and r > 0.95: **all pass**. The Brian2 rerun also matches
  the authors' stored files (r ≥ 0.999). Note that the notebook text says 200 Hz is the default,
  but `model.py` now defaults to 150 Hz. The stored `sugarR` result was made at 200 Hz (sugar
  neurons fire at 197 Hz), so we ran 200 Hz explicitly. Timings are in
  `benchmarks/m1_shiu_flywire630.md`: about 5 min per experiment for both simulators.
- **Smoke run on the M0 subgraph** (`configs/m1_subgraph_smoke.yaml`, about 3 min,
  deterministic):

  | Mean rate (Hz) at stimulus 20 / 50 / 100 Hz | control | GF silenced |
  |---|---|---|
  | DNp01 (GF) | 208 / 255 / 290 | (still spikes, but sends nothing) |
  | TTMn | 68 / 73 / 79 | 13 / 25 / 33 |
  | PSI | 35 / 53 / 66 | 28 / 47 / 59 |
  | DLMn a, b | 47 / 54 / 58 | 0 / 0 / 0 |
  | GFC2 | 40 / 47 / 51 | 4 / 8 / 13 |

  It runs, it's deterministic, and silencing the GF cuts TTMn and the DLM output, in the
  direction the literature predicts. **These are not escape predictions:**
  - **The GF fires at 200–290 Hz.** The real GF fires one or a few spikes per loom. With
    Shiu's w_syn, the 11k LC4/LPLC2 synapses onto the GF drive it far too hard under the
    stand-in stimulus.
  - **PSI fires but can't drive the DLMn on its own.** Each PSI spike gives about 12 mV of
    input, or about 1.9 mV at the membrane. That's under threshold at 58 Hz, and `IN12B015`
    inhibits the DLMn (984 synapses). In the fly, PSI drives the DLMn reliably.
  - With the GF silenced, TTMn still fires (33 Hz) from other inputs.
  - These are calibration questions for M2: w_syn and the stimulus, gap junctions, and
    whether to keep the refractory input loss (assumption F2).

### M2: escape experiment (2026-12-11)

The plan was approved with four decisions:
1. reimplement von Reyn 2017's GF model from its published equations, with a citation;
2. fit only the two encoder gains, at r/v = 40 ms, and test on held-out speeds;
3. no Ache 2019 full text, so rely on von Reyn 2017;
4. new modules: electrical spike transmission and `experiments/`.

Code: `sim/stimulus.py`, `sim/encoder.py`, `experiments/loom.py`, `experiments/metrics.py`,
`scripts/m2_calibrate.py` and `scripts/m2_escape.py`, with `configs/m2_escape.yaml`.
Outputs are in `data/runs/m2/`.

- **Step 2 was dropped (ADR 0004).** The subgraph already holds 124 LC4/LPLC2 → X → GF
  interneurons: 7,855 excitatory and 3,168 inhibitory synapses onto the GF. Another 9,461
  inhibitory synapses onto the GF come from neurons the loom doesn't drive.
- **Calibration** (130 grid points, 10 trials each; then 30 trials per evaluation):
  - **Best fit: LC4 0.15 Hz, LPLC2 0.6 Hz per neuron at the loom's peak** (error 0.50 mV).
    That is far below how fast real looming-detector neurons fire. With Shiu's w_syn, a single
    LC4 spike gives the GF about 2 mV of input.
  - **The gains aren't identifiable** from r/v = 40 ms alone: LC4 0.075 + LPLC2 0.7 fits almost
    as well (0.52 mV).
  - **At the fitting speed:** peak 1.85 vs 2.36 mV, peak at −55 vs −59 ms re collision, r = 0.89.
  - **Held-out speeds:**

    | r/v | Peak, ours vs von Reyn | Peak time re collision, ours vs von Reyn | r |
    |---|---|---|---|
    | 10 ms | 2.0 vs 3.2 mV | +1.5 vs −9.5 ms | 0.76 |
    | 20 ms | 2.1 vs 3.2 mV | −15 vs −25 ms | 0.86 |
    | 80 ms | 2.2 vs 1.8 mV | −226 vs −172 ms | 0.92 |

    **Our speed dependence is reversed:** von Reyn's GF responds most to fast looms, ours to
    slow ones.
  - **No inhibition after the loom stops:** von Reyn's voltage drops below rest, ours doesn't
    (ADR 0004).
- **Escape run** (30 trials; r/v = 8, 14, 40, 70, 140 ms; electrical jump 10 mV):
  - **The GF rarely spikes:** P(GF) = 0.03, 0.07, 0.00, 0.17, 0.23 for r/v = 8 → 140 ms. With
    the calibrated gains its voltage peaks at about 2 mV, but threshold is 7 mV above rest.
    **The probability rises for slower looms, opposite to von Reyn 2014.**
  - **Size-threshold fit on the 15 control GF spikes:** threshold about 40°, delay about 6 ms,
    R² = 0.86. With so few spikes, and a reversed probability trend, this is weak evidence.
  - **Silencing, GF voltage with spikes blocked** (peak, mV, r/v 8 / 14 / 40 / 70 / 140):
    - control 1.84 / 2.07 / 2.17 / 2.35 / 2.28;
    - **LPLC2 silenced 0.32 / 0.54 / 0.39 / 0.26 / 0.19.** The size component is gone, as Ache
      2019 predicts.
    - **LC4 silenced 1.33 / 1.51 / 2.17 / 2.09 / 2.27.** The response drops for fast looms only,
      consistent with LC4 encoding velocity.
    - GF silenced (spikes are blocked anyway, so this measures noise) 1.91 / 1.75 / 2.21 / 2.11 /
      2.41. **The noise floor is about ±0.3 mV.**
  - **Silencing, spikes:** with LC4 or LPLC2 silenced, P(GF) is lower or zero. With the GF
    silenced, TTMn and PSI never fire. DLMn never fire in any condition: PSI alone can't drive
    them (as in M1).
  - **Electrical transmission:** TTMn and PSI follow every GF spike at 10 mV, the smallest jump
    tested where they did (the 6 and 8 mV runs had no GF spikes). With it off, TTMn and PSI never
    fire: the GF's chemical synapses alone (90 and 16) can't drive them.
  - **Sensitivity:** glutamate = +1 and keeping refractory input don't change P(GF). The GF's
    first spike doesn't depend on either, so with this few spikes the tests are inconclusive.
  - **Can't be reproduced:** the GF → DLM latency of 1.25 ms, since one chemical delay is
    already 1.8 ms (assumption G7).
- **Verdict against the "done when":**
  - The loom does make the GF spike, but rarely, and with the wrong speed dependence.
  - All three silencing effects go in the literature-predicted direction: LPLC2 removes the
    size component, LC4 removes fast-loom drive, and GF silencing removes TTMn/PSI output.
  - **The root cause looks like calibration.** Shiu's w_syn makes the GF too sensitive, so
    fitting the average voltage forces implausibly low LC rates. Threshold is then far above
    the fitted voltage. And the inhibition that von Reyn's model needs at large angles is missing.
  - Fixing this needs an owner decision (see "Next step").

### M2 revision: fitting the synapse weight too (2026-12-12)

The owner chose to fit a global w_syn plus both gains against two targets: von Reyn 2017 GF
voltage at r/v = 20 and 80 ms, and von Reyn 2014 Fig. 1f spiking. Held out: voltage at r/v =
10 and 40 ms, and the size-threshold fit. Code: `scripts/m2_calibrate2.py` (stage 1: 125 voltage
points; stage 2: 15 spiking points, about 58 min). Outputs: `data/runs/m2b/`; escape run with
`configs/m2b_escape.yaml`.

- **The voltage can't separate weight from rate, as predicted.** Doubling w_syn and halving
  the rates gives the same GF voltage (r = 0.99). Stage 1's best voltage error is the same at
  every weight: 0.51–0.53 mV from ×0.5 to ×2. **Only spiking can pick the weight.**
- **Fit:** w_syn = 0.55 mV (×2, the edge of the grid), LC4 0.105 Hz, LPLC2 0.15 Hz. **The LC
  rates went down, not up:** spiking favours bigger, rarer inputs, because they make the
  voltage fluctuate more.
- **Evaluation** (30 trials, fresh seed):
  - **Spiking:** P(GF) 0.17 / 0.07 / 0.20 / 0.17 / 0.27 for r/v 8 → 140 ms, against von Reyn's
    0.37 / 0.24 / 0.21 / 0.18 / 0.09 (RMSE 0.14). **Still flat to reversed.** Binomial noise
    at n = 30 is about ±0.07.
  - **Voltage:** peaks 1.2–1.7 mV against von Reyn's 1.8–3.2. r = 0.83 and 0.86 at the fitting
    speeds; 0.77 and 0.81 held out (r/v 10 and 40).
  - **Size-threshold fit:** 46° and 22 ms. In the escape run, 25° and 91 ms (R² 0.72). They
    aren't consistent with each other.
- **Escape run** (electrical jump recalibrated to 8 mV):
  - **The DLM motor neurons now fire** (0.13–0.70 spikes per trial), because PSI → DLMn is
    stronger. With the GF silenced: no TTMn, PSI or DLM output.
  - **Silencing LC4** cuts the fast-loom voltage from 1.82 to 0.54 mV (r/v 8).
  - **Silencing LPLC2** cuts it at most speeds.
  - **The voltage noise floor is now about ±0.5 mV.**
  - **Keeping refractory input (F2)** roughly doubles TTMn output. Glutamate's sign (C3) still
    has no visible effect.
- **Diagnosis: the reversed speed trend comes from the encoder, not the weight.** von Reyn's
  components describe the GF's *voltage*, but we use them as LC *firing rates*, which the GF's
  membrane then smooths (τ_m 20 ms, τ_syn 5 ms). Smoothing von Reyn's size term with the GF's
  synaptic response gives a peak of 1.13 at r/v 8 but 1.69 at r/v 140. The term itself is
  1.70 at every speed. For a fast loom, the disk passes the size term's 42° optimum in a few
  ms. An LPLC2-led encoder therefore makes the GF prefer slow looms.
- **Proposed fix (needs owner approval):** compute LC rates as von Reyn's components passed
  through the *inverse* of the GF's synaptic filter, so they reproduce his voltage at every
  speed by construction (in the linear regime, with negative rates clipped). It adds no free
  parameters. Then redo the two-target fit.

### M2 revision 2: inverse-filter encoder (2026-12-12)

The owner told me to "follow the planned decisions". LC rates are now computed as von Reyn's
components passed through the inverse of the GF's synaptic filter (`LoomEncoder(inverse_filter=True)`:
fixed 1 ms smoothing, clipped at 0, no new free parameters). The two-target fit was then redone
(`scripts/m2_calibrate2.py --inverse-filter`; outputs in `data/runs/m2c/`; escape run with
`configs/m2c_escape.yaml`).

- **Fit:** w_syn 0.55 mV (×2; the ×2.8 runs spiked too much), LC4 0.075 Hz, LPLC2 0.15 Hz.
- **Spiking** (fresh seed): P(GF) 0.27 / 0.10 / 0.27 / 0.13 / 0.27 for r/v 8 → 140 ms (RMSE
  0.117; previously 0.144). **No longer reversed, but flat:** von Reyn has 0.37 → 0.09.
- **Voltage peaks now come too late,** by 20–114 ms (e.g. −21 vs −59 ms re collision at r/v 40).
  **There's a second bump just after the loom stops.** The inverse of the abrupt stop has a
  large positive lobe, and the negative lobe that should pull the voltage down is clipped.
  **The falling phases of von Reyn's GF voltage need inhibition, which rates (≥ 0) can't
  supply.** That's the gap noted in ADR 0004.
- **Escape run:**
  - silencing LC4 cuts fast-loom drive (P(GF) 0.20 → 0 at r/v 8; peak 2.37 → 0.74 mV);
  - silencing LPLC2 cuts it at most speeds;
  - silencing the GF removes all TTMn and DLM output;
  - DLMn fire 0.2–0.67 spikes per trial;
  - size-threshold fit: 27°, 65 ms, R² 0.74.
- **New finding: GF bursts.** A few trials (11–12 of 1,050 per run) contain bursts: the GF fires
  5–8 times, with TTMn, PSI and DLM output in step. One trial ran away (126 GF spikes;
  glutamate = +1 at r/v 14). These trials explain the odd averages (e.g. a 4.93 mV peak with
  LPLC2 silenced at r/v 14, and 4.0 TTMn spikes per trial).
  - ~~Likely loop: GF → PSI → GF~~ **Ruled out 2026-12-13** (see "PSI → GF review" below).
  - Bursts also occur without electrical transmission, so other loops are involved.
  - The real GF fires one or a few spikes per loom.
- **Where this leaves M2:**
  - Every silencing direction holds under all three calibrations.
  - The speed trend went from reversed to flat, but never matches von Reyn 2014's rise for
    fast looms.
  - **The remaining causes are structural, not parameters:**
    1. loom-driven inhibition is missing (ADR 0004: 9,461 inhibitory synapses onto the GF
       stay undriven);
    2. GF bursts once w_syn is raised; the cause is not PSI → GF (see below) and is still open.

### PSI → GF review (2026-12-13)

- **The sign stays excitatory (C7 kept).** PSI → DLMn transmission needs the nicotinic
  receptor Dα7 (Fayyazuddin et al. 2006), which supports a cholinergic PSI. The connectome's
  synapse-level classifier calls PSI's synapses onto the GF mostly histamine/serotonin
  (ACh 0.09), which isn't plausible here; we don't use it. No study we found records the
  PSI → GF feedback physiologically, so its strength is unvalidated.
- **It doesn't cause the bursts.** `scripts/m2_psi_loop.py` (commit f3a1006; output in
  `data/runs/m2c/psi_loop.txt`) reran the m2c model with and without the 94 PSI → GF synapses,
  200 trials × 5 loom speeds, same seeds. Burst trials (≥ 5 GF spikes): **9/1000 in both**;
  P(GF) 0.197 in both; per-speed GF spike means differ by at most 0.01 per trial.
  Reason: PSI fires on the GF's spike (electrical jump), its chemical input reaches the GF
  1.8 ms later, while the GF is still refractory (2.2 ms), so it is dropped.
- **Remaining candidates:** other excitatory loops through the GF's own targets, largest
  DNp70 → GF (1,416 synapses), DNpe042 (494), PVLP122 (489), DNp103 (283), PVLP062 (281); or
  the GF simply being driven hard for long stretches at w_syn 0.55 mV. Not investigated yet.

### Inhibition expansion, step 1: VPN classification (2026-12-14)

Owner decision 2026-12-14: expand the circuit for the major visual inhibition, and use
assumptions only for the lesser parts. Step 1 (literature + data, no subgraph change) is done;
steps 2–4 wait for the owner's review. Details: `docs/validation_targets.md` §6,
`scripts/m2_vpn_paths.py`.

- **Correction to ADR 0004's framing.** Most of the 9,461 "undriven" inhibitory synapses onto
  the GF are not visual: they come from antennal mechanosensory (Johnston's organ) and
  nerve-cord pathways, which a visual loom shouldn't drive. Only about 1,400
  synapse-equivalents of the GF's inhibition carry visual signal within two steps. The top 17
  inhibitory types carry 70% of it.
- **The strongest new drivers aren't known loom detectors.** LPC1 (optic flow) and LC12 (object
  motion) carry most of the new drive; neither had loom data we could read (update, same day: Turner et al. 2022 shows LC12 responds to looms; see the timing diagnostic below). The two
  loom-responsive new types add little: LPLC1 is weak, and LC16 acts mainly through
  **disinhibition** (it would mostly excite the GF).
- **LC4 already drives these inhibitory types directly** in the current model (effective drive
  2.81, the largest of any type).
- **Feedback onto the new VPN types is 1–8% of their input**, so collapsing each into a
  feedforward population drive is justified.
- **Calcium data is used for classification only.** At r/v 10–40 ms a loom lasts about 1–4
  imaging frames, shorter than GCaMP kinetics.
- **Biggest gap:** Klapoetke et al. 2022 (Neuron) is paywalled and likely settles LC12, LC15,
  LC17 and LC18.

### Inhibition timing diagnostic on v1 (2026-12-14)

Owner asked: before changing the subgraph, measure when, how and how strongly inhibition
reaches the GF in v1. Script `scripts/m2_inh_timing.py` (output `data/runs/m2c/inh_timing.*`):
m2c model, r/v 10 and 40 ms, 100 trials, GF spikes blocked, GF input rebuilt from presynaptic
spikes (matches the recorded voltage within 0.03 mV).

- **Model timing:** every chemical synapse has the same 1.8 ms delay and 5 ms synaptic time
  constant; the GF membrane is 20 ms. LC4 → GF is chemical-only in the model. (The owner noted
  LC4 → GF may be partly electrical; none of our verified sources says so. Open question.)
- **The inhibition is tiny, not mistimed.** Peak inhibitory drive is −0.39 mV (r/v 10) and
  −0.30 mV (r/v 40), against +4.1 and +4.0 mV excitatory. By area it is 6–7% of the
  excitation, and it lowers the GF voltage by about 0.1 mV.
- **Its shape follows LC4 with a short lag:** best lag 6.4 ms (r/v 10) and 7.7 ms (r/v 40),
  correlation 0.89 and 0.65. von Reyn 2017 fitted inhibitory delays of 24.8 and 37.5 ms.
- **Why it's tiny: the network is in a sparse-spike regime.** Each LC4 cell fires 0.006 spikes
  per loom (under one spike for the whole 126-cell population), each worth about 14 mV at the
  GF. The interneurons need several coincident inputs and almost never fire (about 0.001
  spikes per cell per loom). Disynaptic paths, inhibitory or not, can't work in this regime.
  It comes from the calibration: synapse counts × one global w_syn make each LC spike huge
  onto the GF, so the fit pushed the LC rates down (the w_syn/gain degeneracy from revision 1).
- **Also visible:** a burst of LC drive just after the loom stops (the inverse filter's
  clipped negative lobe), which makes the second voltage peak after collision.
- **LPLC2's drive onto the 17 inhibitory types** (from step 1): net inhibition 0.21, disinhibition
  0.08; direct 0.18, via intermediates in v1 0.03, via missing intermediates 0.08. Small next to
  LC4's 2.86.

**Implication:** neither longer delays nor LC12/LPC1 drive can help while the interneurons don't
fire. The first fix is the input scaling onto the GF, so LC rates can be physiological without
each spike being worth ~14 mV. Owner decision pending.

### Input-scaling fix: in-degree check (2026-12-14)

Owner asked for a plan for the input-scaling fix, with full-CNS in-degrees deciding between a
GF-specific scale (Option A) and in-degree normalisation (Option B). `scripts/m2_indegree.py`
(MaleCNS v1.0 bulk weights; "full" = all incoming synapses in the whole CNS; the owner asked
for FlyWire counts, but our neurons are MaleCNS bodies, so MaleCNS is the full-brain source):

| Group | Cells | Min | P10 | Median | P90 | Max | Span P10–P90 (decades) | Median % kept in v1 |
|---|---|---|---|---|---|---|---|---|
| GF (DNp01) | 2 | 18,582 | 19,213 | 21,739 | 24,265 | 24,896 | 0.10 | 82% |
| LC4 | 126 | 1,548 | 1,917 | 2,434 | 3,139 | 4,122 | 0.21 | 5.5% |
| LPLC2 | 176 | 1,092 | 1,451 | 1,907 | 2,702 | 3,247 | 0.27 | 7.9% |
| Top-17 inhibitory types | 48 | 642 | 1,033 | 4,372 | 13,157 | 29,542 | 1.11 | 11% |
| Rest of v1 | 747 | 33 | 593 | 2,761 | 10,622 | 44,912 | 1.25 | 5.2% |

- **The GF is not the only outlier.** It's 9.3× the v1 median, but 12 other v1 cells have more
  input (largest: PVLP011 44,912; AVLP076 40,399; LHAD1g1 29,542; DNp103 29,105). The top-17
  inhibitory types span more than a decade (SAD023 920 to LHAD1g1 27,903 median).
- **By the owner's rule this means Option B:** normalise by full-CNS in-degree with a floor.
- **v1 keeps 82% of the GF's input but only 5–11% of everyone else's.** The interneurons'
  missing input is unmodelled background. Normalising by the *full* in-degree (never the
  subgraph's) keeps that honest, but it may leave interneurons under-driven. The firing-rate
  gate in the plan checks this.

Plan drafted 2026-12-14 (see "Next step"); awaiting owner approval. Nothing changed yet.

### Input-scaling fix, steps 1–3 (2026-12-14)

Owner approved steps 1–3 with adjustments, stopping after step 3. Commits `1ea1789` (encoder),
`523bf5e` (normalisation, ADR 0005, G10), `249c130` (gate tooling).

- **Step 1, encoder:** regularised NNLS deconvolution (`inverse_filter="nnls"`) replaces the
  clipped analytic inverse. The post-loom LC burst is gone (the old method's filtered output
  rose 0.17–0.64 after the stop; the new one only decays). The rate trace itself is smooth:
  every clear peak is ≥ 5.7 ms wide, against 2 ms without the penalty.
- **Step 2, normalisation (ADR 0005):** w = sign × count × 0.275 mV × N_ref / (N_in,full + N0).
  N_in,full = body-stats `post` (all incoming chemical synapses at confidence ≥ 0.5, fragments
  included, no per-connection threshold; equal to summed incoming weights for all v1 nodes).
  Medians: all annotated neurons 364, central brain 730 (2.0×), so N_ref 730 and N0 311
  (central-brain P10), with 364 as a sensitivity variant.
- **Step 3, firing-rate gate** (`configs/m2_gate.yaml`, 20 trials, r/v 10 and 40 ms, GF
  spikes blocked):
  - **LC side passes.** Simulated LC4/LPLC2 spikes match the encoder's targets (ratio
    0.98–1.03). Gains 10–80 Hz give LC4 0.5–5 and LPLC2 0.5–13 spikes per cell per loom.
  - **Interneuron side fails.** The top-17 inhibitory types average 0–0.44 spikes per cell
    per loom; at most 10% of their cells fire once per loom. Per type (gains 40, r/v 40):
    only PVLP024 fires (2.8 spikes per cell; 62% of its input is LC4/LPLC2); CB3513 joins at
    gains 80 (0.6); the other 15 types are silent. Across all non-LC v1 cells, 1–4% fire once
    per loom. No saturation (peak per-cell rate 150–170 Hz in 5 ms bins, cap ~455 Hz).
  - **N_ref and N0 don't change this.** N_ref 364 halves the GF voltage and cuts interneuron
    firing further (0.15 → 0.06 spikes per cell at gains 40, r/v 10); N0 × 0.5 or
    × 2 changes interneuron firing by under 20%.
  - **GF voltage:** von Reyn 2017 peaks are 3.25 mV (r/v 10) and 2.36 mV (r/v 40). Gains
    10–20 Hz bring the model's peak to 2.4–4.6 mV.
- **Timing diagnostic with normalisation** (`configs/m2_gate_timing_g20.json`, `_g80`):

  | Gains | r/v | Excitation peak | Inhibition peak | Inh/exc area | Lag behind LC4 |
  |---|---|---|---|---|---|
  | 20 Hz | 10 | 7.9 mV | −0.27 mV | 1% | 3.3 ms |
  | 20 Hz | 40 | 4.1 mV | −0.18 mV | 0.5% | 5.5 ms |
  | 80 Hz | 10 | 35 mV | −0.81 mV | 2% | 3.0 ms |
  | 80 Hz | 40 | 18 mV | −0.58 mV | 1% | 2.1 ms |

  **The inhibitory share fell** (6–7% before), because every input to the GF shrank together
  while the interneurons still barely fire. What inhibition there is comes almost only from
  PVLP024, one synapse behind LC4.

**Conclusion (owner decision pending):** normalisation fixed the LC regime, but the
interneurons are under-driven. ADR 0005's risk is confirmed: v1 holds only 5–11% of their real
input, so LC input alone can't bring them to threshold. The next decision is about the missing
background input, not delays or new VPN drive.

### Interneuron drive diagnostic (2026-12-14)

Owner asked three questions before any background-input plan; no model changes.
`scripts/m2_interneuron_drive.py` on the step 3 main variant (N_ref 730, N0 311, w_syn 0.275 mV,
NNLS encoder, GF spikes blocked, 20 trials). Output in `data/runs/m2_gate/interneuron_drive*`.

**1. Loom-evoked depolarisation of the top-17 inhibitory types** (peak above rest, max over the
type's cells; threshold gap 7.0 mV; per-trial peaks are the same within 0.1 mV except PVLP024,
which reaches threshold):

| Tier | Types (peak ΔV at gain 40 Hz) | Synapses onto GF |
|---|---|---|
| Near threshold | PVLP024 (5–7 mV, fires), CB3513 (5.0–5.7) | 323 (6%) |
| Partly driven | PVLP010 (1.8–2.3), SAD023 (1.9–2.3), CB3544 (1.6–1.8), LHAD1g1 (1.5), GNG300 (1.1–1.2), PVLP026 (0.7–0.9) | 2,077 (40%) |
| Barely driven (< 0.7 mV) | SAD073 (≤ 0.07), CL038, CL367, PS001, PLP018, PVLP027, PVLP100, PVLP017, SAD013 | 2,836 (54%) |

At gain 20 Hz everything is about half these values. **Over half of the top-17's synapses onto
the GF come from cells that LC4/LPLC2 barely reach**, including SAD073 (1,177 synapses, the
largest), whose drive is mostly non-visual (step 1: 13.7% visual).

**2. Inhibition ceiling.** The top-17 make 5,236 synapses onto the GF, against 11,198 from LC4 +
LPLC2 (47%). Normalisation scales both equally. If all 48 cells added the same loom-locked
spikes, a 30% inhibitory share at gain 20 Hz needs +0.6 spikes per cell (+5.7 Hz over the
expansion) at r/v 10 and +1.4 (+3.3 Hz) at r/v 40; a 50% share needs +1.0 (+9.5 Hz) and +2.3
(+5.5 Hz). **The ceiling isn't the bottleneck; recruiting the cells is.**

**3. Missing input E/I** (full-CNS input minus the edges v1 models, by presynaptic transmitter:
E = ACh; I = GABA + Glu + His; other = modulatory, unclear or unpredicted):

| Group | Cells | Missing (median % of input) | E | I | of which Glu | Other | Cells E > I | Cells I > E |
|---|---|---|---|---|---|---|---|---|
| GF | 2 | 18% | 0.06 | 0.11 | 0.01 | 0.83 | 0 | 2 |
| LC4/LPLC2 | 302 | 93% | 0.71 | 0.25 | 0.14 | 0.03 | 302 | 0 |
| Top-17 inhibitory | 48 | 89% | 0.67 | 0.24 | 0.06 | 0.06 | 48 | 0 |
| Rest of v1 | 747 | 95% | 0.57 | 0.36 | 0.08 | 0.06 | 607 | 140 |

- The top-17 are uniformly E-heavy in their missing input (E 0.55–0.90 by type).
- The rest of v1 is mixed: 140 of 747 cells are I-heavy (E − I down to −0.13 at P10). By the
  owner's criterion, a single shared background rate split by transmitter would hyperpolarise
  those cells, so a balanced, fluctuation-driven baseline is indicated.
- The GF's small missing part is mostly unpredicted input (fragments).
- If glutamate were excitatory (C3), 1,039 of 1,099 cells would be E-heavy.

**Reading:** background input can bring the "partly driven" tier (40% of the top-17's GF
synapses) close enough to threshold for the loom to recruit it. It won't make the "barely
driven" tier (54%) loom-locked, because those cells get almost no loom signal in v1; their
loom input, if any, comes through other visual pathways (step 1: e.g. LC12, LPC1). Owner
decision pending.

### What feeds the barely-driven tier (2026-12-14)

`scripts/m2_barely_driven_inputs.py` (bulk data, no circuit change). Share of each type's
full-CNS input, direct and through central-brain intermediates (two hops):

| Type (synapses onto GF) | Central brain (direct) | DN/AN/VNC (direct) | Other visual (1+2 hops) | LC12 | LPC1 | LC4+LPLC2 | Non-visual sensory |
|---|---|---|---|---|---|---|---|
| SAD073 (1,177) | 36.5% | 48.5% | 10.1% | 0.1% | 0.1% | 0.4% | 0.4% |
| CL038 (549) | 91.9% | 1.8% | 8.8% | 0.0% | 0.0% | 0.5% | 0.2% |
| CL367 (537) | 60.2% | 31.2% | 5.4% | 0.0% | 0.1% | 1.0% | 0.5% |

- **The three largest barely-driven types are mostly non-visual** at this depth: central-brain
  and ascending/nerve-cord input, with at most 10% visual. SAD073's largest share is
  DN/AN/VNC input (48.5%).
- **LC12 and LPC1 do feed the tier, but only its small members:** LC12 is 51.5% of PVLP100's
  input, LPC1 is 60.5% of PLP018's and 9.3% of SAD013's. Those make 49, 38 and 121 synapses
  onto the GF (4% of the top-17's).
- So the 54% tier is mostly **not** a visual-expansion target. A future LC12/LPC1 expansion
  would recruit about 4% of the top-17's GF synapses.

### Background input, steps A–C (2026-12-14)

Owner approved steps A–C with adjustments, stopping after C. Commits `5e8b19b` (OU background,
ADR 0006, G11), `09f74aa` (rest gate), `0b63f57` (timing diagnostic with baselines), `79ba7b0`
(step C configs).

- **Step A:** an Ornstein–Uhlenbeck current with two global parameters (μ_V, σ_V). It keeps
  evolving while a cell is refractory; only v is clamped. It goes to 536 central interneurons
  only: never the GF, LC4/LPLC2, sensory cells, or any of the 237 motor/efferent cells.
- **Step B, resting gate** (`configs/m2_rest_gate.yaml`, no stimulus, 10 trials × 1 s, GF
  spikes allowed). Median background-cell rate, Hz (pass marked ✓):

  | μ_V \ σ_V | 0.5 | 1.0 | 1.5 | 2.0 |
  |---|---|---|---|---|
  | 3 mV | 0.0 | 0.0 | 0.4 | **1.8 ✓** |
  | 4 mV | 0.0 | 0.2 | 1.7 ✓ | 4.0 ✓ |
  | 5 mV | 0.0 | 1.7 ✓ | 4.8 ✓ | 7.6 |
  | 6 mV | 1.8 ✓ | 6.6 | 9.7 | 12.0 |

  - **No runaway anywhere.** Rates with all connections removed are the same as with them
    (the circuit barely amplifies itself at rest), the two halves of each run agree within
    4% wherever the median rate is above zero, and P99 ≤ 20.1 Hz.
  - **The GF never spiked.** Its baseline shift ranges from −0.81 to −0.00 mV.
  - **Motor/efferent and LC cells stay at 0 Hz.**
  - **Chosen: μ_V 3 mV, σ_V 2.0 mV** (σ_V ≥ 1.5 preferred, median closest to 2 Hz): median
    1.8 Hz, top-17 median 1.7 Hz, GF shift −0.08 mV. Scaling μ by missing-input fraction
    changes almost nothing (median 1.7 Hz, GF shift −0.21 mV).
- **Step C, loom timing** (gain 20 Hz, onset 400 ms, 200 ms pre-loom baseline, 100 trials,
  GF spikes blocked; drive above the tonic baseline):

  | | r/v 10, no bg | r/v 10, bg | r/v 40, no bg | r/v 40, bg |
  |---|---|---|---|---|
  | Excitation peak / area | 7.8 mV / 235 | 8.9 mV / 274 | 4.2 mV / 552 | 5.0 mV / 625 |
  | Inhibition peak / area | −0.27 mV / −3.2 | −0.38 mV / −14.1 | −0.18 mV / −2.8 | −0.39 mV / −30.0 |
  | **Inh/exc share (evoked)** | **1%** | **5%** | **1%** | **5%** |
  | **Lag behind LC4** | 3.6 ms | **5.1 ms** | 5.1 ms | **3.5 ms** |
  | GF baseline shift | 0 | −0.07 mV | 0 | −0.08 mV |

  Tonic drive onto the GF with background: +0.45 mV excitatory against −0.52 mV inhibitory,
  nearly balanced. The rebuilt GF voltage matches the recording within 0.06 mV.
- **Recruitment of the top-17** (loom rate minus pre-loom rate; about ±0.5 Hz is noise at
  this trial count):
  - **Strong:** PVLP024 +17.8 Hz (r/v 10) and +6.2 Hz (r/v 40).
  - **Moderate:** CB3513 +2.5 / +0.8, CB3544 +2.0 / +0.3, PVLP010 +1.2 / +0.6.
  - **Within noise:** the other 13 types, including all of the barely-driven tier
    (SAD073 −0.5 / 0.0).
  - Baselines are 1.2–2.6 Hz.

**Reading:** the background works as designed. Cells sit at ~2 Hz, the GF is unaffected, and the
loom now recruits the near-threshold and partly driven cells, so the evoked inhibitory share
rises from 1% to 5%. It remains far from the 30–50% the ceiling calculation allowed, which
needed +3–10 Hz from *all* 48 cells. Only PVLP024 (3 cells, 134 synapses onto the GF) gets
there. The partly driven tier responds only weakly at σ_V 2 mV, and the barely-driven tier
doesn't respond. Background also unlocks extra loom-evoked *excitation* through other
interneurons (+16% excitation area at r/v 10). Owner decision pending.

### 3-hop paths from loom/size VPNs into GF inhibition (2026-12-14)

Owner asked whether 3-hop routes (e.g. LC6 via its glomerulus partners, or central-brain
chains) feed the GF's inhibitory inputs, which could also explain von Reyn's 25–37 ms
inhibitory lag. `scripts/m2_vpn_3hop.py` (no simulation): path strength = product of input
fractions (synapses / full-CNS in-degree) along the path; intermediates are any annotated
neuron (144,747 cells in the neighbourhood); signs from transmitters. "Excites I" = inhibits the
GF; "disinhibits" = net excitation of the GF.

Drive into all 284 GF inhibitory inputs (mean input fraction, weighted by each input's
synapses onto the GF):

| VPN | 1 hop | 2 hops (excites / disinhibits) | 3 hops (excites / disinhibits) |
|---|---|---|---|
| LC4 | 2.08% | 0.60% / 0.26% | 0.16% / 0.17% |
| LPLC2 | 0.45% | 0.29% / 0.24% | 0.13% / 0.12% |
| LC12 | 0.26% | 0.20% / 0.08% | 0.19% / 0.18% |
| LPLC1 | 0.06% | 0.14% / 0.02% | 0.06% / 0.04% |
| LC17 | 0.07% | 0.05% / 0.03% | 0.12% / 0.09% |
| LC16 | 0.03% | 0.06% / 0.13% | 0.05% / 0.08% |
| LC6 | 0.00% | 0.06% / 0.01% | 0.04% / 0.04% |
| **All 7** | **2.95%** | **1.40% / 0.77%** | **0.75% / 0.72%** |

- **No hidden angular-size pathway.** VPN drive falls with each hop, and at 3 hops it is about
  sign-balanced: excitation of the inhibitory inputs is matched by disinhibition.
- **Named targets:** at 3 hops each VPN type supplies ≤ 0.25% of CL038's, CL367's, SAD073's,
  PVLP010's or GNG300's input; LC6 ≤ 0.10%. The largest 2-hop entries are LC4 → CL367 (1.05%) and
  LC4 → PVLP010 (1.21%; its direct LC4 input is 5.6%). GNG300's main visual source is direct
  LPLC2 input (3.8%).
- **The 3-hop intermediates** are PVLP122/123, AVLP442, AVLP039/040, DNp04, DNg40 and
  PVLP013, mostly cells already in v1 or excitatory GF inputs. No dedicated size channel.

**Reading (owner's criterion):** 3-hop angular-size pathways come up empty. Treat as a
structural finding; next, evaluate intrinsic/presynaptic mechanisms rather than more
background.

### Baseline 2-gain fit on normalised v1 (2026-12-14)

`scripts/m2_fit2gain.py`, `configs/m2_fit2gain.yaml` (commit `a8e2771`). Normalised v1
(ADR 0005), w_syn 0.275 mV pinned, NNLS encoder; LC4 × LPLC2 gains on a 6 × 6 grid (5–30 Hz);
targets and loss as `m2_calibrate2.py` (von Reyn 2017 Vm at r/v 20/80; von Reyn 2014 short-mode
% vs P(GF)); held out Vm at r/v 10/40. Ablation: the chosen gains rerun with all 140 GF
inhibitory input types silenced. (The background variant's wall time, 19 h, includes an
apparent machine pause; step C's background runs took minutes.)

| | Background (μ_V 3, σ_V 2) | No background |
|---|---|---|
| Chosen gains LC4 / LPLC2 | 10 / 10 Hz | 15 / 10 Hz |
| RMSE_V (fit r/v 20, 80) | 0.58, 0.40 mV | 0.54, 0.38 mV |
| **Held-out RMSE (r/v 10, 40)** | 0.59, 0.46 mV | 0.59, 0.46 mV |
| Held-out peak, ours vs vR (r/v 10 / 40) | 2.32 vs 3.25 / 1.97 vs 2.36 mV | 3.02 vs 3.25 / 2.29 vs 2.36 mV |
| Held-out peak time re collision (r/v 10 / 40) | −17 vs −10 / −50 vs −59 ms | −17 vs −10 / −48 vs −59 ms |
| **Falling phase**: Vm 30 ms after vR's peak, fraction of peak (r/v 10) | **0.29 vs 0.02** | **0.24 vs 0.02** |
| Same, r/v 40 | 0.55 vs 0.83 | 0.59 vs 0.83 |
| **P(GF), r/v 8–140** | **0 at every speed** | **0 at every speed** |
| Speed trend (% per decade of r/v; vR −19.3) | 0 | 0 |
| Ablation: all GF inhibition silenced, held-out peak (r/v 10 / 40) | 2.55 / 2.14 mV (+0.2) | 3.05 / 2.30 mV (+0.03) |
| Ablation: falling phase r/v 10 | 0.28 | 0.24 |

**Findings:**
- **The voltage and spiking targets are incompatible in this model.** Every top-4 gain pair
  (by voltage fit) gives P(GF) = 0 at all five speeds. Matching von Reyn's 2–3 mV peaks leaves
  the GF 4–5 mV below its 7 mV threshold, and with no fluctuations in the GF it never fires.
  RMSE_S (0.235) is just the RMS of the targets.
- **The current inhibition is irrelevant to the GF voltage.** Silencing all 140 inhibitory input
  types changes held-out peaks by +0.03 to +0.2 mV and the falling phase by ≤ 0.04.
- **The fast-loom falling phase is missing.** At r/v 10 von Reyn's voltage drops to 2% of its
  peak 30 ms later; ours is still at 24–29%. At r/v 40 ours falls *faster* than von Reyn's
  (0.55–0.59 vs 0.83), so the error is not a single time constant.
- **Background doesn't help the voltage fit** (identical held-out RMSE); it lowers peaks
  slightly.

**Reading:** with 3-hop pathways empty and the existing inhibition contributing ≤ 0.2 mV, the
remaining gaps are (1) a speed-dependent post-peak suppression at fast looms and (2) the
voltage-to-spiking relation of the GF. Next: evaluate intrinsic/presynaptic mechanisms (owner's
list) and the GF's own fluctuations/threshold. Owner decision pending.

### Sanity checks before the GF threshold/noise sweep (2026-12-15)

- **Early peak at r/v 10 (−17 vs −10 ms)** — `scripts/m2_peak_timing_check.py` (linear GF
  filter of the encoder rates, no network):
  - The cause is **not** the NNLS smoothness penalty: λ from 0 to 1 moves the predicted peak
    by < 0.5 ms (LC4 part −16.5 → −16.0 ms at r/v 10).
  - The cause is **not** an encoder latency offset: raw von Reyn shapes used as rates put the
    LC4 part at +2.3 ms against his +0.8 ms.
  - **It is the deconvolution fitting across von Reyn's instantaneous drop at the loom stop.**
    No causal 20 ms membrane can follow a step, so least squares ends the LC drive 8–12 ms
    early (LC4 rate stops at −17.9 ms at r/v 10) to avoid a long post-step overshoot. The same
    shift appears at r/v 40 (LC4 part −46 vs his −29 ms) and 80 (−86.5 vs −69 ms).
  - Possible fix (not applied): leave a short window after each loom stop out of the
    deconvolution's error.
- **Coverage of the GF's inhibitory inputs** — `scripts/m2_inh_coverage_check.py` (MaleCNS bulk,
  same sign rule, ≥ 5 synapses per connection):
  - 287 bodies qualify against 284 in v1. The 3 extra (353 synapses, labelled histamine) are
    bodies annotated **Glia** (2) and **Unimportant** (1), not neurons.
  - **v1 holds every neuron with ≥ 5 inhibitory synapses onto the GF**, so the 3-hop
    negative finding stands.
  - Inhibitory synapses in weaker (< 5) connections: 493 (1.1% of the GF's input).
  - Sign-0 input: 6,515 synapses (15%), almost all "unclear" from unannotated fragments (5,877
    synapses from 4,277 unannotated bodies; only 568 in ≥ 5 connections). Typed ones: PSI (95,
    overridden to ACh) and a few serotonin-predicted ANs/DNs. None has a per-body GABA, Glu or
    His prediction.

### GF threshold × noise check, steps 1–2 (2026-12-15)

Owner approved steps 1–2, stopping before any simulator change. Commits `5e391e0` (spike-blocked
recordings), `3237776` (offline sweep), `a269ba9` (refinement). Config
`configs/m2_gf_threshold.yaml` (+ `_refine`). Variants: background (gains 10/10 Hz, μ_V 3,
σ_V 2) and no background (15/10 Hz), from the baseline 2-gain fit.

- **Method:** before its first spike the GF's input doesn't depend on its own spiking, so
  per-trial Vm recorded with GF spikes blocked (200 trials per speed, both GFs) gives exact
  first-spike statistics for any GF threshold and added GF noise.
  - The offline noise reproduces `LIFNetwork.run`'s Background update. It was checked against
    the simulator: SD 0.12 vs 0.12 at 1 ms, 1.02 vs 1.00 stationary, autocorrelation at 5 ms
    0.917 vs 0.918.
  - 10 noise draws per trial.
- **Scoring:** as the earlier P(GF) pipeline.
  - Both GFs are driven (every LC4/LPLC2 cell gets the same rate), and "either GF" is the
    score. Single-GF P is about half of either-GF, because the GFs' noise is independent.
  - Response window: loom onset to 300 ms after the 90° stop (collision + 292 ms at r/v 8,
    + 160 ms at r/v 140).
  - False alarms: share of trials with a spike in the 400 ms before the loom, and a rate over
    the settled 200–400 ms.

**Noise-free GF peaks** (trial-mean Vm re pre-loom baseline; both GFs within 0.15 mV of each other):

| r/v (ms) | 8 | 14 | 40 | 70 | 140 |
|---|---|---|---|---|---|
| No background: peak (mV) / time re collision (ms) | 2.88 / −15 | 2.92 / −22 | 2.33 / −48 | 1.72 / −78 | 1.27 / −309 |
| Background | 2.39 / −14 | 2.49 / −22 | 1.93 / −49 | 1.47 / −135 | 1.27 / −400 |
| von Reyn 2017 model | 3.20 / −7 | 3.31 / −16 | 2.36 / −59 | 1.87 / −145 | 1.66 / −327 |

Peak height falls with r/v from 14 to 140 ms, as in von Reyn's model. **Neither ours nor his rises
from r/v 14 to 8.**

**Voltage metrics:**
- (a) **Post-stop sustained Vm** (50–150 ms after the 90° stop): +0.01 to +0.05 mV at every
  speed in both variants, against von Reyn's **−0.63 mV**. Nothing in the model produces it.
- (b) **Pre-stop peak timing** re collision, ours vs von Reyn:
  - r/v 40: −48 vs −59 ms (no background), −49 (background);
  - r/v 80: −88 vs −172 (no background), −146 (background).
  - Our peak sits about 8 ms before the stop (the NNLS cut-off); his size-driven peak comes
    earlier at slow looms.

**2D sweep** (coarse: threshold 1.5–7.0 mV in 0.25 steps × σ_GF 0–2.0 in 0.1 steps; refined:
2.5–4.75 × 0.2–1.3 in 0.05 steps; maps in `data/runs/m2_gfthr/gf_threshold_maps*.png`):
- **No point is viable** (false-alarm gate ≤ 1%, slope within ±5%/decade of −19.3, RMSE ≤
  0.05). The slope target is met along a narrow band next to the false-alarm boundary; the
  error criterion is not.
- **Best points** (false alarms 0% in 400 ms, ≤ 0.002 Hz):

  | Variant | σ_GF | ΔV_th | RMSE | Slope (%/decade) | P at r/v 8/14/40/70/140 | Size threshold (fit) |
  |---|---|---|---|---|---|---|
  | No background | 0.90 | 4.00 | 0.054 | −18.1 | 0.30/0.33/0.22/0.14/0.11 | 39°, 17 ms, R² 0.69 |
  | Background | 0.50 | 3.20 | 0.071 | −17.6 | 0.28/0.35/0.18/0.12/0.12 | — |
  | von Reyn 2014 | | | | −19.3 | 0.37/0.24/0.21/0.18/0.09 | ~40°, 6 ms (earlier extraction) |

- **85% of the best point's squared error is r/v 8 vs 14.** Without those two speeds the
  RMSE is 0.027 (no background) and 0.041 (background). Since von Reyn's own voltage model
  peaks lower at r/v 8 than at 14, no threshold/noise readout of such a voltage can produce
  his behavioural drop from 0.37 to 0.24; that difference must come from something other than
  GF peak height.
- **A deterministic GF (σ_GF = 0) fails:** the speed trend is far too steep (step-like P).
  Modest noise is needed.
- **No background beats background** here (0.054 vs 0.071), consistent with the 2-gain fit.

Owner decision pending (step 3, the simulator change, not started).

### GF readout, step 3: simulator change and full-network check (2026-12-15)

Owner approved step 3 at ΔV_th 4.0 mV, σ_GF 0.9 mV, no interneuron background. Commits
`66770c8` (per-neuron thresholds, multiple backgrounds, `gf_readout`, ADR 0007, G12) and `913a03d`
(fix: the threshold loop reused the name of the synaptic-weight array, so any GF spike with
outgoing synapses crashed; regression test added). 111 tests pass. Check:
`scripts/m2_gf_confirm.py`, `configs/m2_gf_confirm.yaml`, 100 trials per speed, GF spikes allowed.

**P(GF), network vs offline prediction** (either GF, onset to 300 ms after the stop; Wilson 95% CI):

| r/v (ms) | 8 | 14 | 40 | 70 | 140 |
|---|---|---|---|---|---|
| Network | 0.39 [0.30, 0.49] | 0.46 [0.37, 0.56] | 0.18 [0.12, 0.27] | 0.11 [0.06, 0.19] | 0.12 [0.07, 0.20] |
| Offline (200 trials × 10 noise draws) | 0.30 | 0.33 | 0.22 | 0.14 | 0.10 |
| von Reyn 2014 | 0.37 | 0.24 | 0.21 | 0.18 | 0.09 |

- **Consistent overall** (χ² 8.8, 5 df, p = 0.12), but the fast speeds run high (z = 1.6 at
  r/v 8, 2.2 at r/v 14). The network's trend is −29%/decade (offline −18; von Reyn −19.3);
  RMSE vs von Reyn 0.105 (offline 0.054). With 100 trials this isn't conclusive; a larger
  control run would settle it.
- **False alarms:** 0% of trials in the 400 ms before the loom in control (≤ 1% in any
  condition).

**First-spike timing (control):**
- **Before vs after the stop:** 100% of first spikes come before the 90° stop at r/v 8, 14, 70
  and 140; 94% at r/v 40 (6% in the tail).
- **Clustered at the voltage peak, not tail noise:**
  - within ±50 ms of the noise-free peak: 100% at r/v 8 and 14, 78% at r/v 40 (uniform
    expectation 26%, 22%, 14%);
  - within ±100 ms: 91% at r/v 70 and 67% at r/v 140 (uniform 19% and 11%);
  - r/v 140 median first spike −334 ms re collision, against the peak at −309 ms.

**Bursts and outputs (control):**
- **Exactly one spike per responding GF at every speed** (max 1). The earlier m2c bursts are
  gone.
- **TTMn follows 100% of GF spikes** within 0.5 ms.
- **DLMn: 0 spikes in every condition.** The flight-muscle output no longer fires: under
  in-degree normalisation PSI → DLMn is too weak. This is a regression to fix before M4.

**Silencing** (P(GF) at r/v 8 / 14 / 40 / 70 / 140):
- **LC4 silenced:** 0.00 / 0.02 / 0.01 / 0.04 / 0.08. Strongest loss at fast looms, as LC4's
  velocity role predicts.
- **LPLC2 silenced:** 0.02 / 0.01 / 0.03 / 0.01 / 0.00. Response nearly abolished.
- **GF silenced** (outputs removed): 0 TTMn and 0 DLMn spikes; the GF still crosses threshold
  (0.31 / 0.37 / 0.16 / 0.10 / 0.10), as expected.
- **All silencing directions hold** under the new readout.

### Closing the M2 baseline: parity, 300-trial check, PSI → DLMn (2026-12-15)

Owner asked for two items before freezing the baseline. Commits `dab8906` (parity check, 300-trial
config), `acd60bf` (fixed per-connection weights, PSI → DLMn calibration), ADR 0008, G13.

- **Parity is exact:** `scripts/m2_parity_check.py` rebuilt step 3's setup with GF spikes
  blocked, no GF noise, and step 1's seeds and trial count. The GF traces match step 1's
  bit for bit at r/v 8 and 14 (max difference 0.000 mV). GF thresholds −48.0 mV (rest + 4.0);
  GF noise σ_V 0.9 mV (σ_I 2.01), τ 5 ms.
- **300-trial control check** (`configs/m2_gf_confirm300.yaml`):

  | r/v (ms) | 8 | 14 | 40 | 70 | 140 |
  |---|---|---|---|---|---|
  | Network, 300 trials | 0.29 [0.25, 0.35] | 0.34 [0.29, 0.39] | 0.23 [0.18, 0.28] | 0.12 [0.09, 0.16] | 0.12 [0.09, 0.17] |
  | Offline prediction | 0.30 | 0.33 | 0.22 | 0.14 | 0.10 |
  | von Reyn 2014 | 0.37 | 0.24 | 0.21 | 0.18 | 0.09 |

  - **Network matches offline:** χ² 0.8, 5 df, p = 0.98; all |z| ≤ 0.64. The 100-trial
    excess at fast speeds was sampling noise.
  - **Speed trend −17.7%/decade, 95% CI [−22.2, −13.4]** (bootstrap); von Reyn −19.3 lies
    inside.
  - **RMSE vs von Reyn 0.063** (0.041 without r/v 8 and 14).
  - **False alarms ≤ 0.3%.** First spikes before the stop: 97–100%. At most 2 GF spikes per
    responding loom (one case, r/v 40). TTMn follow 100%.
- **PSI → DLMn** (ADR 0008):
  - PSI follows 100% of GF spikes; the loss was at PSI → DLMn (0.05–0.23 mV per PSI spike
    after normalisation; DLMn in-degree 7,444–11,260; 17–68 synapses per connection).
  - Calibrated as one fixed weight per connection. Every W from 50 to 300 mV gives 100%
    follow with exactly one DLMn spike per PSI spike.
  - The smallest-weight rule picks **50 mV**: GF → DLMn latency 7.2 ms; 0 spikes at rest
    (50 × 1 s); 0 PSI/TTMn/DLMn spikes with the GF silenced.
  - **Latency depends on W** (7.1 ms at 50 mV, 2.3 ms at 300 mV, PSI → DLMn) because of the
    uniform τ_syn/τ_m. The fly's GF → DLM latency is about 1.25 ms.

### M2 frozen baseline (2026-12-15)

Owner decision 2026-12-15: PSI → DLMn at 300 mV, freeze M2. **The frozen model:**
`configs/m2_baseline.yaml`, built by `drosophila.experiments.baseline.load_baseline`
(`tests/test_baseline.py`).

| Component | Frozen value | Where decided |
|---|---|---|
| Circuit | MaleCNS v1.0 escape subgraph v1 (1,099 neurons) | M0, ADR 0002 |
| Neuron model | Shiu et al. 2024 LIF; w_syn 0.275 mV (pinned) | ADR 0003, 0005 |
| Weights | sign × count × w_syn × 730 / (full-CNS in-degree + 311) | ADR 0005, G10 |
| Electrical synapses | GF → TTMn, GF → PSI: 8 mV jump (literature) | D2, G6 |
| PSI → DLMn | 300 mV per connection (calibrated) | ADR 0008, G13 |
| Encoder | von Reyn 2017 shapes, regularised NNLS deconvolution; LC4 15 Hz, LPLC2 10 Hz | G9–G10 |
| GF readout | threshold rest + 4.0 mV; own OU noise, SD 0.9 mV, τ 5 ms | ADR 0007, G12 |
| Interneuron background | none (ADR 0006 mechanism available, not used) | owner, 2026-12-15 |

**Final M2 numbers** (300 trials per speed; P(GF) = either GF, loom onset to 300 ms after the
90° stop):

| r/v (ms) | 8 | 14 | 40 | 70 | 140 |
|---|---|---|---|---|---|
| P(GF), model [95% CI] | 0.29 [0.25, 0.35] | 0.34 [0.29, 0.39] | 0.23 [0.18, 0.28] | 0.12 [0.09, 0.16] | 0.12 [0.09, 0.17] |
| von Reyn 2014 Fig. 1f | 0.37 | 0.24 | 0.21 | 0.18 | 0.09 |

- **Speed trend:** −17.7%/decade, 95% CI [−22.2, −13.4] (von Reyn −19.3). RMSE 0.063
  (0.041 without r/v 8 and 14).
- **False alarms ≤ 0.3%.** 97–100% of first spikes come before the stop, clustered at the GF
  voltage peak. At most one GF spike per responding loom (a single double at r/v 40).
- **First-spike size threshold** about 39° (offline fit; von Reyn 2014 about 40°).
- **Outputs:** TTMn, PSI and DLMn follow 100% of GF spikes. GF → DLMn latency 2.4 ms median
  (fly about 1.25 ms). At rest and with the GF silenced, 0 output spikes.
- **Silencing** (100 trials): LC4 silenced, P(GF) 0.00–0.08 (largest loss at fast looms);
  LPLC2 silenced, 0.00–0.03; GF silenced, no TTMn/PSI/DLMn output.

**Known limitations, parked (not M2 blockers):**
1. **r/v 8 vs 14.** Von Reyn's P drops from 0.37 to 0.24, but GF peak voltage is flat there,
   in his 2017 model and ours. It is plausibly a behavioural race with the slower,
   GF-independent long-mode takeoff (von Reyn 2014), which v1 doesn't model. It accounts for
   85% of the remaining error.
2. **Voltage shape.** No sustained post-stop hyperpolarisation (ours +0.01 to +0.05 mV,
   von Reyn −0.63 mV). Slow-loom peaks come late (r/v 80: −88 vs −172 ms re collision).
   Loom-driven inhibition onto the GF is small and fast (a copy of LC4), and 3-hop
   connectome paths supply no angular-size channel. Candidate mechanisms (LC4 large-angle
   suppression, GF shunting/adaptation, a size-gated inhibitory drive) are for a later phase.
3. **Timing floor.** The uniform 1.8 ms delay and τ_syn 5 / τ_m 20 ms kinetics give a GF → DLMn
   latency of 2.4 ms (fly about 1.25 ms; G7). The encoder ends LC drive about 8 ms before the
   loom stop, because it is fitted across von Reyn's instantaneous drop.
4. **The model runs at about 0.3× real time** (one fly); optimise after M4.

### M3 steps 1–2 done; full run held at the agreement check (2026-12-15)

Owner approved M3 steps 1–3 (stop early only if the full run disagrees with the frozen M2 CIs).
Commits `c3c5034` (runner), `5ce2a53` (report), plus a report fix (error bars clipped at 0).

- **Full run** `data/runs/m3/m3_full_20261215` (git `5ce2a53`, clean tree): 35 jobs, 4,415
  simulated trial-seconds, **334 s on 6 workers × 4 threads**.
- **E1 P(GF), 300 trials:** 0.28 / 0.40 / 0.20 / 0.11 / 0.12 at r/v 8 / 14 / 40 / 70 / 140.
  - Slope −19.6%/decade, 95% CI [−24.1, −15.0] (von Reyn −19.3).
  - Size threshold 45°, R² 0.79, n 335.
  - False alarms 0.
- **E2–E4:** as frozen.
  - Vm peaks 2.97 / 2.82 / 2.30 / 1.58 mV at r/v 10 / 20 / 40 / 80; post-stop +0.02 to +0.04
    vs −0.63 mV (parked).
  - Silencing directions hold; with the GF silenced, 0 outputs.
  - TTMn, PSI and DLMn follow 100%; GF → DLMn 2.4 ms; 0 spikes at rest.
- **Agreement check:** the report's rule (a speed agrees if either run's P lies inside the
  other's 95% CI) flags **r/v 14**: 0.40 [0.35, 0.46] against frozen 0.34 [0.29, 0.39]. The
  other four speeds agree.
  - A two-sample test finds no difference: per speed z = −0.44, 1.69, −0.81, −0.25, 0.01;
    r/v 14 p = 0.09; χ² 3.76, 5 df, p = 0.59.
  - **The rule is too strict:** with two identical models it flags ≥ 1 of 5 speeds 55% of
    the time (simulated).
  - r/v 14 across runs: 0.46 (100 trials), 0.34 (300), 0.40 (300); pooled 0.38 over 700.
- **Held per the owner's instruction:** no write-up until the owner decides.

### M3 complete (2026-12-15)

Owner approved finishing M3 without re-simulation. Commits `c3c5034` (runner), `5ce2a53`
(report), `16dd78f` (error-bar fix), `f78e6f2` (agreement rule), and the write-up commit.

- **Agreement rule** (owner): a per-speed two-proportion z test against the frozen M2 run
  (Bonferroni-corrected) plus an overall χ² test; flag only if χ² p < 0.05 or any corrected
  p < 0.01. **The full run is not flagged:** χ² 3.74, 5 df, p = 0.59; r/v 14 z = 1.68,
  corrected p = 0.46.
- **Final M3 numbers** (`data/runs/m3/m3_full_20261215`, `docs/m3_writeup.md`):
  - P(GF) 0.28 / 0.40 / 0.20 / 0.11 / 0.12 at r/v 8 / 14 / 40 / 70 / 140;
  - slope −19.6%/decade, 95% CI [−24.1, −15.0] (von Reyn −19.3);
  - size threshold 45°, R² 0.79;
  - 0 false alarms in 1,500 trials;
  - silencing directions hold;
  - TTMn, PSI and DLMn follow 100%; GF → DLMn 2.4 ms; 0 spikes at rest.
- **M3 "done when" is met:** config-driven, seeded, reproducible runs (identical across worker
  counts, tested); metrics and plots; write-up comparing to the papers.
- **Parked limitations are unchanged** (see "M2 frozen baseline").

### M4 step 0: Python 3.12 + FlyGym (2026-12-15)

Owner approved step 0 (and, ahead of time, a resumable `LIFNetwork.step` in step 3). ADR 0009.

- **Python 3.12.11.** The core library versions are unchanged. 119 tests pass, and the M1 Brian2
  equivalence test passes with Brian2 2.10.1. The M3 smoke run is bit-identical to 3.11.
- **FlyGym 2.1.1 / MuJoCo 3.16.0 work natively on Windows** (no WSL2).
  - Physics 0.69× real time (dt 0.1 ms, 66 actuated leg DoFs).
  - Offscreen rendering 21 ms per frame from recorded trajectories.
  - `scripts/m4_step0_benchmark.py`.
- **Unilateral vs bilateral TTMn** in M3's full run (`data/runs/m3/m3_full_20261215`):

  | Condition | Responding trials | TTMn left only | right only | both |
  |---|---|---|---|---|
  | Control (E1) | 335 | 160 | 148 | **27 (8%)** |
  | LC4 silenced | 15 | 6 | 9 | 0 |
  | LPLC2 silenced | 16 | 8 | 8 | 0 |
  | GF silenced | 114 (GF spikes) | – | – | 0 TTMn |

  - **The TTMn side always matches the GF side.** GF → TTMn is ipsilateral, and each GF has
    its own independent 0.9 mV noise (ADR 0007), so usually only one GF crosses threshold.
  - **Bilateral control trials are not simultaneous:** median 7.4 ms between sides (p90 36 ms,
    max 131 ms).
  - Bilateral share by r/v 8 / 14 / 40 / 70 / 140: 0.05 / 0.13 / 0.10 / 0.03 / 0.00.
  - **This needs an owner decision for ADR 0010** (unilateral TTMn → one-leg push, or coupled
    bilateral extension) before M4 step 1.

### M4 step 1: body, coupling, jump calibration (2026-12-15)

Owner decided coupled bilateral extension as the main mapping, with literal one-sided as a
sensitivity check (ADR 0010). Step 1 only, then stop.

- **Literature targets** (`validation_targets.md` §7):
  - von Reyn 2014: short-mode duration 5.4 ms (< 7 ms); GF → TTM 0.81 ms and GF → DLM 1.25 ms;
    wings rarely raised in short mode.
  - Phelan 2008 (verified) supports the coupled rationale: GF–GCI ShakB junctions are "believed
    to synchronize" the GFs, and PSI axons and TTMn dendrites synapse at the midline.
  - **Takeoff speed and angle are not available:** Card & Dickinson 2008 (J Exp Biol) was
    unreachable, so model speeds are unvalidated.
- **Body** (`src/drosophila/body/`):
  - `motor.py` reads M3's `spikes.parquet` into per-trial `MotorCommands`.
  - `takeoff.py` is the FlyGym fly with the TTMn jump (coupled or literal) and the once-per-trial
    DLMn force; no leg adhesion.
  - 6 tests (`tests/test_body.py`, skipped without FlyGym).
- **Jump calibration** (`scripts/m4_calibrate_jump.py`, `configs/m4_body.yaml`): gain 3,000,
  torque limit 300 µN·mm.
  - Coupled: TTM → liftoff 5.09 ms, 428 mm/s, launch 66°, roll −0.6°, tumbling about 10.7°/ms
    after takeoff.
  - Literal left-only: 224 mm/s, roll 45° at takeoff.
  - Without the DLM force the fly comes back down within 100 ms (max height 5.2 mm coupled,
    2.1 mm literal).
- **Physics speed:** actuated vs unactuated tarsi show no consistent difference (0.75–0.86× vs
  0.66–0.81× real time, 3 alternating repeats); tarsi stay actuated.

### M4 step 2: open-loop body on M3 spikes (2026-12-15)

Owner approved step 2 with three details (object geometry, frame/pitch/d_DLM checks, keep it
fast). Commits `7db0ca1` (suite, report, renders), `6151508` (escape scoring fix), plus the
report-title fix. ADR 0011 (object geometry and escape scoring). Run
`data/runs/m4/m4_open_loop_20261215b`: 1,086 trials simulated in 49 s on 6 workers, plus 4,964
no-spike trials scored analytically.

- **Takeoff = GF response:** every TTMn trial takes off, so P(takeoff) equals M3's P(GF):
  0.28 / 0.40 / 0.20 / 0.11 / 0.12 at r/v 8 / 14 / 40 / 70 / 140. 99–100% of takeoffs come
  before collision (median 13, 23, 64, 131 and 311 ms before).
- **Escape** (object r = 5 mm, coupled): P(escape) 0.16 / 0.40 / 0.20 / 0.11 / 0.12. Given a
  takeoff, 59% / 98% / 100% / 100% / 100% clear the object. At r/v 8 the fly rises only 13 ms
  before contact.
- **Sensitivity to object size:** with r = 2.5 mm nearly every takeoff escapes; with r = 10 mm
  the fast looms fail (r/v 8: 0%, 14: 21% of takeoffs).
- **Literal one-sided mapping** (sensitivity): 223 mm/s, |roll| 45° at takeoff. P(escape) 0.01 /
  0.26 / 0.20 / 0.11 / 0.12. One-sided trials escape 57–64%, two-sided 93% (coupled: 88–96%).
- **TTMn only (no DLM force):** the fly falls back (relanded 100%, max height 5.2 mm). P(escape)
  0.00–0.07; it escapes only some slow looms.
- **Silencing** (coupled): GF silenced, 0 takeoffs; LC4 silenced, 0.00–0.08; LPLC2 silenced,
  0.00–0.08. Takeoffs follow the GF.
- **Kinematics** (coupled, control; deterministic, identical in every trial):
  - TTM → liftoff 5.09 ms, 418 mm/s (attributed escape value 480 mm/s, −13%), launch 64°,
    pitch −47°.
  - The fly jumps **backward** and up, away from the object (about −4 mm in x).
- **Checks:**
  - 0 false takeoffs in 10 standing controls (max height 0.5 µm). *Correction (step 3):*
    this was the vertical figure, not drift. The standing fly creeps forward about 0.46 mm/s
    (62 µm in 134 ms; no leg adhesion). Step 2's physics starts 5 ms before the jump, so this
    doesn't affect its results.
  - **Pitch −47° is nose-up**, from the render and from the head rising 1.54 mm relative to the
    abdomen tip in 100% of coupled takeoffs.
  - **The DLM force is world +z:** centre-of-mass vertical speed SD 0.30 mm/s while tumbling.
  - **d_DLM sensitivity** (40 trials): DLM onset 3.11 ms after the GF (model) vs 1.25 ms
    (biological). Speed 418 vs 407 mm/s, launch 64 vs 65°, escape 0.93 vs 0.90. A small effect.
- **Renders** (`media/`, headless `render_trajectories`): escape at r/v 40 (coupled, literal,
  TTMn-only) and a standing control.
- **The body has no trial variability:** spread across trials comes only from brain timing and
  sides. Postural variation and pre-takeoff leaning (Card & Dickinson 2008) aren't modelled.

### M4 step 3: closed loop (2026-12-15)

Owner approved step 3 with two details: test stepping parity separately from the causal encoder,
and keep the 90° visual cap apart from the physical collision. ADR 0012, assumption G15. Commits
`06b0fe5` (resumable LIF), `100845d`/`3588c2d` (causal encoder), `974c514` (steppable body),
`e982943` (closed loop), `3c4a963` (near-miss θ fix, ADR). Run
`data/runs/m4/closed_loop_20261215b`: 50 trials (5 r/v × 10) in 106 s on 8 workers.

- **Stepping parity:**
  - `LIFNetwork.start()` + `advance()` is bit-identical to `run()`. Tested with time-varying
    rates, GF noise, per-neuron thresholds, silencing and recording, in chunks of 1, 7, 333 and
    10 × 300.
  - `run()` is unchanged: M3 smoke outputs (trials, spikes, Vm) are identical to the 3.12 run.
- **Causal encoder vs frozen NNLS** (`docs/figures/m4/causal_vs_nnls_vgf.png`; noise-free, GF
  spikes blocked, same 20 seeds):
  - Peak trial-mean V_GF agrees: 2.97 vs 2.99 mV at r/v 14, 2.32 vs 2.33 mV at r/v 40.
  - The causal peak comes later: 12 vs 22 ms before collision (r/v 14) and 29 vs 48 ms
    (r/v 40), just after the 90° stop instead of just before. NNLS looks ahead across the stop;
    the causal readout can't.
  - Encoder effect on spiking, open loop, 300 trials (M3's E1 seeds, only the encoder swapped;
    `scripts/m4_causal_e1.py`): P(GF) causal vs NNLS 0.45 vs 0.28 at r/v 8 (CIs disjoint),
    0.49 vs 0.40, 0.21 vs 0.20, 0.13 vs 0.11, 0.13 vs 0.12. The median first GF spike comes
    8–33 ms later. **The causal encoder makes fast looms more effective.**
- **(a) θ identical while standing:** before the first motor spike, max |Δθ| = 0 in all 50
  trials, by construction (the body joins at that spike; see G15 for why).
  - Every spike train is bit-identical to the same seed's open-loop causal run up to the motor
    onset (no divergence before it in any trial).
  - The 34 trials with no motor output are identical for the whole trial.
  - With motor output, the trains first differ 10–85 ms after the motor onset (≥ the 9 ms
    encoder delay).
- **(b) θ diverges after liftoff** (`docs/figures/m4/closed_loop_theta.png`). The fly jumps back
  and up, so the object shrinks in its view.
  - Takeoffs before the 90° stop (9 of 16): at the open-loop stop time the live θ is 2.8–81°
    instead of 90° (r/v 40 trial 7: 18°; r/v 70 trial 7: 2.8°; r/v 140: 12.6°).
  - At fast looms the disc reaches the eye plane within ~20 ms of takeoff: θ = 0 when it passes
    beside the fly.
- **(c) Closed vs open loop:**

  | r/v (ms) | closed loop (n = 10) | open loop, causal (n = 300) | open loop, NNLS, step 2 (n = 300) |
  |---|---|---|---|
  | 8 | 0.70 [0.40, 0.89] | 0.45 [0.39, 0.51] | 0.28 [0.23, 0.33] |
  | 14 | 0.20 [0.06, 0.51] | 0.49 [0.43, 0.54] | 0.40 [0.35, 0.46] |
  | 40 | 0.30 [0.11, 0.60] | 0.21 [0.16, 0.26] | 0.20 [0.16, 0.25] |
  | 70 | 0.30 [0.11, 0.60] | 0.13 [0.10, 0.18] | 0.11 [0.08, 0.15] |
  | 140 | 0.10 [0.02, 0.40] | 0.13 [0.10, 0.17] | 0.12 [0.09, 0.17] |

  P(takeoff), 95% Wilson CIs.
  - Against the open-loop causal encoder: all within CIs (Fisher p 0.11–1.0).
  - Against step 2 (NNLS): r/v 8 differs (Fisher p = 0.008; flagged by M3's per-speed
    Bonferroni rule, p < 0.01). That is the encoder effect above plus 10-trial sampling, not the
    loop: in every trial the closed loop's first GF spike and takeoff equal its same-seed
    open-loop causal run.
  - Pooled: 16/50 vs 335/1,500 (p = 0.12).
  - Timing: takeoff re collision at r/v 8 is −16.5 to +6.0 ms (closed) vs median −12.8 ms
    (open, NNLS); Mann–Whitney p = 0.03, not significant after Bonferroni. It is later, as
    expected from the causal encoder. At r/v 14–140 it agrees (p 0.13–0.57).
  - Escape (r = 5 mm): 0.20 / 0.20 / 0.30 / 0.30 / 0.10. At r/v 8 only 2 of 7 takeoffs escape: 2
    come after the projected collision and 3 less than 9 ms before it.
- **What the loop can and can't change here:** the takeoff decision (first GF spike) always
  comes before the brain sees any effect of the fly moving. The encoder delay is 9–10 ms and the
  legs start 0.71 ms after TTMn. So with a single, GF-driven takeoff, closing the loop changes
  what happens after the jump (θ, later spikes) but not P(takeoff) or its timing. It will matter
  for anything that acts on vision after movement starts: long-mode escapes, steering,
  re-takeoffs.
- **Two bugs found and fixed on the way:**
  - The standing body creeps. Fixed by having the body join at the first motor spike, and
    documented.
  - The live θ jumped to 180° after a near miss. Now 0° when the disc passes beside the eye.

### M4 complete (2026-12-15)

Write-up: `docs/m4_writeup.md`. Figures are in `docs/figures/m4/` and clips in
`docs/media/m4/`, copied from the gitignored run folders. No new simulations in step 4.

- **Exit criteria (CLAUDE.md §4: GF/descending output drives the FlyGym fly; the stimulus
  responds to fly position):** both met.
  - Open-loop run `m4_open_loop_20261215b` (git `6151508`): takeoff follows the GF, and GF
    silenced gives 0 takeoffs.
  - Closed-loop run `closed_loop_20261215b` (git `3c4a963`): θ comes from the live eye and
    diverges after liftoff, and P(takeoff) is within CIs of open loop.
  - ADRs 0009–0012, G14–G15. 139 tests pass; CI green.
- **Encoder trade-off (r/v 8):**
  - The frozen NNLS encoder (M2/M3, unchanged) looks ahead and ends LC4 drive 15 ms before
    collision.
  - The causal encoder (closed loop only) drives until 1 ms after it: 32% more LC4 drive,
    concentrated around the stop.
  - Result: P(GF) 0.28 → 0.45 and first GF spikes 10 ms later. Many r/v 8 takeoffs then land
    near or after collision.
  - Von Reyn 2014's 0.37 lies between the two encoders.
- **Standing creep (0.46 mm/s, no adhesion):** joining the body at the first motor spike is
  exact for a stationary GF-driven ballistic takeoff. Fixing the creep (adhesion released at
  takeoff, or friction tuning) is a prerequisite for postural leaning and long-mode escapes.
- **M4 is closed.** In this setup the loop can't change the takeoff decision (it comes before
  any visual feedback), only what happens after the jump.

### 3D phase 1: flat-arena predator approaches (2026-12-15)

The owner froze brain changes (`load_baseline()`, `lif.py`, M2/M3) and asked for 3D environment
simulations in two phases. Phase 1 is done; phase 2 (obstacles, slopes and perches, more
cameras) waits for the owner's review. Write-up `docs/threat3d_phase1.md`, ADR 0013, G16. Run
`data/runs/3d/phase1_20261215` (git `772a903`): 384 trials in 311 s on 8 workers.

- **1A (the gate):** passed.
  - Tarsal adhesion (gain 10, released at TTM onset) stops the creep: 936 µm → 0.0 µm over
    2.2 s.
  - The jump stays within tolerance: 4.89–4.99 ms, 418 mm/s, independent of standing time.
  - Physics RTF about 1.2.
- **The body now runs continuously from t = 0** with a visible mocap sphere. The encoder sees
  the exact sphere projection, 2 arcsin(r/D), capped at 90°, and contact is the exact
  sphere-to-geom distance.
- **Bug fixed:** `Body.weight` summed the world's mass, and MuJoCo gives the mocap sphere about
  1 µg (+0.1% DLM force). It now uses the fly's own mass; the plain model's value is unchanged.
- **1B:**
  - P(escape) is 0–0.12 in every size × speed cell; P(takeoff) is 0.38 / 0.42 / 0.21 / 0.04.
  - The GF fires near θ = 90° (median 74–94°), and a sphere reaches the eye only 0.41 r/v later.
  - All 22 escapes took off at least 9.8 ms before contact.
  - Dives are worse: the fly's up-and-back jump goes into the dive path.
  - Five clips in `docs/media/3d/`.

### 3D phase 2: perch, slope, ceiling, rolling sphere (2026-12-15)

Body and arena only (brain frozen). Write-up `docs/threat3d_phase2.md`, ADR 0014, G17. Run
`data/runs/3d/phase2_20261215b` (git `9ab0723`): 300 trials in 219 s on 8 workers. Seeds as
phase 1, so the perch, slope and ceiling brains equal phase 1's flat brains (identical takeoff
decisions in 100% of trials).

- **Slope adhesion check (30°, facing downhill):**
  - Drift 0.06 µm in 2.2 s with adhesion, 6.5 mm without (the fly slides).
  - Released on the first step at or after the TTM onset, in every trial.
  - TTM → liftoff 5.09 ms.
  - Launch 79.7° in the world, 70.2° relative to the surface, slightly forward (towards the
    threat).
- **Outcomes** (r = 5 mm; of the 5 paired takeoffs that escape on the flat):
  - perch: all 5 still escape;
  - perch with TTMn only (ballistic hop): 4 become hits;
  - slope: 2 become hits;
  - ceiling: all 5 become hits (19 of 20 takeoffs hit the slab 9.4 ms after liftoff; 0 of 60
    escape).
  - The rolling sphere (centre at z = r): P(escape) 0.03 / 0.07 at r/v 14 / 40.
- **Five two-camera composites** in `docs/media/3d/p2_*.mp4`, trimmed to 50 ms before the loom
  onset.
- **Bug fixed:** the rolling re-aim leaked into the drift reference (3.84 mm, a measurement
  artefact). It's fixed, a regression test added, and the run repeated with identical outcomes.

## In progress

Nothing is half-written; every change is committed. **3D phases 1 and 2 are done** (`docs/threat3d_phase1.md`, `docs/threat3d_phase2.md`). Waiting for the owner to choose what comes next.

## Decisions made

| Decision | Choice | Where it's recorded |
|---|---|---|
| Code license | **Apache-2.0.** The data is CC-BY 4.0, credited to Janelia FlyEM in the README. | `LICENSE`, README, CLAUDE.md §2 |
| Token route | The token is read **only** from the environment variable `NEUPRINT_APPLICATION_CREDENTIALS`, set as a Windows *User* variable. No `.env` loader is used. A missing token raises `MissingTokenError` with setup instructions. The token never goes in the repo. | `neuprint_client.py`, ADR 0001 |
| Configs | **Plain YAML, not Hydra.** We'll revisit only if the M3 parameter sweeps need it. PyYAML gets added when the first config is written. | ADR 0001, CLAUDE.md §7 |
| Caching | neuPrint results are saved as Parquet in `data/cache/<dataset>/<name>.parquet`, keyed by dataset so a version bump never serves stale results. Re-query with `--refresh` or by deleting the file. | `connectome/cache.py`, ADR 0001 |
| CI | A minimal GitHub Actions workflow (ruff lint and format, offline tests, no token), **written 2026-12-10**. Network tests are deselected by default (`-m 'not network'`), so CI needs no secrets. | `.github/workflows/ci.yml`, ADR 0001 |
| Tooling | uv with Python 3.11 pinned. Runtime dependencies: neuprint-python, pandas and pyarrow. Dev dependencies: pytest and ruff. matplotlib and PyYAML were added at task 6. Others are added only when needed: torch at M1, navis or scipy only if used directly. Ruff line length is 100, and ruff skips `*.md`. | ADR 0001 |
| Layout | src layout, package `drosophila`. No empty placeholder modules: `sim/` and `experiments/` don't exist yet. | ADR 0001 |

### Working agreement (from the owner)

- Propose a plan before each milestone or task group, and wait for approval.
- Make **small, focused commits, one per step.** Run ruff and pytest before each commit. The owner reviews every diff. **Don't push** unless asked.
- Never fabricate neuron names or paper results. Confirm exact cell-type strings (LC4, LPLC2, TTMn) by querying the data.

## Open questions

1. ~~**Which neurotransmitter column sets the sign.**~~ **Decided 2026-12-10:** the task 5 sign rule (`consensusNt`, no extra cutoff), approved by the owner.
   Record the choice in `docs/assumptions.md` once it's approved.
2. ~~**Minimum synapse count for the subgraph.**~~ **Decided 2026-12-10: 5 synapses per
   connection** (approved by the owner). See the task 3 table. Record it in `docs/assumptions.md`
   at task 7.
3. ~~**Bulk download.**~~ **Done 2026-12-10.** See "Bulk data download" above.
4. **FlyGym on Windows (M4).** This hasn't been verified, and the fallback is WSL2. Decide at the start of M4. It doesn't block M0–M3.
5. **Gap-junction partners of the Giant Fiber.** These are missing from the connectome data.
   Each one has to be verified against the literature, with a citation, before being added as a `literature` edge.

## Next step

This plan for M0 tasks 3–7 is approved. Do it one commit per step. Tasks 3–7 are done.

3. ~~**Inputs to DNp01:**~~ (done) fetch all upstream partners and rank them by synapse count, grouped by cell type and split by side. Confirm the exact LC4 and LPLC2 type strings by querying. Check that they rank near the top.
4. ~~**Outputs of DNp01 in the nerve cord:**~~ (done) first check the actual brain-region names in the data, then use `superclass`/`class` to find motor-related targets. List the known targets that are missing because they connect through electrical synapses, with verified citations.
5. ~~**Neurotransmitter fields:**~~ (done; the sign rule awaits approval) compare how the columns agree and how their confidence values are distributed. Propose the sign rule.
6. ~~**Subgraph extraction:**~~ (done) write `src/drosophila/connectome/subgraph.py`. It starts from DNp01 and follows connections upstream and downstream to a depth set in a config file, keeping only connections above a minimum synapse count. Each connection records its synapse count, sign and `source` (`connectome`, `literature` or `assumed`). Save the result to `data/processed/*.parquet` and plot it grouped by cell type. Add offline tests on a small made-up graph. **This adds matplotlib and PyYAML as dependencies** (approval needed).
7. ~~**Docs:**~~ (done) write `docs/assumptions.md` and start `docs/validation_targets.md`. Any citation that can't be verified is marked unverified.

Then: ~~`scripts/download_data.py`~~ (done), ~~the GitHub Actions CI workflow~~ (done). **M0 is complete.**

~~Propose a plan for M1~~ (done: M1 complete 2026-12-11).

~~Propose a plan for M2~~ (done; M2 run 2026-12-11).

**After two calibration revisions (2026-12-12), the next owner decision is structural:**
- (a) drive the GF's missing inhibitory inputs, by expanding the subgraph upstream from the
  optic lobe or by giving inhibitory populations their own encoder;
  **Decided 2026-12-14:** expand for the major parts, assumptions for the lesser ones. Owner
  conditions for step 2: no assumed loom curve for unmeasured or non-loom VPN types (keep
  them silent); feedforward VPN types become population drives, not cells (~1.2k neurons);
  von Reyn's inhibitory term only behind an ablation flag, never in the main run; path signs
  checked (disinhibition reported separately); calcium lag handled. Step 1 done
  (see "Inhibition expansion, step 1").
- ~~(b) review the PSI → GF feedback sign (assumption C7) and the bursts it causes.~~
  Done 2026-12-13: sign kept; PSI → GF is not the burst cause (see "PSI → GF review").

**Decided 2026-12-12: option 1, extended.** Fit w_syn plus both encoder gains against two
targets together: von Reyn 2017 GF voltage at r/v = 20 and 80 ms, and von Reyn 2014's GF
spiking trend over loom speed. Hold out r/v = 10 and 40 ms. **Done (see "M2 revision"): it
didn't fix the speed trend. The diagnosis points at the encoder; an inverse-filter encoder is
proposed.** The options were:
1. **Fit w_syn for the GF's inputs as well,** so LC rates can be realistic. This is the
   alternative the owner declined in M2 decision 2.
2. **Fit to GF spiking** (von Reyn 2014's speed dependence and threshold) instead of the
   average voltage.
3. **Add the undriven inhibitory inputs** by expanding the subgraph further upstream
   (ADR 0004).
4. **Accept M2 as is.** The directions hold; the quantitative mismatch is documented.

Still open from M2: Ache 2019's full text (paywalled), and short vs long escape, which needs a
non-GF route or the body (M4).

**2026-12-15: M2 is complete and frozen** (see "M2 frozen baseline"). The calibration history
above is kept as a record. **Next step: propose the M3 plan** (config-driven, seeded runner,
metrics and plots, write-up against the papers), building on `configs/m2_baseline.yaml` and
`experiments.baseline.load_baseline`. Wait for owner approval before writing M3 code.

**2026-12-15: M3 is complete** (see "M3 complete"). **Next step: propose the M4 plan** (FlyGym
body: GF/descending output drives takeoff; stimulus responds to the fly's position), consuming
the frozen baseline via `load_baseline()` and the spike format in `docs/m3_outputs.md`. Wait
for owner approval before writing M4 code.

**2026-12-15: M4 is complete** (see "M4 complete" and `docs/m4_writeup.md`). **Next step: the
owner picks the next milestone.** Candidates named so far: simulator speedup, GF–GCI bilateral
coupling, long-mode/post-stop dynamics (which first needs the standing creep fixed). Propose a
plan and wait for approval before writing code.

**2026-12-15: 3D phase 1 is done** (see "3D phase 1"). **Next step: owner review, then phase 2** (static obstacles, slopes/perches, multi-camera showcases) through `body/arena.py`.

**2026-12-15: 3D phase 2 is done** (see "3D phase 2"). README refreshed with the full pipeline. **Next step: the owner chooses** (candidates so far: simulator speedup, GF–GCI bilateral coupling, long-mode/post-stop dynamics). Propose a plan and wait for approval.
