# Project status and handoff

Last updated: 2026-12-10. Read this together with `CLAUDE.md` (the project brief) and
`docs/decisions/0001-tooling.md` before starting work.

## Where we are

**Milestone M0 (data access and circuit extraction): tasks 1–4 of 7 are done.**
The plan for tasks 3–7 was **approved by the owner on 2026-12-10**, including adding matplotlib
and PyYAML at task 6. Task 5 is next.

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

## In progress

Nothing is half-written. Every change is committed. The work is paused at the plan-approval point for tasks 3–7.

## Decisions made

| Decision | Choice | Where it's recorded |
|---|---|---|
| Code license | **Apache-2.0.** The data is CC-BY 4.0, credited to Janelia FlyEM in the README. | `LICENSE`, README, CLAUDE.md §2 |
| Token route | The token is read **only** from the environment variable `NEUPRINT_APPLICATION_CREDENTIALS`, set as a Windows *User* variable. No `.env` loader is used. A missing token raises `MissingTokenError` with setup instructions. The token never goes in the repo. | `neuprint_client.py`, ADR 0001 |
| Configs | **Plain YAML, not Hydra.** We'll revisit only if the M3 parameter sweeps need it. PyYAML gets added when the first config is written. | ADR 0001, CLAUDE.md §7 |
| Caching | neuPrint results are saved as Parquet in `data/cache/<dataset>/<name>.parquet`, keyed by dataset so a version bump never serves stale results. Re-query with `--refresh` or by deleting the file. | `connectome/cache.py`, ADR 0001 |
| CI | A minimal GitHub Actions workflow (ruff plus offline tests, no token) is **planned for the end of M0 and not written yet**. Network tests are deselected by default (`-m 'not network'`), so CI needs no secrets. | ADR 0001 |
| Tooling | uv with Python 3.11 pinned. Runtime dependencies: neuprint-python, pandas and pyarrow. Dev dependencies: pytest and ruff. Others are added only when needed: matplotlib at task 6, torch at M1, navis or scipy only if used directly. Ruff line length is 100, and ruff skips `*.md`. | ADR 0001 |
| Layout | src layout, package `drosophila`. No empty placeholder modules: `sim/` and `experiments/` don't exist yet. | ADR 0001 |

### Working agreement (from the owner)

- Propose a plan before each milestone or task group, and wait for approval.
- Make **small, focused commits, one per step.** Run ruff and pytest before each commit. The owner reviews every diff. **Don't push** unless asked.
- Never fabricate neuron names or paper results. Confirm exact cell-type strings (LC4, LPLC2, TTMn) by querying the data.

## Open questions

1. **Which neurotransmitter column sets the sign**, and with what confidence cutoff? Decide
   at task 5 by comparing the columns across DNp01's partners. Record the choice in `docs/assumptions.md`.
2. ~~**Minimum synapse count for the subgraph.**~~ **Decided 2026-12-10: 5 synapses per
   connection** (approved by the owner). See the task 3 table. Record it in `docs/assumptions.md`
   at task 7.
3. **Bulk download.** M0's "done when" requires `scripts/download_data.py`, but it isn't in
   the CLAUDE.md §10 task list. Check the file sizes in `gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/` before writing the script. Pin the dataset version and the checksums.
4. **FlyGym on Windows (M4).** This hasn't been verified, and the fallback is WSL2. Decide at the start of M4. It doesn't block M0–M3.
5. **Gap-junction partners of the Giant Fiber.** These are missing from the connectome data.
   Each one has to be verified against the literature, with a citation, before being added as a `literature` edge.

## Next step

This plan for M0 tasks 3–7 is approved. Do it one commit per step. Tasks 3 and 4 are done.

3. ~~**Inputs to DNp01:**~~ (done) fetch all upstream partners and rank them by synapse count, grouped by cell type and split by side. Confirm the exact LC4 and LPLC2 type strings by querying. Check that they rank near the top.
4. ~~**Outputs of DNp01 in the nerve cord:**~~ (done) first check the actual brain-region names in the data, then use `superclass`/`class` to find motor-related targets. List the known targets that are missing because they connect through electrical synapses, with verified citations.
5. **Neurotransmitter fields:** compare how the columns agree and how their confidence values are distributed. Propose the sign rule.
6. **Subgraph extraction:** write `src/drosophila/connectome/subgraph.py`. It starts from DNp01 and follows connections upstream and downstream to a depth set in a config file, keeping only connections above a minimum synapse count. Each connection records its synapse count, sign and `source` (`connectome`, `literature` or `assumed`). Save the result to `data/processed/*.parquet` and plot it grouped by cell type. Add offline tests on a small made-up graph. **This adds matplotlib and PyYAML as dependencies** (approval needed).
7. **Docs:** write `docs/assumptions.md` and start `docs/validation_targets.md`. Any citation that can't be verified is marked unverified.

Then: `scripts/download_data.py` (open question 3), and finally the GitHub Actions CI workflow, which closes M0.
