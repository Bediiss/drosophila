# Project status and handoff

Last updated: 2026-12-10. Read this together with `CLAUDE.md` (the project brief) and
`docs/decisions/0001-tooling.md` before starting work.

## Where we are

**Milestone M0 (data access and circuit extraction): tasks 1–3 of 7 are done.**
The plan for tasks 3–7 was **approved by the owner on 2026-12-10**, including adding matplotlib
and PyYAML at task 6. Task 4 is next.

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

  **Proposed default: 5.** It drops 38% of connections but only 2.8% of synapses. This choice
  still needs the owner's approval, and gets recorded in `docs/assumptions.md` at task 7.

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
2. **Minimum synapse count for the subgraph.** The proposed default is 5 (see the task 3
   table). It still needs the owner's approval.
3. **Bulk download.** M0's "done when" requires `scripts/download_data.py`, but it isn't in
   the CLAUDE.md §10 task list. Check the file sizes in `gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/` before writing the script. Pin the dataset version and the checksums.
4. **FlyGym on Windows (M4).** This hasn't been verified, and the fallback is WSL2. Decide at the start of M4. It doesn't block M0–M3.
5. **Gap-junction partners of the Giant Fiber.** These are missing from the connectome data.
   Each one has to be verified against the literature, with a citation, before being added as a `literature` edge.

## Next step

This plan for M0 tasks 3–7 is approved. Do it one commit per step. Task 3 is done.

3. ~~**Inputs to DNp01:**~~ (done) fetch all upstream partners and rank them by synapse count, grouped by cell type and split by side. Confirm the exact LC4 and LPLC2 type strings by querying. Check that they rank near the top.
4. **Outputs of DNp01 in the nerve cord:** first check the actual brain-region names in the data, then use `superclass`/`class` to find motor-related targets. List the known targets that are missing because they connect through electrical synapses, with verified citations.
5. **Neurotransmitter fields:** compare how the columns agree and how their confidence values are distributed. Propose the sign rule.
6. **Subgraph extraction:** write `src/drosophila/connectome/subgraph.py`. It starts from DNp01 and follows connections upstream and downstream to a depth set in a config file, keeping only connections above a minimum synapse count. Each connection records its synapse count, sign and `source` (`connectome`, `literature` or `assumed`). Save the result to `data/processed/*.parquet` and plot it grouped by cell type. Add offline tests on a small made-up graph. **This adds matplotlib and PyYAML as dependencies** (approval needed).
7. **Docs:** write `docs/assumptions.md` and start `docs/validation_targets.md`. Any citation that can't be verified is marked unverified.

Then: `scripts/download_data.py` (open question 3), and finally the GitHub Actions CI workflow, which closes M0.
