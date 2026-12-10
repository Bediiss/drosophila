# Drosophila: a connectome-powered virtual fly

A virtual *Drosophila melanogaster* whose sensory processing and behavior come from a neural
model grounded in real synaptic connectivity from the Janelia **MaleCNS v1.0** connectome.

The first target circuit is looming stimulus → LC4 / LPLC2 → Giant Fiber (DNp01) → escape.

Status: **M0 complete** (data access and circuit extraction). Nothing is simulated yet; M1
(baseline simulator) is next. See `docs/STATUS.md` for progress, `docs/assumptions.md` for every modelling
assumption, and `docs/validation_targets.md` for the published results the model must match.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
uv sync
uv run pytest            # offline tests
uv run ruff check .
```

neuPrint access: log in at https://neuprint.janelia.org, copy your API token from the account
page, and set it as the environment variable `NEUPRINT_APPLICATION_CREDENTIALS`. Never commit it.

```bash
uv run python scripts/check_neuprint.py   # verify access, fetch DNp01 (cached in data/cache/)
uv run pytest -m network                   # integration tests (need the token)
```

Bulk data (pinned file versions, MD5-verified; files go to `data/raw/`, never committed):

```bash
uv run python scripts/download_data.py --dry-run   # list files and sizes
uv run python scripts/download_data.py             # core group, ~1.9 GB
uv run python scripts/check_bulk.py                # bulk files vs neuPrint, for the Giant Fiber
```

M0 circuit analysis (each script caches its queries in `data/cache/`):

```bash
uv run python scripts/dnp01_inputs.py       # Giant Fiber inputs ranked by cell type
uv run python scripts/dnp01_outputs.py      # Giant Fiber outputs in the nerve cord
uv run python scripts/dnp01_nt.py           # neurotransmitter columns compared
uv run python scripts/extract_subgraph.py   # signed escape subgraph -> data/processed/
```

## Scientific caveats

1. **A connectome is structure, not an executable brain.** Dynamics, synaptic time constants,
   sensory transduction and motor output are modeled approximations.
2. **Electrical synapses are missing.** EM connectomes capture chemical synapses only. The giant
   fiber pathway depends heavily on gap junctions; these are added from literature in a separate,
   clearly labeled layer.
3. **Signs are predicted, not measured.** Excitatory/inhibitory sign comes from neurotransmitter
   predictions (`consensusNt`); glutamate = inhibitory is an assumption. See `docs/assumptions.md`.
4. **Weights are synapse counts times a global scale.** An assumption, not ground truth.
5. **One animal.** No individual variability; left/right symmetry is the only internal
   consistency check.

## Data attribution

This project uses the **MaleCNS v1.0** connectome, produced by the Janelia FlyEM project
(HHMI Janelia Research Campus) with collaborators at the University of Cambridge, MRC Laboratory
of Molecular Biology and Google Research. The data is licensed under
[CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/). See
https://male-cns.janelia.org/ for the dataset and its citation.

This project is independent and is not affiliated with or endorsed by any of these institutions.

## License

Code: Apache-2.0 (see `LICENSE`). Data: CC-BY 4.0, Janelia FlyEM (see above).
