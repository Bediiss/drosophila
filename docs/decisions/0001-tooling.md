# ADR 0001: Tooling and project layout

- Status: accepted
- Date: 2026-12-10

## Context

M0 needs a reproducible Python environment, neuPrint access, and a layout that can grow into
the simulator (M1) and experiment runner (M3) without rework. The owner develops on Windows 11.

## Decisions

1. **uv for environments, Python 3.11 pinned, `uv.lock` committed.** This gives one command
   (`uv sync`) for exact, reproducible installs. Reproducibility is a project rule (CLAUDE.md §8).
2. **src layout, package `drosophila`.** This keeps tests running against the installed package
   rather than the working directory.
3. **Minimal dependencies, added when needed.** Runtime dependencies are neuprint-python, pandas
   and pyarrow. Dev dependencies are pytest and ruff. matplotlib arrives with M0 task 6 (plots),
   torch with M1, and navis or scipy only if code needs them directly. (scipy is already present
   as a transitive dependency of neuprint-python.)
4. **Plain YAML configs, not Hydra.** Our configs are small. Hydra's composition and override
   machinery isn't worth its learning curve or its dependency weight yet. We'll revisit if the
   M3 sweeps need it.
5. **The token comes only from the env var `NEUPRINT_APPLICATION_CREDENTIALS`.** No `.env`
   loader dependency. `.env` is gitignored anyway.
6. **neuPrint results are cached as Parquet in `data/cache/<dataset>/`.** This avoids repeated
   server load and makes exploration fast. The cache is keyed by dataset, so a version bump
   never serves stale results.
7. **Network tests are marked `network` and deselected by default.** CI and offline runs need no
   token.
8. **Ruff for linting and formatting, line length 100. Markdown is excluded** so that ruff doesn't
   rewrite code blocks in docs.
9. **LF line endings via `.gitattributes`.** This keeps diffs clean between Windows and the
   Linux CI.

## Open questions

- **FlyGym on Windows (M4).** FlyGym and NeuroMechFly target Linux and macOS. MuJoCo itself runs
  on Windows, but we haven't verified FlyGym's support or its rendering stack there. The fallback
  is to run M4 under **WSL2**. We'll decide at the start of M4 with a quick install test. M0–M3
  don't depend on this, because the simulator is headless, pure PyTorch.

## Consequences

- Contributors need uv installed.
- The first query against any new cell type hits the network. Later queries read from disk.
  Use `--refresh` (or delete the file) to re-query.
