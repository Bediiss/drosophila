# ADR 0009: FlyGym 2.1.1 body on Python 3.12, natively on Windows

Date: 2026-12-15. Status: accepted (owner approved M4 step 0).

## Context

M4 needs the FlyGym / NeuroMechFly body (CLAUDE.md, locked decision). ADR 0001 left open whether
FlyGym runs on Windows or needs WSL2. FlyGym 2.1.1 (PyPI) requires Python ≥ 3.12; the project
was pinned to 3.11.

## Decision

- **Python 3.12** for the whole project (`requires-python >=3.12,<3.13`, `.python-version` 3.12,
  ruff target py312). One environment, so the closed-loop mode (M4 step 3) can couple brain and
  body in one process.
- **FlyGym 2.1.1 in an optional `body` dependency group** (`uv sync --group body`), not in the
  default install or CI. It brings MuJoCo 3.16.0, numba, imageio-ffmpeg and others.
- **The `reference` group moves to Brian2 ≥ 2.10** (2.9 was the last for 3.11); the NumPy < 2.4
  cap is dropped with it. The lock resolves Brian2 2.10.1.
- **The body model is `NeuroMechFlyWithSeparateTrochanterFemur`.** Wings are not actuated
  (NeuroMechFly has no wing DoFs); DLMn output is an abstraction (ADR 0010, M4 step 1).
- **Native Windows; no WSL2 needed.**

## Verification (M4 step 0)

- **Library versions unchanged:** Python 3.12.11 with numpy 2.3.5, torch 2.15.0 (CPU), pyarrow
  26.0.1 and pandas 3.1.2, the same versions as under 3.11.
- **Tests:** all 119 pass, 1 skipped, the network test deselected. With the reference group, the
  M1 Brian2 equivalence test also passes (Brian2 2.10.1).
- **M3 smoke run on 3.12** (`scripts/m3_run.py --smoke`): trials, spikes and Vm are
  **bit-identical** to the 3.11 smoke run.
- **FlyGym on Windows** (`scripts/m4_step0_benchmark.py`, `data/runs/m4_step0/benchmark.json`):
  - The fly builds in 0.55 s and stands at a 1.10 mm thorax height.
  - Timestep 0.1 ms. Physics runs at **0.69× real time** with all 66 leg DoFs
    position-actuated (0.73× with the trajectory recorder). That's below FlyGym's stated ~2×
    on CPU, whose benchmark conditions aren't stated.
  - Offscreen rendering works on Windows through `render_trajectories` from a recorded
    trajectory: 304 frames at 320 × 240 in 6.3 s (21 ms per frame).
  - Middle-leg DoFs available for the TTM jump: `lm_coxa-lm_trochanter-pitch/roll`,
    `lm_femur-lm_tibia-pitch`, coxa yaw/pitch/roll and tarsal pitches.

## Consequences

- **Runtime estimate revised.** Physics at about 0.7× real time, not 2×, roughly triples
  the M4 open-loop physics estimate. Actuating fewer DoFs (e.g. tarsi passive) may speed it
  up; that's measured in step 1.
- **Brian2 version for M1.** Brian2 2.10.1 replaces 2.9.x for the M1 reference; the
  equivalence test confirms nothing changed.
