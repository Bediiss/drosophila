# Drosophila: a connectome-powered virtual fly

A virtual *Drosophila melanogaster* whose escape behaviour comes from a spiking model of real
synaptic wiring, from the Janelia **MaleCNS v1.0** connectome, driving a physics fly body
(FlyGym / NeuroMechFly) that jumps away from 3D looming threats.

```
looming threat (3D sphere) → LC4 / LPLC2 encoder → connectome LIF network (1,099 neurons)
   → Giant Fiber (DNp01) → TTMn / PSI → DLMn → FlyGym body (jump + wing force) → fly moves
   → what it sees changes (closed loop, every 0.1 ms)
```

It also runs as a live 3D sandbox in the browser. A spider and a bird hunt the fly, and nothing
scripts its escapes: it jumps only when the simulated Giant Fiber spikes. You can rewind, silence
the Giant Fiber and replay the same strike to see the fly get caught.

## Quick start: the 3D sandbox

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you) and internet access in
the browser. The connectome data isn't in this repository, so set it up once: a free neuPrint
account (log in at https://neuprint.janelia.org and copy the API token from your account page) and
a 1.9 GB download.

```bash
git clone https://github.com/Bediiss/drosophila.git
cd drosophila
export NEUPRINT_APPLICATION_CREDENTIALS="<your token>"
# PowerShell: $env:NEUPRINT_APPLICATION_CREDENTIALS = "<your token>"

# once, in this order
uv run python scripts/extract_subgraph.py          # the 1,099-neuron circuit, from neuPrint (~1 min)
uv run python scripts/download_data.py             # bulk files (~1.9 GB)
uv run python scripts/indegree_table.py            # synapse totals used to scale the weights

uv run --group world python -m drosophila.world    # opens http://127.0.0.1:8765
```

Keys: `A` spider attack, `S` bird swoop, `1` follow the fly, `2` overview, `3` fly-eye POV, `H` clean
HUD, `Space` pause, `Left` back 2 s (`Shift+Left` 100 ms), `L` live. More in
[the sandbox section](#sandbox-play-with-the-real-brain-in-3d-side-project-on-top-of-v100).

**Status:** milestones M0–M4 complete, plus 3D environment phases 1 and 2. The brain model is
frozen; see `docs/STATUS.md` for the full record.

- Every modelling assumption is in `docs/assumptions.md`.
- Every non-obvious design choice has an ADR in `docs/decisions/` (0001–0014).
- Published targets are in `docs/validation_targets.md`.

![3D sandbox: a spider lunges, the Giant Fiber fires and the fly launches, with the Brain X-ray HUD and fly-eye inset](docs/assets/sandbox_hero.png)

https://github.com/user-attachments/assets/8758bc96-ba62-48ed-9827-0a50278da643



*Interactive 3D sandbox: a spider lunges, the live Giant Fiber cascade fires (LC4 / LPLC2 → GF → TTMn → DLMn) and the fly jumps.*\
*Watch through the Fly-Eye POV, rewind deterministically, silence a single neuron and replay the same strike.*

## Pipeline

| Milestone | What it is | Key result | Write-up |
|---|---|---|---|
| **M0** data + circuit | MaleCNS v1.0 via neuPrint and bulk files; escape subgraph (1,099 neurons, 332 types) | LC4 and LPLC2 rank #1 and #2 of 454 Giant Fiber input types (17.3% and 13.2% of attributed synapses) | `docs/STATUS.md` (M0) |
| **M1** simulator | PyTorch leaky integrate-and-fire (Shiu et al. 2024 parameters) | Reproduces Shiu et al. 2024's sugar → MN9 result on FlyWire (5/5 conditions within ±10%, r ≥ 0.999); spike-identical to Brian2 on test networks | `docs/STATUS.md` (M1) |
| **M2** escape model | Synthetic LC4/LPLC2 encoder (von Reyn 2017 shapes), in-degree weight normalisation, GF readout, literature gap junctions (GF → TTMn, GF → PSI) | Looms drive the GF and the motor outputs; silencing LC4, LPLC2 or the GF changes them in the published direction | `configs/m2_baseline.yaml` (frozen) |
| **M3** experiment runner | Config-driven, seeded, parallel suite; report vs papers | Speed dependence matches von Reyn 2014 (−19.6% per decade of r/v vs −19.3%); constant 45° size threshold; TTMn, PSI and DLMn follow the GF 1:1 | `docs/m3_writeup.md` |
| **M4** body + closed loop | FlyGym body: TTMn → middle-leg jump (TTM → liftoff 5.09 ms, calibrated to von Reyn 2014's 5.4 ms), DLMn → wing force; causal encoder from the fly's live eye position | Takeoff follows the GF; the loop can't change the takeoff decision (it comes before visual feedback), only what happens after | `docs/m4_writeup.md` |
| **3D phase 1** | Continuous physics from t = 0 (tarsal adhesion), visible sphere, exact contact; size × speed × dive matrix | The GF fires at about θ = 90°, and a sphere reaches the eye only 0.41 r/v later, so escape is rare (0–12%) and limited by GF timing | `docs/threat3d_phase1.md` |
| **3D phase 2** | Perch, 30° slope, ceiling, rolling sphere; two-camera composites | The ceiling turns every escape into a hit; without the wing force the hop fails; the slope tilts the launch forward | `docs/threat3d_phase2.md` |

### Validation highlights

- **M1:** our simulator matches Brian2 spike for spike on test networks. Its MN9 rates are
  within 1.4% of a Brian2 rerun and 2.4% of Shiu et al. 2024's stored results.
- **M3:** the GF response falls with loom speed as in von Reyn 2014 (slope −19.6 vs −19.3% per
  decade). First GF spikes follow a constant angular threshold (45°, 5 ms delay). Zero false
  alarms before the loom in 1,500 trials. LC4 and LPLC2 are both necessary, as in von Reyn 2017
  and Ache 2019.
- **M4:** jump duration calibrated to von Reyn 2014 (5.09 vs 5.4 ms). Takeoff speed 418 mm/s
  (attributed escape value 480 mm/s, Das et al. 2026). Closed-loop takeoff probability is
  within CIs of the open loop.
- **Known gaps** (documented, not hidden):
  - the r/v 8 vs 14 residual;
  - no post-stop hyperpolarisation;
  - GF → DLM latency 2.4 vs 1.25 ms;
  - no long-mode (GF-independent) escape;
  - the causal encoder makes fast looms more effective than the frozen offline one (M4 §1).

### Figures and clips

- **M3:**
  - `docs/figures/m3/p_gf_vs_rv.png`: GF response vs loom speed against von Reyn 2014;
  - `docs/figures/m3/silencing.png`: silencing LC4, LPLC2 and the GF.
- **M4:**
  - `docs/figures/m4/takeoff_escape_vs_rv.png`: open-loop takeoff and escape;
  - `docs/figures/m4/closed_loop_theta.png`: what the fly sees after it jumps;
  - `docs/figures/m4/causal_vs_nnls_vgf.png`: the two encoders compared.
- **3D:**
  - `docs/figures/3d/escape_envelope.png`: size × speed × dive;
  - `docs/figures/3d/escape_by_scene.png`: perch, slope, ceiling, rolling.
- **Clips** (20× slow motion):
  - `docs/media/m4/`: open-loop renders;
  - `docs/media/3d/fast_escape.mp4`, `fast_hit.mp4`, `dive60_hit.mp4`, `ttmn_only_failure.mp4`,
    `gf_silenced_no_escape.mp4`;
  - two-camera composites: `p2_perch_coupled_escape.mp4`, `p2_perch_ttmn_only_hit.mp4`,
    `p2_ceiling_coupled_hit.mp4`, `p2_slope_coupled_escape.mp4`,
    `p2_rolling_coupled_escape.mp4`.

## Sandbox: play with the real brain in 3D (side project on top of v1.0.0)

A browser sandbox where the frozen 1,099-neuron escape circuit lives in a miniature forest clearing.
The fly explores by day and hides under mushrooms and leaves at night. A spider patrols, stalks and
lunges, and a bird dives from above. The fly's **escape reflex is the real connectome**:

- it sees the predator's live angular size from its own head, with a rear blind spot of ±150° and
  no view through cover;
- that drives the causal LC4/LPLC2 encoder;
- the GF → TTMn / DLMn spikes launch the calibrated jump (418 mm/s, 65°) and the wing force.

Everything else is a scripted game controller, labelled in the HUD.

![Night clearing: the spider stalks past while the fly hides under a mushroom cap](docs/assets/sandbox_night.png)

*Night clearing: the spider closes in while the fly hides under a mushroom cap, so nothing reaches its eyes and the Giant Fiber stays quiet.*

```bash
uv run --group world python -m drosophila.world      # opens http://127.0.0.1:8765 (needs the Quick start data step)
```

- **Brain X-ray HUD:** live GF voltage against the 4 mV threshold, θ, the circuit, and all
  1,099 neurons.
- **DVR:** pause, 0.02× to 5×, auto bullet-time on GF spikes, rewind and scrub the last 20 s, and
  jump to GF spikes.
- **Counterfactuals:** silence the GF, LC4 or LPLC2 live, or rewind, silence one and press *Resume
  from here* to rerun the same moment without it.
- **Predators:** on-demand spider attack and bird swoop, with speed sliders.
- **Showcase (`H`):** a clean HUD for recording, with a badge showing each launch's real spike delays.
- **Brain kernel:** numba (`src/drosophila/world/brain_rt.py`), checked against the frozen torch
  simulator by `scripts/world_brain_check.py`. Spikes are identical under deterministic drive,
  P(GF) agrees statistically, and it runs at 18× real time.
- **Needs internet in the browser** (Three.js from a CDN). Nothing in v1.0.0 changed.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (FlyGym 2.x; ADR 0009).

```bash
uv sync --group body      # FlyGym 2.1.1 / MuJoCo 3.16 for M4 and 3D
uv run pytest             # offline tests (FlyGym and local-data tests skip if missing)
uv run ruff check .
```

neuPrint access: log in at https://neuprint.janelia.org, copy your API token from the account
page, and set it as the environment variable `NEUPRINT_APPLICATION_CREDENTIALS`. Never commit
it.

```bash
uv run python scripts/check_neuprint.py            # verify access, fetch DNp01
uv run python scripts/download_data.py             # bulk files (pinned, MD5-verified), ~1.9 GB
uv run python scripts/extract_subgraph.py          # signed escape subgraph -> data/processed/
uv run python scripts/indegree_table.py            # in-degree table (after the two steps above)
```

## Reproducing the results

Each run writes to `data/runs/` with its config, seed and git hash. Full runs refuse an
uncommitted tree. Add `--smoke` for a seconds-long check.

```bash
uv run python scripts/m3_run.py configs/m3_suite.yaml --workers 6             # M3 suite (~6 min)
uv run python scripts/m4_run.py configs/m4_suite.yaml --workers 6             # M4 open-loop body (~1 min)
uv run python scripts/m4_closed_loop.py configs/m4_closed_loop.yaml --workers 8   # M4 closed loop (~2 min)
uv run python scripts/threat3d_run.py configs/threat3d_phase1.yaml --workers 8    # 3D phase 1 (~5 min)
uv run python scripts/threat3d_phase2.py configs/threat3d_phase2.yaml --workers 8 # 3D phase 2 (~4 min)
```

Reproducing Shiu et al. 2024 (M1; optional; needs Brian2 and their repository at the pinned
commit in `docs/STATUS.md`):

```bash
git clone https://github.com/philshiu/Drosophila_brain_model external/Drosophila_brain_model
git -C external/Drosophila_brain_model checkout 91bdd1e7dcf193f3e7ca5a8933497fcef63b7960
uv run --group reference python scripts/reference/run_shiu_reference.py
uv run python scripts/reference/run_shiu_torch.py
uv run python scripts/reference/compare_shiu.py
```

## Layout

```
src/drosophila/connectome/   loading, caching, subgraph extraction
src/drosophila/sim/          LIF network (headless), loom stimulus, encoders
src/drosophila/experiments/  frozen baseline, loom experiments, M3 suite and report
src/drosophila/body/         FlyGym body and coupling, escape scoring, closed loop, 3D arena and scenes
scripts/ configs/ tests/ docs/   (data/ and external/ are never committed)
```

## Scientific caveats

1. **A connectome is structure, not an executable brain.** Dynamics, synaptic time constants,
   sensory transduction and motor output are modelled approximations.
2. **Electrical synapses are missing** from EM connectomes. The giant-fiber gap junctions (GF →
   TTMn, GF → PSI) are added from the literature in a separate, labelled layer.
3. **Signs are predicted, not measured** (`consensusNt`); glutamate = inhibitory is an
   assumption.
4. **Weights are synapse counts × a scale** (here, normalised by each target's in-degree).
5. **One animal.** No individual variability.
6. **The vision is synthetic.** LC4/LPLC2 rates come from published response curves driven by
   the threat's angular size, not from pixels. They are valid only for frontal and
   dorsal-frontal threats.
7. **The body is simplified:** no wings (a constant upward force stands in for flight), a fixed
   ballistic jump, no steering, and no long-mode escape.

## Data attribution

This project uses the **MaleCNS v1.0** connectome, produced by the Janelia FlyEM project
(HHMI Janelia Research Campus) with collaborators at the University of Cambridge, MRC Laboratory
of Molecular Biology and Google Research. The data is licensed under
[CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/). See https://male-cns.janelia.org/
for the dataset and its citation.

The body is **NeuroMechFly** via **FlyGym** (https://neuromechfly.org) on MuJoCo.

The M1 validation also uses **FlyWire** connectome data (materialization 630) as distributed
with Shiu et al. 2024's code (https://github.com/philshiu/Drosophila_brain_model, MIT). FlyWire
data is licensed **CC BY-NC 4.0** (non-commercial; see https://flywire.ai/guidelines). It is
downloaded into `external/` and never redistributed here. If you use it, cite the FlyWire papers
(Dorkenwald et al. 2024 and Schlegel et al. 2024, *Nature*) and Shiu et al. 2024.

This project is independent and is not affiliated with or endorsed by any of these institutions.

## License

Code: Apache-2.0 (see `LICENSE`). Data: CC-BY 4.0, Janelia FlyEM (see above).
