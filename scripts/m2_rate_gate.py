"""M2 input scaling, step 3: firing-rate gate on v1 with in-degree normalisation.

Usage: uv run python scripts/m2_rate_gate.py configs/m2_gate.yaml

No fitting. w_syn is pinned at Shiu et al. 2024's 0.275 mV (LIFParams default) and the
weights are in-degree normalised (ADR 0005): w = sign x count x w_syn x N_ref / (N_in_full + N0).
The encoder uses the regularised NNLS deconvolution. GF spikes are blocked (the gate is about
the GF's inputs; its voltage is recorded).

Grid: LC4 and LPLC2 gains (Hz, the encoder's peak-normalised rate scale) at r/v 10 and 40 ms,
for the main (N_ref, N0) choice; the N_ref/N0 sensitivity variants run on the diagonal
(equal gains). For each run it reports, per loom:
  - LC4 and LPLC2: simulated spikes per cell vs the encoder's target (integral of its rate);
  - top-17 inhibitory interneurons: spikes per cell, fraction of cells that fire, peak
    per-cell rate in 5 ms bins (saturation would be near 1 / refractory = 455 Hz);
  - GF voltage peak (mV re rest, spikes blocked).
Output: <output_dir>/gate.csv
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.loom import Circuit, indegree_norm, run_loom
from drosophila.sim.encoder import LoomEncoder
from drosophila.sim.lif import LIFParams
from drosophila.sim.stimulus import Loom


def main() -> int:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = REPO_ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    trials, rvs, tail = cfg["trials"], cfg["rv_ms"], cfg["tail_ms"]
    gains = [float(g) for g in cfg["gains_hz"]]
    sub = REPO_ROOT / cfg["subgraph_dir"]
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    ranked = pd.read_csv(REPO_ROOT / "data/runs/m2_vpn/inhibitory_inputs_ranked.csv", index_col=0)
    major = list(ranked.index[:17])
    p = LIFParams()  # w_syn 0.275 mV, pinned
    kick = float(cfg["electrical_kick_mv"])
    variants = [("main", cfg["norm"]["main"]["n_ref"], cfg["norm"]["main"]["n0"])]
    variants += [(v["name"], v["n_ref"], v["n0"]) for v in cfg["norm"]["sensitivity"]]

    rows = []
    t0 = time.time()
    for vname, n_ref, n0 in variants:
        circ = Circuit.from_tables(
            nodes, edges, p, electrical_kick_mv=kick, norm=indegree_norm(n_ref, n0)
        )
        lc4, lplc2 = np.array(circ.idx("LC4")), np.array(circ.idx("LPLC2"))
        inh = np.array(circ.idx(*major))
        grid = [(g4, g2) for g4 in gains for g2 in gains]
        if vname != "main":
            grid = [(g, g) for g in gains]
        for g4, g2 in grid:
            enc = LoomEncoder(g4, g2, inverse_filter=cfg["encoder"])
            for i, rv in enumerate(rvs):
                loom = Loom(rv_ms=rv, start_deg=10, stop_deg=90, onset_ms=200)
                dur = loom.onset_ms + loom.expansion_ms + tail
                run = run_loom(
                    circ,
                    loom,
                    enc,
                    duration_ms=dur,
                    n_trials=trials,
                    seed=9300 + i,
                    block_gf_spikes=True,
                    record_gf_vm=True,
                )
                r = run.result
                n = r.n_steps
                target = {
                    k: v.sum() * p.dt / 1000 for k, v in enc.rates(loom, run.t_ms, p.dt).items()
                }
                cnt = np.bincount(r.neuron, minlength=circ.types.size) / trials
                # peak per-cell rate of the interneurons in 5 ms bins (Hz), mean over cells
                b = round(5.0 / p.dt)
                sel = np.isin(r.neuron, inh)
                h = np.bincount(r.step[sel] // b, minlength=n // b + 1)
                peak_rate = h.max() / trials / len(inh) / 0.005
                cell_bins = np.zeros((len(inh), n // b + 1))
                pos = {c: k for k, c in enumerate(inh)}
                np.add.at(
                    cell_bins,
                    (np.array([pos[c] for c in r.neuron[sel]], dtype=int), r.step[sel] // b),
                    1,
                )
                max_cell_rate = cell_bins.max() / trials / 0.005
                rows.append(
                    {
                        "variant": vname,
                        "n_ref": n_ref,
                        "n0": n0,
                        "gain_lc4_hz": g4,
                        "gain_lplc2_hz": g2,
                        "rv_ms": rv,
                        "lc4_spikes_per_cell": cnt[lc4].mean(),
                        "lc4_target": target["LC4"],
                        "lplc2_spikes_per_cell": cnt[lplc2].mean(),
                        "lplc2_target": target["LPLC2"],
                        "inh17_spikes_per_cell": cnt[inh].mean(),
                        "inh17_frac_cells_firing": float(np.mean(cnt[inh] >= 1.0)),
                        "inh17_pop_peak_rate_hz": peak_rate,
                        "inh17_max_cell_rate_hz": max_cell_rate,
                        "gf_vm_peak_mv": float(run.gf_vm.mean(axis=(1, 2)).max()),
                    }
                )
            print(
                f"{vname} n_ref {n_ref:.0f} n0 {n0:.0f} gains {g4:g}/{g2:g} done "
                f"({time.time() - t0:.0f} s)",
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(out / "gate.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
