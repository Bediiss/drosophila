"""M2 diagnostic: do GF bursts depend on the PSI -> GF feedback edge (assumption C7)?

Usage: uv run python scripts/m2_psi_loop.py [trials_per_rv]   (default 200; ~25 min on a laptop)

Runs the m2c calibration (inverse-filter encoder, fitted w_syn, calibrated electrical jump)
twice with the same seeds: once with the full subgraph, once without the PSI -> DNp01 chemical
edges. It counts burst trials (>= 5 GF spikes) and also lists the excitatory two-step loops
GF -> X -> GF, the other candidates for the bursts.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.loom import Circuit, run_loom, spikes_per_trial
from drosophila.sim.encoder import LoomEncoder
from drosophila.sim.lif import LIFParams
from drosophila.sim.stimulus import Loom

RUN = REPO_ROOT / "data/runs/m2c"
RV_MS = [8, 14, 40, 70, 140]  # von Reyn et al. 2014 behavioural r/v values
TAIL_MS = 300  # as configs/m2c_escape.yaml
BURST = 5


def main() -> int:
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    sub = REPO_ROOT / "data/processed/escape_subgraph"
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    cal = json.loads((RUN / "calibration.json").read_text(encoding="utf-8"))["best"]
    summary = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    kick = summary["electrical_calibration"]["chosen_kick_mv"]
    enc = LoomEncoder(cal["gain_lc4_hz"], cal["gain_lplc2_hz"], inverse_filter=True)
    params = LIFParams().with_w_syn(float(cal["w_syn_mv"]))
    print(f"w_syn {params.w_syn} mV, electrical jump {kick} mV, {trials} trials per r/v")

    gf_targets = set(edges.query("type_pre == 'DNp01'").bodyId_post)
    loops = edges[(edges.type_post == "DNp01") & edges.bodyId_pre.isin(gf_targets)]
    print("\nInputs to the GF from its own targets (synapses, by type and sign):")
    print(loops.groupby(["type_pre", "sign"]).weight.sum().sort_values(ascending=False).head(10))

    psi_gf = (edges.type_pre == "PSI") & (edges.type_post == "DNp01")
    print(f"\nPSI -> GF synapses removed in the second variant: {edges[psi_gf].weight.sum()}")
    for name, e in {"control": edges, "no_PSI_to_GF": edges[~psi_gf]}.items():
        circ = Circuit.from_tables(nodes, e, params, electrical_kick_mv=kick)
        gf = circ.idx("DNp01")
        counts = []
        for i, rv in enumerate(RV_MS):
            loom = Loom(rv_ms=rv, start_deg=10, stop_deg=90, onset_ms=200)
            dur = loom.onset_ms + loom.expansion_ms + TAIL_MS
            run = run_loom(circ, loom, enc, duration_ms=dur, n_trials=trials, seed=7000 + 10 * i)
            s = spikes_per_trial(run, gf)
            counts.append(s)
            print(f"{name:13s} r/v {rv:4d}: P(GF) {np.mean(s > 0):.3f}, mean {s.mean():.2f}, "
                  f"bursts {np.sum(s >= BURST)}/{trials}, max {s.max()}", flush=True)  # fmt: skip
        s = np.concatenate(counts)
        print(f"{name:13s} all: P(GF) {np.mean(s > 0):.3f}, bursts {np.sum(s >= BURST)}/{s.size}, "
              f"max {s.max()}", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
