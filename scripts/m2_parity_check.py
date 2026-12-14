"""M2 parity check: is the step 3 (GF readout) setup identical to the step 1 recordings?

Usage: uv run python scripts/m2_parity_check.py

Rebuilds the circuit and encoder exactly as scripts/m2_gf_confirm.py does (configs/
m2_gf_confirm.yaml), blocks GF spikes, uses no GF noise and step 1's seeds and trial count
(configs/m2_gf_threshold.yaml, no_background variant), and compares the GF membrane potential
with step 1's saved traces at r/v 8 and 14. Also reports the GF thresholds gf_readout sets and
the GF noise Background (mean, SD, targets), to rule out drift there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.loom import Circuit, gf_readout, indegree_norm, run_loom
from drosophila.sim.encoder import LoomEncoder
from drosophila.sim.lif import LIFParams
from drosophila.sim.stimulus import Loom


def main() -> int:
    c3 = yaml.safe_load((REPO_ROOT / "configs/m2_gf_confirm.yaml").read_text(encoding="utf-8"))
    c1 = yaml.safe_load((REPO_ROOT / "configs/m2_gf_threshold.yaml").read_text(encoding="utf-8"))
    sub = REPO_ROOT / c3["subgraph_dir"]
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    p = LIFParams()
    circ = Circuit.from_tables(
        nodes,
        edges,
        p,
        electrical_kick_mv=float(c3["electrical_kick_mv"]),
        norm=indegree_norm(c3["norm"]["n_ref"], c3["norm"]["n0"]),
    )
    th, bg = gf_readout(circ, c3["gf_readout"]["dv_th_mv"], c3["gf_readout"]["sigma_mv"])
    print(
        f"GF thresholds: { {int(k): round(v, 3) for k, v in th.items()} } (rest {p.v_0}); "
        f"GF noise: targets {bg.targets}, mu {bg.mu_v_mv}, sigma {bg.sigma_v_mv}, "
        f"tau {bg.tau_ms}, sigma_I {bg.sigma_current():.4f}"
    )
    var = next(v for v in c1["variants"] if v["name"] == "no_background")
    assert (var["gain_lc4_hz"], var["gain_lplc2_hz"]) == (
        c3["gains_hz"]["lc4"],
        c3["gains_hz"]["lplc2"],
    )
    assert c1["norm"] == c3["norm"] and c1["onset_ms"] == c3["onset_ms"]
    assert c1["tail_ms"] == c3["tail_ms"]
    enc = LoomEncoder(
        float(c3["gains_hz"]["lc4"]), float(c3["gains_hz"]["lplc2"]), inverse_filter="nnls"
    )
    speeds = sorted(set(c1["spike_rv"]) | set(c1["vm_rv"]))
    vi = [v["name"] for v in c1["variants"]].index("no_background")
    for rv in (8, 14):
        i = speeds.index(rv)
        lm = Loom(rv_ms=rv, start_deg=10, stop_deg=90, onset_ms=float(c3["onset_ms"]))
        run = run_loom(
            circ,
            lm,
            enc,
            duration_ms=c3["onset_ms"] + lm.expansion_ms + c3["tail_ms"],
            n_trials=c1["trials"],
            seed=20000 + 100 * vi + i,
            block_gf_spikes=True,
            record_gf_vm=True,
            v_th_mv=th,
        )
        ref = np.load(REPO_ROOT / c1["output_dir"] / f"no_background_rv{rv}.npz")["vm"]
        new = run.gf_vm.astype(np.float32)
        print(
            f"r/v {rv}: shapes {new.shape} vs {ref.shape}; max |difference| "
            f"{float(np.max(np.abs(new - ref))):.3e} mV; trial-mean peak "
            f"{new.mean(axis=(1, 2)).max():.3f} vs {ref.mean(axis=(1, 2)).max():.3f} mV"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
