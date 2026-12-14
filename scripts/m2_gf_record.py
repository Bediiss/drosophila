"""M2 GF threshold/noise check, step 1: spike-blocked GF recordings (no model change).

Usage: uv run python scripts/m2_gf_record.py configs/m2_gf_threshold.yaml

Before its first spike the GF's input doesn't depend on whether it can spike (its outputs reach
only motor cells; loops back to it need a GF spike first). So per-trial GF membrane potentials
recorded with GF spikes blocked give the exact first-spike statistics for any GF threshold and
added GF noise (step 2). For each variant and r/v: per-trial Vm of both GFs (float32, mV re
rest) saved to <output_dir>/<variant>_rv<rv>.npz, plus a summary of peaks and the voltage
metrics: post-stop sustained Vm (50-150 ms after the 90 deg stop) and pre-stop peak timing,
against von Reyn's 2017 model in the same windows.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.loom import Circuit, background_targets, indegree_norm, run_loom
from drosophila.sim.encoder import LoomEncoder, vonreyn2017_gf_vm
from drosophila.sim.lif import Background, LIFParams
from drosophila.sim.stimulus import Loom


def main() -> int:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = REPO_ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    sub = REPO_ROOT / cfg["subgraph_dir"]
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    p = LIFParams()
    norm = indegree_norm(cfg["norm"]["n_ref"], cfg["norm"]["n0"])
    circ = Circuit.from_tables(
        nodes, edges, p, electrical_kick_mv=float(cfg["electrical_kick_mv"]), norm=norm
    )
    gf_names = [
        nodes.set_index("bodyId").instance.get(int(b)) for b in circ.built.ids[circ.idx("DNp01")]
    ]
    onset = float(cfg["onset_ms"])
    rows = []
    t0 = time.time()
    for vi, var in enumerate(cfg["variants"]):
        enc = LoomEncoder(
            float(var["gain_lc4_hz"]), float(var["gain_lplc2_hz"]), inverse_filter="nnls"
        )
        bg = None
        if var.get("background"):
            b = var["background"]
            bg = Background(
                tuple(background_targets(circ, nodes)), float(b["mu_v_mv"]), float(b["sigma_v_mv"])
            )
        speeds = sorted(set(cfg["spike_rv"]) | set(cfg["vm_rv"]))
        for i, rv in enumerate(speeds):
            lm = Loom(rv_ms=rv, start_deg=10, stop_deg=90, onset_ms=onset)
            dur = onset + lm.expansion_ms + cfg["tail_ms"]
            run = run_loom(
                circ,
                lm,
                enc,
                duration_ms=dur,
                n_trials=cfg["trials"],
                seed=20000 + 100 * vi + i,
                block_gf_spikes=True,
                record_gf_vm=True,
                background=bg,
            )
            vm = run.gf_vm.astype(np.float32)  # (steps, trials, 2), mV re rest
            np.savez_compressed(
                out / f"{var['name']}_rv{int(rv)}.npz",
                vm=vm,
                dt=p.dt,
                onset_ms=onset,
                collision_ms=lm.collision_ms,
                stop_ms=lm.collision_ms - rv,
                gf=np.array(gf_names),
            )
            t = run.t_ms
            base = vm[(t >= onset - 200) & (t < onset)].mean(axis=(0, 1))  # per GF
            mean = vm.mean(axis=1) - base  # (steps, 2)
            ref = vonreyn2017_gf_vm(lm, t, p.dt)["vm"]
            stop = lm.collision_ms - rv
            post = (t >= stop + 50) & (t < stop + 150)
            pre = (t >= onset) & (t <= stop)
            both = mean.mean(axis=1)
            row = {
                "variant": var["name"],
                "rv_ms": rv,
                "peak_mv_mean_trace": float(both.max()),
                "peak_t_re_coll_ms": float(t[np.argmax(both)] - lm.collision_ms),
                "peak_t_re_stop_ms": float(t[np.argmax(both)] - stop),
                "peak_mv_per_trial_mean": float((vm - base).max(axis=0).mean()),
                "vr_peak_mv": float(ref.max()),
                "vr_peak_t_re_coll_ms": float(t[np.argmax(ref)] - lm.collision_ms),
                "prestop_peak_t_re_coll_ms": float(t[pre][np.argmax(both[pre])] - lm.collision_ms),
                "vr_prestop_peak_t_re_coll_ms": float(
                    t[pre][np.argmax(ref[pre])] - lm.collision_ms
                ),
                "post_stop_50_150_mv": float(both[post].mean()),
                "vr_post_stop_50_150_mv": float(ref[post].mean()),
            }
            for k, name in enumerate(gf_names):
                row[f"peak_mv_{name}"] = float(mean[:, k].max())
            rows.append(row)
            print(
                f"{var['name']} r/v {rv}: peak {row['peak_mv_mean_trace']:.2f} mV at "
                f"{row['peak_t_re_coll_ms']:.0f} ms re coll ({time.time() - t0:.0f} s)",
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(out / "record_summary.csv", index=False)
    pd.set_option("display.width", 300)
    print(df.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
