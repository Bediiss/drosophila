"""Run the LIF simulator on the M0 subgraph, driven by a YAML config.

Writes to the config's output_dir (under data/, never committed):
  spikes.parquet   every spike: condition, rate, trial, step, t_ms, bodyId, type
  rates.parquet    mean rate (Hz) per condition, stimulus rate and recorded type
  meta.json        config, seed, git commit, subgraph meta, timings, determinism check

Usage: uv run python scripts/run_subgraph_sim.py configs/m1_subgraph_smoke.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from drosophila.connectome.cache import REPO_ROOT
from drosophila.sim.lif import LIFParams
from drosophila.sim.network import from_subgraph


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout

    return {"commit": run("rev-parse", "HEAD").strip(), "dirty": bool(run("status", "--porcelain"))}


def spike_hash(res) -> str:
    h = hashlib.sha256()
    for a in (res.trial, res.neuron, res.step):
        h.update(np.ascontiguousarray(a, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    sub = REPO_ROOT / cfg["subgraph_dir"]
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    sub_meta = json.loads((sub / "meta.json").read_text(encoding="utf-8"))

    params = LIFParams()
    built = from_subgraph(nodes, edges, params, gap_coupling=cfg.get("gap_coupling"))
    types = nodes.set_index("bodyId")["type"].reindex(built.ids).to_numpy()

    def ids_of(type_names):
        missing = set(type_names) - set(types)
        if missing:
            raise ValueError(f"types not in subgraph: {sorted(missing)}")
        return [i for i, t in enumerate(types) if t in set(type_names)]

    stim = ids_of(cfg["stimulus"]["types"])
    record = cfg["record_types"]
    ids_of(record)
    n_steps = round(cfg["duration_ms"] / params.dt)

    rows, spikes, timings, hashes = [], [], {}, {}
    for k, pert in enumerate(cfg["perturbations"]):
        silenced = ids_of(pert["silence_types"]) if pert["silence_types"] else []
        for j, rate in enumerate(cfg["stimulus"]["rates_hz"]):
            seed = int(cfg["seed"]) + 1000 * k + j
            t0 = time.time()
            res, _ = built.net.run(
                n_steps, n_trials=cfg["trials"], seed=seed,
                poisson_targets=stim, poisson_rate_hz=float(rate), silenced=silenced,
            )  # fmt: skip
            cond = f"{pert['name']}@{rate}Hz"
            timings[cond] = round(time.time() - t0, 2)
            hashes[cond] = spike_hash(res)
            r = res.rates_hz()
            for t in record:
                idx = [i for i, tt in enumerate(types) if tt == t]
                rows.append({"perturbation": pert["name"], "stim_rate_hz": rate, "type": t,
                             "n_neurons": len(idx), "rate_hz": float(r[idx].mean())})  # fmt: skip
            spikes.append(pd.DataFrame({
                "perturbation": pert["name"], "stim_rate_hz": rate, "trial": res.trial,
                "step": res.step, "t_ms": res.t_ms, "bodyId": built.ids[res.neuron],
                "type": types[res.neuron],
            }))  # fmt: skip
            print(f"{cond:24s} {len(res.step):8d} spikes  {timings[cond]:6.2f} s", flush=True)

    # Determinism check: repeat the first condition with the same seed.
    pert0, rate0 = cfg["perturbations"][0], cfg["stimulus"]["rates_hz"][-1]
    sil0 = ids_of(pert0["silence_types"]) if pert0["silence_types"] else []
    seed0 = int(cfg["seed"]) + len(cfg["stimulus"]["rates_hz"]) - 1
    again, _ = built.net.run(n_steps, n_trials=cfg["trials"], seed=seed0, poisson_targets=stim,
                             poisson_rate_hz=float(rate0), silenced=sil0)  # fmt: skip
    deterministic = spike_hash(again) == hashes[f"{pert0['name']}@{rate0}Hz"]

    out = REPO_ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    rates = pd.DataFrame(rows)
    rates.to_parquet(out / "rates.parquet")
    pd.concat(spikes, ignore_index=True).to_parquet(out / "spikes.parquet")
    meta = {
        "config_path": args.config,
        "config": cfg,
        "params": params.__dict__,
        "network": {"neurons": built.net.n, "chemical_nnz": int(built.net.val.numel()),
                    "gap_junctions": built.net.gap is not None},
        "subgraph_meta": {k: sub_meta.get(k) for k in ("git", "server_version", "queried_utc")},
        "dataset": sub_meta.get("config", {}).get("dataset"),
        "git": git_state(),
        "torch": torch.__version__,
        "timings_s": timings,
        "spike_hashes": hashes,
        "deterministic_rerun_identical": deterministic,
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    table = rates.pivot_table(index=["perturbation", "type"], columns="stim_rate_hz",
                              values="rate_hz").reindex(record, level="type")  # fmt: skip
    with pd.option_context("display.width", 160):
        print("\nMean firing rate (Hz) by stimulus rate on LC4+LPLC2:")
        print(table.round(1).to_string())
    print(f"\ndeterministic rerun identical: {deterministic}")
    print(f"wrote {out.relative_to(REPO_ROOT)}")
    return 0 if deterministic else 3


if __name__ == "__main__":
    sys.exit(main())
