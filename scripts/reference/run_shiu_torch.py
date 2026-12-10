"""M1: run our PyTorch LIF on Shiu et al.'s FlyWire 630 network, same experiments as the
Brian2 reference (scripts/reference/run_shiu_reference.py).

Outputs data/reference/torch/<exp>.parquet in Shiu's spike format (t [s], trial,
flywire_id, exp_name) and run_info.json (timings, seed, hardware, git commit).

Usage: uv run python scripts/reference/run_shiu_torch.py [--steps N] [--seed S]
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from drosophila.sim.lif import LIFParams
from drosophila.sim.network import from_shiu_files

REPO = Path(__file__).resolve().parents[2]
SHIU = REPO / "external" / "Drosophila_brain_model"
OUT = REPO / "data" / "reference" / "torch"
sys.path.insert(0, str(Path(__file__).parent))
from run_shiu_reference import SILENCE, SUGAR_R  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10_000, help="steps of 0.1 ms (default 1 s)")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", help="run a single experiment by name")
    args = ap.parse_args()

    params = LIFParams()
    t0 = time.time()
    built = from_shiu_files(
        SHIU / "2023_03_23_completeness_630_final.csv",
        SHIU / "2023_03_23_connectivity_630_final.parquet",
        params,
    )
    build_s = time.time() - t0
    sugar = built.idx(SUGAR_R)

    runs = [("sugarR_200Hz", 200.0, []), ("sugarR_100Hz", 100.0, [])]
    runs += [(f"sugarR_100Hz-{i}", 100.0, [i]) for i in SILENCE]
    if args.only:
        runs = [r for r in runs if r[0] == args.only]

    OUT.mkdir(parents=True, exist_ok=True)
    info = {
        "git_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "neurons": built.net.n,
        "synapses_nnz": int(built.net.val.numel()),
        "build_s": round(build_s, 1),
        "seed": args.seed,
        "steps": args.steps,
        "trials": args.trials,
        "experiments": {},
    }  # fmt: skip
    for k, (name, rate, slnc) in enumerate(runs):
        t1 = time.time()
        res, _ = built.net.run(
            args.steps,
            n_trials=args.trials,
            seed=args.seed + k,
            poisson_targets=sugar,
            poisson_rate_hz=rate,
            silenced=built.idx(slnc),
        )
        wall = time.time() - t1
        df = pd.DataFrame(
            {
                "t": res.t_ms / 1000.0,
                "trial": res.trial,
                "flywire_id": built.ids[res.neuron],
                "exp_name": name,
            }
        )
        df.to_parquet(OUT / f"{name}.parquet")
        info["experiments"][name] = {"rate_hz": rate, "silenced": slnc, "wall_s": round(wall, 1),
                                     "spikes": len(df)}  # fmt: skip
        print(f"{name}: {len(df)} spikes, {wall:.1f} s", flush=True)
        (OUT / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
