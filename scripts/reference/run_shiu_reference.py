"""M1 reference: run Shiu et al. 2024's own Brian2 model (unchanged) on FlyWire 630.

Their repository is cloned (not vendored) at a pinned commit into external/; see
docs/validation_targets.md. Requires the optional reference group:

    uv run --group reference python scripts/reference/run_shiu_reference.py [--probe]

Experiments (their example notebook): 21 right-hemisphere sugar GRNs stimulated at 200 Hz and
100 Hz, plus 100 Hz with each of three neurons silenced (the IDs of their stored results).
Outputs: data/reference/shiu/<exp>.parquet (their spike format) and run_info.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SHIU = REPO / "external" / "Drosophila_brain_model"
PINNED = "91bdd1e7dcf193f3e7ca5a8933497fcef63b7960"
OUT = REPO / "data" / "reference" / "shiu"

SUGAR_R = [
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
    720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
    720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
    720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
]  # fmt: skip
SILENCE = [720575940617937543, 720575940621754367, 720575940622695448]
MN9 = 720575940660219265


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="1 trial of sugarR at 200 Hz, timed")
    ap.add_argument("--n-proc", type=int, default=4, help="parallel trials (memory-bound)")
    args = ap.parse_args()

    head = subprocess.run(["git", "-C", str(SHIU), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()  # fmt: skip
    if head != PINNED:
        print(f"external clone is at {head!r}, expected {PINNED}")
        return 1

    os.chdir(SHIU)  # their model.py reads paths relative to the repo
    sys.path.insert(0, str(SHIU))
    import brian2
    from brian2 import Hz, defaultclock, prefs
    from model import default_params, run_exp  # their code, unchanged

    config = {
        "path_comp": str(SHIU / "2023_03_23_completeness_630_final.csv"),
        "path_con": str(SHIU / "2023_03_23_connectivity_630_final.parquet"),
        "n_proc": args.n_proc,
    }
    out = OUT / ("probe" if args.probe else "")
    out.mkdir(parents=True, exist_ok=True)

    params = dict(default_params)
    runs = []
    if args.probe:
        params["n_run"] = 1
        params["r_poi"] = 200 * Hz
        runs.append(("sugarR_200Hz", 200, []))
    else:
        runs += [("sugarR_200Hz", 200, []), ("sugarR_100Hz", 100, [])]
        runs += [(f"sugarR_100Hz-{i}", 100, [i]) for i in SILENCE]

    info = {
        "shiu_commit": head,
        "brian2": brian2.__version__,
        "codegen_target_pref": str(prefs.codegen.target),
        "dt": str(defaultclock.dt),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "n_proc": args.n_proc,
        "experiments": {},
    }
    for name, rate, slnc in runs:
        p = dict(params)
        p["r_poi"] = rate * Hz
        t0 = time.time()
        run_exp(exp_name=name, neu_exc=SUGAR_R, neu_slnc=slnc, path_res=str(out), params=p,
                force_overwrite=True, **config)  # fmt: skip
        info["experiments"][name] = {
            "rate_hz": rate, "silenced": slnc, "n_run": p["n_run"],
            "wall_s": round(time.time() - t0, 1),
        }  # fmt: skip
        (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
