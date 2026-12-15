"""M4 step 1: calibrate the TTM jump (gain x torque) to von Reyn 2014's short-mode duration.

Usage: uv run python scripts/m4_calibrate_jump.py configs/m4_body.yaml

For every (jump_kp, jump_force) on the grid: a synthetic bilateral TTMn (+ DLMn 2.3 ms later, as
in the frozen model) in coupled mode, and a left-only TTMn in literal mode. Scores TTMn-muscle
onset -> liftoff against the target (5.4 ms, short mode < 7 ms) and records takeoff speed, launch
angle, body pitch/roll, tumbling and re-landing. Chooses the grid point closest to the target
(ties: smaller torque). Also times physics with and without actuated tarsi.
Output: <output_dir>/calibration.csv, chosen.json
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

from drosophila.body.takeoff import Body, CouplingConfig, WindowConfig, synthetic_commands
from drosophila.connectome.cache import REPO_ROOT


def row(res, **kw):
    keys = (
        "took_off",
        "ttm_to_liftoff_ms",
        "takeoff_speed_mm_s",
        "launch_angle_deg",
        "body_pitch_deg",
        "body_roll_deg",
        "max_height_mm",
        "mean_angular_speed_deg_ms",
        "relanded",
    )
    return {**kw, **{k: getattr(res, k) for k in keys}}


def main() -> int:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = REPO_ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    fixed = cfg["coupling"]
    win = WindowConfig(**cfg["window"])
    rows = []
    for kp in cfg["grid"]["jump_kp"]:
        for f in cfg["grid"]["jump_force"]:
            for mode, sides in (("coupled", "LR"), ("literal", "L")):
                c = CouplingConfig(
                    mode=mode,
                    jump_kp=float(kp),
                    jump_force=float(f),
                    ttm_delay_ms=fixed["ttm_delay_ms"],
                    dlm_delay_ms=fixed["dlm_delay_ms"],
                    dlm_force_bw=fixed["dlm_force_bw"],
                    jump_targets=tuple(fixed["jump_targets"]),
                )
                res = Body(c).run(synthetic_commands(sides), win)
                rows.append(row(res, jump_kp=kp, jump_force=f, mode=mode, ttmn=sides))
    df = pd.DataFrame(rows)
    df.to_csv(out / "calibration.csv", index=False)
    co = df[
        (df["mode"] == "coupled") & df.took_off & (df.ttm_to_liftoff_ms <= cfg["target"]["max_ms"])
    ]
    co = co.assign(err=(co.ttm_to_liftoff_ms - cfg["target"]["ttm_to_liftoff_ms"]).abs())
    best = co.sort_values(["err", "jump_force", "jump_kp"]).iloc[0]
    chosen = CouplingConfig(
        jump_kp=float(best.jump_kp),
        jump_force=float(best.jump_force),
        ttm_delay_ms=fixed["ttm_delay_ms"],
        dlm_delay_ms=fixed["dlm_delay_ms"],
        dlm_force_bw=fixed["dlm_force_bw"],
        jump_targets=tuple(fixed["jump_targets"]),
    )
    # physics speed with and without actuated tarsi: standing, 1 s, 3 alternating repeats
    speed = {"actuate_tarsi_True": [], "actuate_tarsi_False": []}
    bodies = {
        t: Body(CouplingConfig(**{**asdict(chosen), "actuate_tarsi": t})) for t in (True, False)
    }
    for _ in range(3):
        for tarsi, b in bodies.items():
            b.standing_height()
            n = int(round(1.0 / b.sim.timestep))
            t0 = time.time()
            for _ in range(n):
                b.sim.set_actuator_inputs(b.fly.name, b.Act.POSITION, b.neutral)
                b.sim.step()
            speed[f"actuate_tarsi_{tarsi}"].append(round(1.0 / (time.time() - t0), 3))
    # single-trial checks at the chosen coupling
    checks = []
    for mode, sides, dlm in (
        ("coupled", "LR", True),
        ("coupled", "L", True),
        ("literal", "LR", True),
        ("literal", "L", True),
        ("coupled", "LR", False),
        ("literal", "L", False),
    ):
        b = Body(CouplingConfig(**{**asdict(chosen), "mode": mode}))
        res = b.run(synthetic_commands(sides, dlmn=dlm), win)
        checks.append(row(res, mode=mode, ttmn=sides, dlmn=dlm))
    res = {"chosen": asdict(chosen), "target": cfg["target"], "rtf": speed, "checks": checks}
    (out / "chosen.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))
    print(json.dumps({k: v for k, v in res.items() if k != "checks"}, indent=1, default=str))
    print(pd.DataFrame(checks).round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
