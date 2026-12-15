"""M4 open-loop suite: run the body on M3's output spikes, in parallel, and score escapes.

Read-only on the brain: trials and spikes come from an M3 run folder. Each variant is a coupling
(ADR 0010) applied to a set of trials. Trials with motor output (TTMn or DLMn spikes) get
physics; trials without are scored analytically as "no takeoff", except a few standing controls
simulated to check that the fly doesn't take off on its own.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from drosophila.body.escape import LoomObject, score_escape
from drosophila.body.motor import MotorCommands, from_spikes_parquet
from drosophila.body.takeoff import Body, CouplingConfig, WindowConfig
from drosophila.connectome.cache import REPO_ROOT

EXPERIMENTS = ("E1_control", "E3_silencing")


def coupling_from_files(body_config: str | Path, overrides: dict) -> CouplingConfig:
    b = yaml.safe_load((REPO_ROOT / body_config).read_text(encoding="utf-8"))
    fixed, cal = b["coupling"], b["calibrated"]
    base = CouplingConfig(
        mode=cal["mode"],
        jump_kp=float(cal["jump_kp"]),
        jump_force=float(cal["jump_force"]),
        actuate_tarsi=bool(cal["actuate_tarsi"]),
        ttm_delay_ms=float(fixed["ttm_delay_ms"]),
        dlm_delay_ms=float(fixed["dlm_delay_ms"]),
        dlm_force_bw=float(fixed["dlm_force_bw"]),
        jump_targets=tuple(fixed["jump_targets"]),
    )
    return replace(base, **overrides)


@dataclass
class Task:
    variant: str
    coupling: CouplingConfig
    commands: list[MotorCommands]
    standing: bool
    window: dict


def plan(cfg: dict, smoke: bool) -> tuple[list[Task], list[dict]]:
    """Tasks with physics, and analytic rows (no motor output, not simulated)."""
    rng = np.random.default_rng(int(cfg["seed"]))
    allc = [
        c for c in from_spikes_parquet(REPO_ROOT / cfg["m3_run"]) if c.experiment in EXPERIMENTS
    ]
    motor = [c for c in allc if c.first("TTMn") is not None or c.first("DLMn") is not None]
    quiet = [c for c in allc if c.first("TTMn") is None and c.first("DLMn") is None]
    cap = cfg["smoke"]["max_trials_per_variant"] if smoke else None
    tasks, analytic = [], []
    for name, run in cfg["runs"].items():
        coupling = coupling_from_files(cfg["body_config"], cfg["variants"][name])
        conds = set(run["conditions"])
        sel = [c for c in motor if c.condition in conds]
        if run.get("per_rv"):
            keep = []
            for rv in sorted({c.rv_ms for c in sel}):
                pool = [c for c in sel if c.rv_ms == rv]
                idx = rng.choice(len(pool), min(run["per_rv"], len(pool)), replace=False)
                keep += [pool[i] for i in sorted(idx)]
            sel = keep
        else:
            analytic += [
                {
                    "variant": name,
                    **_trial_key(c),
                    "simulated": False,
                    "standing_control": False,
                    "took_off": False,
                    "escaped": False,
                }
                for c in quiet
                if c.condition in conds
            ]
        if cap:
            sel = sel[:cap]
        for i in range(0, len(sel), 20):
            tasks.append(Task(name, coupling, sel[i : i + 20], False, cfg["window"]))
    sc = cfg["smoke"]["standing_controls"] if smoke else cfg["standing_controls"]
    pool = [c for c in quiet if c.condition == sc["condition"] and c.experiment == "E1_control"]
    idx = rng.choice(len(pool), min(sc["n"], len(pool)), replace=False)
    tasks.append(
        Task(
            "standing_control",
            coupling_from_files(cfg["body_config"], {}),
            [pool[i] for i in sorted(idx)],
            True,
            cfg["window"],
        )
    )
    return tasks, analytic


def _trial_key(c: MotorCommands) -> dict:
    return {
        "experiment": c.experiment,
        "condition": c.condition,
        "rv_ms": c.rv_ms,
        "trial": c.trial,
        "ttmn_sides": c.ttmn_sides,
        "first_gf_ms": c.first("GF"),
        "collision_ms": c.collision_ms,
        "loom_stop_ms": c.loom_stop_ms,
    }


_BODIES: dict = {}


def _body(coupling: CouplingConfig) -> Body:
    key = tuple(sorted(asdict(coupling).items()))
    if key not in _BODIES:
        _BODIES[key] = Body(coupling)
    return _BODIES[key]


def window_for(cmd: MotorCommands, w: dict, standing: bool, record: bool = False) -> WindowConfig:
    onset = (
        None
        if standing
        else min(x for x in (cmd.first("TTMn"), cmd.first("DLMn")) if x is not None)
    )
    anchor = cmd.collision_ms - 105.0 if standing else None
    start = (anchor + w["pre_ms"]) if standing else onset
    post = max(w["post_min_ms"], cmd.collision_ms - start + w["past_collision_ms"])
    return WindowConfig(
        pre_ms=w["pre_ms"], post_ms=post, sample_ms=1.0, record=record, standing_anchor_ms=anchor
    )


def run_task(task: Task, obj_cfg: dict) -> tuple[list[dict], list[pd.DataFrame]]:
    body = _body(task.coupling)
    rows, trajs = [], []
    for cmd in task.commands:
        res = body.run(cmd, window_for(cmd, task.window, task.standing))
        row = {
            "variant": task.variant,
            **_trial_key(cmd),
            "simulated": True,
            "standing_control": task.standing,
        }
        keys = (
            "took_off",
            "takeoff_ms",
            "ttm_to_liftoff_ms",
            "takeoff_speed_mm_s",
            "launch_angle_deg",
            "body_pitch_deg",
            "body_roll_deg",
            "head_rise_at_takeoff_mm",
            "max_height_mm",
            "mean_angular_speed_deg_ms",
            "relanded",
            "vz_sd_airborne_dlm_mm_s",
            "motor_onset_ms",
            "jump_onset_ms",
            "dlm_onset_ms",
        )
        row.update({k: getattr(res, k) for k in keys})
        row["takeoff_re_collision_ms"] = (
            (res.takeoff_ms - cmd.collision_ms) if res.took_off else None
        )
        for r in [obj_cfg["r_mm"], *obj_cfg["r_mm_sensitivity"]]:
            s = score_escape(
                res.took_off,
                res.takeoff_ms,
                cmd.collision_ms,
                res.trajectory,
                res.head_xyz_standing,
                float(r),
                obj_cfg["clearance_margin_mm"],
                cmd.rv_ms,
                dlm_on_at_end=res.dlm_on_at_end,
                grounded_at_end=res.grounded_at_end,
                ground_z_mm=res.trajectory["com_z"][0] if res.trajectory else None,
            )
            tag = f"r{r:g}"
            row[f"escaped_{tag}"] = s["escaped"]
            row[f"clearance_{tag}_mm"] = s["clearance_at_collision_mm"]
            row[f"collision_in_window_{tag}"] = s["collision_in_window"]
            row[f"contact_{tag}_ms"] = s["contact_ms"]
            row[f"contact_extrapolated_{tag}"] = s["contact_extrapolated"]
            row[f"outran_{tag}"] = s["outran"]
        row["escaped"] = row[f"escaped_r{obj_cfg['r_mm']:g}"]
        rows.append(row)
        if res.trajectory:
            trajs.append(
                pd.DataFrame(
                    {
                        "variant": task.variant,
                        "condition": cmd.condition,
                        "rv_ms": cmd.rv_ms,
                        "trial": cmd.trial,
                        **{
                            k: res.trajectory[k]
                            for k in ("t_ms", "x", "y", "z", "com_x", "com_y", "com_z")
                        },
                    }
                )
            )
    return rows, trajs


def run_suite(tasks: list[Task], obj_cfg: dict, workers: int):
    if workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        with ProcessPoolExecutor(workers) as ex:
            outs = list(ex.map(run_task, tasks, [obj_cfg] * len(tasks)))
    else:
        outs = [run_task(t, obj_cfg) for t in tasks]
    rows = [r for o in outs for r in o[0]]
    trajs = [t for o in outs for t in o[1]]
    return rows, (pd.concat(trajs, ignore_index=True) if trajs else pd.DataFrame())


def object_for(rv_ms: float, obj_cfg: dict) -> LoomObject:
    return LoomObject(r_mm=float(obj_cfg["r_mm"]), rv_ms=float(rv_ms))
