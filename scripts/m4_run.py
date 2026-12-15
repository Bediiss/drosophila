"""M4 step 2: open-loop body runs on M3's output spikes, report and renders.

Usage:
  uv run python scripts/m4_run.py configs/m4_suite.yaml [--workers N] [--name NAME]
  uv run python scripts/m4_run.py configs/m4_suite.yaml --smoke           # seconds, no renders
  uv run python scripts/m4_run.py --report-only data/runs/m4/<run>

Needs the `body` dependency group. Full runs refuse an uncommitted git tree unless
--allow-dirty (automatic with --smoke). Output: data/runs/m4/<run>/ with manifest.json,
bodies.parquet (one row per variant x trial), trajectories.parquet (thorax and centre of mass,
1 ms), summary.json, report.md, figures/, media/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from drosophila.body.report import build_report
from drosophila.body.suite import coupling_from_files, plan, run_suite, window_for
from drosophila.connectome.cache import REPO_ROOT


def git_state() -> tuple[str, bool]:
    h = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()
    )
    return h, dirty


def render_clips(cfg: dict, bodies: pd.DataFrame, tasks, out: Path) -> list[str]:
    """Re-simulate a few trials with the trajectory recorder and render them headless."""
    from flygym import render_trajectories

    from drosophila.body.takeoff import Body

    n = int(cfg["render"]["clips"])
    if n <= 0:
        return []
    media = out / "media"
    media.mkdir(exist_ok=True)
    cmds = {(c.condition, c.rv_ms, c.trial): c for t in tasks for c in t.commands}
    ok = bodies[(bodies.variant == "coupled") & (bodies.condition == "control") & bodies.escaped]
    pick = ok[ok.rv_ms == 40.0].head(1) if (ok.rv_ms == 40.0).any() else ok.head(1)
    clips = []
    if len(pick):
        key = (pick.condition.iloc[0], float(pick.rv_ms.iloc[0]), int(pick.trial.iloc[0]))
        for variant in ("coupled", "literal", "coupled_ttmn_only"):
            clips.append((variant, key, False))
    st = bodies[bodies.standing_control].head(1)
    if len(st):
        clips.append(
            (
                "standing_control",
                (st.condition.iloc[0], float(st.rv_ms.iloc[0]), int(st.trial.iloc[0])),
                True,
            )
        )
    names = []
    for variant, key, standing in clips[:n]:
        cmd = cmds.get(key)
        if cmd is None:
            continue
        over = cfg["variants"].get(variant, {})
        body = Body(coupling_from_files(cfg["body_config"], over))
        res = body.run(cmd, window_for(cmd, cfg["window"], standing, record=True))
        tag = f"{variant}_rv{key[1]:g}_trial{key[2]}"
        path = media / f"{tag}.mp4"
        frames = render_trajectories(
            body.sim.mj_model,
            res.recorded,
            body.camera.name,
            output_path=path,
            camera_res=tuple(cfg["render"]["camera_res"]),
        )
        imgs = frames[0][body.camera.name]
        import imageio.v3 as iio

        if res.took_off and res.trajectory:
            t0 = res.trajectory["t_ms"][0]
            fps_sim = res.recorded.n_frames / (res.trajectory["t_ms"][-1] - t0)
            k = int(np.clip((res.takeoff_ms - t0) * fps_sim, 0, len(imgs) - 1))
        else:
            k = len(imgs) // 2
        iio.imwrite(media / f"{tag}_takeoff_frame.png", imgs[k])
        names.append(str(path.relative_to(out)))
    return names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", nargs="?", default="configs/m4_suite.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--report-only", metavar="RUN_DIR")
    a = ap.parse_args()
    if a.report_only:
        build_report(Path(a.report_only))
        return 0
    cfg = yaml.safe_load((REPO_ROOT / a.config).read_text(encoding="utf-8"))
    if a.smoke:
        cfg["render"] = {**cfg["render"], **cfg["smoke"]["render"]}
    githash, dirty = git_state()
    if dirty and not (a.allow_dirty or a.smoke):
        raise SystemExit("git tree has uncommitted changes; commit first or pass --allow-dirty")
    tasks, analytic = plan(cfg, a.smoke)
    name = a.name or (("smoke_" if a.smoke else "") + time.strftime("%Y%m%d-%H%M%S"))
    out = REPO_ROOT / cfg["output_root"] / name
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    rows, traj = run_suite(tasks, cfg["object"], a.workers)
    wall = time.time() - t0
    bodies = pd.concat([pd.DataFrame(rows), pd.DataFrame(analytic)], ignore_index=True)
    bodies.to_parquet(out / "bodies.parquet", index=False)
    traj.to_parquet(out / "trajectories.parquet", index=False)
    clips = render_clips(cfg, bodies, tasks, out)
    import flygym  # noqa: F401
    import mujoco

    manifest = {
        "config_path": a.config,
        "config": cfg,
        "smoke": a.smoke,
        "m3_run": cfg["m3_run"],
        "object": cfg["object"],
        "git_hash": githash,
        "git_dirty": dirty,
        "workers": a.workers,
        "wall_seconds": round(wall, 1),
        "n_tasks": len(tasks),
        "n_simulated": len(rows),
        "n_analytic": len(analytic),
        "mujoco": mujoco.__version__,
        "flygym": "2.1.1",
        "couplings": {
            v: asdict(coupling_from_files(cfg["body_config"], o))
            for v, o in cfg["variants"].items()
        },
        "clips": clips,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    print(f"wrote {out}: {len(rows)} simulated + {len(analytic)} analytic rows in {wall:.0f} s")
    build_report(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
