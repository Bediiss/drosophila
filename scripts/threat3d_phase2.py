"""3D phase 2: perch, 30 deg slope, ceiling and rolling-sphere scenes, plus multi-camera clips.

Usage:
  uv run python scripts/threat3d_phase2.py configs/threat3d_phase2.yaml [--workers 8] [--name N]
  uv run python scripts/threat3d_phase2.py configs/threat3d_phase2.yaml --smoke   # 1 trial/cell
  uv run python scripts/threat3d_phase2.py --report-only data/runs/3d/<run> [--clips]

Output: data/runs/3d/<run>/ (manifest.json, trials.parquet, checks.json, summary.json, figures/,
media/). --publish-clips copies the composite clips to docs/media/3d/.
Brain frozen (load_baseline, causal encoder); body/arena only. Seeds as phase 1, so the perch,
slope and ceiling brains equal phase 1's flat-level brains trial by trial.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from drosophila.connectome.cache import REPO_ROOT

_W: dict = {}


def trial_seed(base: int, rv_ms: float, trial: int) -> int:  # identical to phase 1
    key = f"{base}|threat3d|{float(rv_ms)}|{trial}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little") & 0x7FFFFFFF


def _init(cfg: dict) -> None:
    import torch

    from drosophila.body.closed_loop import output_cells
    from drosophila.experiments.baseline import load_baseline

    torch.set_num_threads(1)
    b = load_baseline(REPO_ROOT / cfg["baseline_config"])
    nodes = pd.read_parquet(REPO_ROOT / b.config["subgraph_dir"] / "nodes.parquet")
    _W.update(b=b, cells=output_cells(b, nodes), cfg=cfg, bodies={})


def _body(scene: str, variant: str, adhesion: bool = True):
    from drosophila.body.scenes import build_scene
    from drosophila.body.suite import coupling_from_files
    from drosophila.body.takeoff import Body

    key = (scene, variant, adhesion)
    if key not in _W["bodies"]:
        cfg = _W["cfg"]
        over = {
            "adhesion_gain": float(cfg["adhesion_gain"]) if adhesion else 0.0,
            **cfg["runs"][scene][variant],
        }
        sc = build_scene(scene, float(cfg["r_mm"]))
        _W["bodies"][key] = (
            Body(coupling_from_files(cfg["body_config"], over), arena=sc.arena),
            sc,
        )
    return _W["bodies"][key]


def _launch(res, normal) -> tuple[float | None, float | None, float | None]:
    """World launch elevation, launch angle re the substrate plane, forward (x) component."""
    if not res.took_off:
        return None, None, None
    tr = res.trajectory
    tt = np.array(tr["t_ms"])
    xyz = np.stack([tr[a] for a in "xyz"], axis=1)
    i0 = int(np.searchsorted(tt, res.takeoff_ms))
    i1 = min(i0 + 2, len(tt) - 1)
    v = xyz[i1] - xyz[i0]
    if not np.linalg.norm(v):
        return None, None, None
    v = v / np.linalg.norm(v)
    return (
        float(np.degrees(np.arcsin(v[2]))),
        float(np.degrees(np.arcsin(v @ normal))),
        float(v[0]),
    )


def run_one(job: tuple) -> dict:
    from drosophila.body.threat3d import run_trial_3d

    scene, variant, rv, trial = job
    cfg = _W["cfg"]
    body, sc = _body(scene, variant)
    seed = trial_seed(int(cfg["seed"]), rv, trial)
    t0 = time.perf_counter()
    tr = run_trial_3d(
        _W["b"],
        body,
        _W["cells"],
        dict(r_mm=float(cfg["r_mm"]), rv_ms=rv, elevation_deg=0.0, onset_ms=float(cfg["onset_ms"])),
        seed,
        tail_ms=float(cfg["tail_ms"]),
        chunk=int(cfg["chunk"]),
        rolling=sc.rolling,
    )
    res, cmd = tr.body, tr.commands
    lw, ls, fx = _launch(res, sc.normal)
    com_z_end = res.trajectory["com_z"][-1] if res.trajectory.get("com_z") else None
    ttm_on = (cmd.first("TTMn") + body.cfg.ttm_delay_ms) if cmd.first("TTMn") is not None else None
    return {
        "scene": scene,
        "variant": variant,
        "rv_ms": rv,
        "trial": trial,
        "seed": seed,
        "first_gf_ms": cmd.first("GF"),
        "first_ttmn_ms": cmd.first("TTMn"),
        "took_off": bool(res.took_off),
        "takeoff_ms": res.takeoff_ms,
        "takeoff_re_surface_at_eye_ms": (res.takeoff_ms - tr.path.contact_ms)
        if res.took_off
        else None,
        "contact_ms": tr.contact_ms,
        "hit": tr.contact_ms is not None,
        "escaped": tr.contact_ms is None and not tr.unresolved,
        "unresolved": tr.unresolved,
        "min_clearance_mm": tr.min_clearance_mm if np.isfinite(tr.min_clearance_mm) else None,
        "ceiling_contact_ms": tr.obstacle_ms,
        "adhesion_released_ms": tr.adhesion_released_ms,
        "ttm_muscle_onset_ms": ttm_on,
        "ttm_to_liftoff_ms": res.ttm_to_liftoff_ms,
        "takeoff_speed_mm_s": res.takeoff_speed_mm_s,
        "launch_world_deg": lw,
        "launch_re_surface_deg": ls,
        "launch_forward_x": fx,
        "relanded": res.relanded,
        "com_z_end_mm": com_z_end,
        "standing_drift_mm": tr.standing_drift_mm,
        "t_stop_ms": tr.t_stop_ms,
        "wall_s": time.perf_counter() - t0,
    }


def body_checks(cfg: dict) -> dict:
    """No brain: standing drift over `stand_ms` and a synthetic bilateral jump, per scene (and
    the slope without adhesion, as the control)."""
    from drosophila.body.takeoff import TakeoffResult, WindowConfig, synthetic_commands

    _W.setdefault("cfg", cfg)
    _W.setdefault("bodies", {})
    out = {}
    cases = [(s, True) for s in cfg["runs"]]
    if cfg["checks"].get("slope_no_adhesion_control"):
        cases.append(("slope", False))
    for scene, adh in cases:
        body, sc = _body(scene, "coupled", adh)
        live = body.begin(0.0, WindowConfig(pre_ms=0.0, post_ms=0.0, sample_ms=0.5))
        h0, drift = live.head_xyz(), 0.0
        n = int(cfg["checks"]["stand_ms"] / body.dt_ms)
        t0 = time.perf_counter()
        for _ in range(n // 100):
            live.steps(100)
            drift = max(drift, float(np.linalg.norm(live.head_xyz() - h0)))
        rtf = cfg["checks"]["stand_ms"] / 1000 / (time.perf_counter() - t0)
        jump = body.begin(0.0, WindowConfig(pre_ms=0.0, post_ms=0.0, sample_ms=0.5))
        tj = 100.0
        jump.leg_on = {s: tj + body.cfg.ttm_delay_ms for s in "lr"}
        jump.dlm_on = tj + 2.4 + body.cfg.dlm_delay_ms  # DLMn 2.4 ms after TTMn, as the model
        jump.steps(int((tj + 60.0) / body.dt_ms))
        r = jump.finish(
            synthetic_commands("LR", tj),
            TakeoffResult({}, "coupled", None, None, None, False, *([None] * 10)),
        )
        lw, ls, fx = _launch(r, sc.normal)
        out[f"{scene}{'' if adh else '_no_adhesion'}"] = {
            "standing_drift_mm": drift,
            "physics_rtf": rtf,
            "adhesion_released_ms": jump.adhesion_released_ms,
            "ttm_muscle_onset_ms": tj + body.cfg.ttm_delay_ms,
            "took_off": r.took_off,
            "ttm_to_liftoff_ms": r.ttm_to_liftoff_ms,
            "takeoff_speed_mm_s": r.takeoff_speed_mm_s,
            "launch_world_deg": lw,
            "launch_re_surface_deg": ls,
            "launch_forward_x": fx,
            "ceiling_contact_ms": jump.obstacle_ms,
        }
        print("check", scene, adh, out[f"{scene}{'' if adh else '_no_adhesion'}"], flush=True)
    return out


def jobs_for(cfg: dict, n: int) -> list[tuple]:
    jobs = [
        (s, v, float(rv), k)
        for s, vs in cfg["runs"].items()
        for v in vs
        for rv in cfg["rv_ms"]
        for k in range(n)
    ]
    return sorted(jobs, key=lambda j: (-j[2], j[0] != "perch"))


def git_state() -> tuple[str, bool]:
    h = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    return h, dirty


def summarize(t: pd.DataFrame) -> list[dict]:
    from drosophila.experiments.metrics import binomial_ci95

    rows = []
    for (s, v, rv), g in t.groupby(["scene", "variant", "rv_ms"], sort=False):
        to = g[g.took_off]
        pe = float(g.escaped.mean())
        rows.append(
            {
                "scene": s,
                "variant": v,
                "rv_ms": rv,
                "n": len(g),
                "n_takeoff": len(to),
                "p_takeoff": float(g.took_off.mean()),
                "p_escape": pe,
                "ci95_escape": binomial_ci95(pe, len(g)),
                "p_escape_given_takeoff": float(to.escaped.mean()) if len(to) else None,
                "launch_world_deg_median": float(to.launch_world_deg.median()) if len(to) else None,
                "launch_re_surface_deg_median": float(to.launch_re_surface_deg.median())
                if len(to)
                else None,
                "p_ceiling_contact_given_takeoff": float(to.ceiling_contact_ms.notna().mean())
                if len(to)
                else None,
                "n_unresolved": int(g.unresolved.sum()),
            }
        )
    return rows


def figure(t: pd.DataFrame, out: Path, phase1: pd.DataFrame | None) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (out / "figures").mkdir(exist_ok=True)
    groups = [
        ("flat (phase 1)", None, None),
        ("perch", "perch", "coupled"),
        ("perch, TTMn only", "perch", "ttmn_only"),
        ("slope 30°", "slope", "coupled"),
        ("ceiling", "ceiling", "coupled"),
        ("rolling sphere", "rolling", "coupled"),
    ]
    rvs = sorted(t.rv_ms.unique())
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    w = 0.8 / len(rvs)
    colors = {14.0: "#2a6fdb", 40.0: "#d1495b"}
    labels = []
    for i, (lab, s, v) in enumerate(groups):
        labels.append(lab)
        for j, rv in enumerate(rvs):
            if s is None:
                if phase1 is None:
                    continue
                g = phase1[
                    (phase1.r_mm == 5.0) & (phase1.elevation_deg == 0) & (phase1.rv_ms == rv)
                ]
            else:
                g = t[(t.scene == s) & (t.variant == v) & (t.rv_ms == rv)]
            if not len(g):
                continue
            p = g.escaped.mean()
            x = i + (j - (len(rvs) - 1) / 2) * w
            ax.bar(
                x,
                p,
                w * 0.9,
                color=colors.get(rv, "#666"),
                label=f"r/v {rv:g} ms" if i == 1 else None,
            )
            ax.text(x, p + 0.01, f"{int(g.escaped.sum())}/{len(g)}", ha="center", fontsize=7)
    ax.set_xticks(range(len(groups)), labels, fontsize=8)
    ax.set_ylabel("P(escape)")
    ax.set_ylim(0, max(0.35, ax.get_ylim()[1]))
    ax.set_title(
        "3D phase 2: escape by scene (r = 5 mm; same brains as phase 1 except rolling)", fontsize=10
    )
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "escape_by_scene.png", dpi=130)
    plt.close(fig)
    return "escape_by_scene.png"


def pick(t: pd.DataFrame, c: dict, chosen: dict) -> pd.Series | None:
    g = t[(t.scene == c["scene"]) & (t.variant == c["variant"])].sort_values(["rv_ms", "trial"])
    if c["pick"] == "same_as_perch_escape" and "perch_escape" in chosen:
        x = chosen["perch_escape"]
        m = g[(g.rv_ms == x.rv_ms) & (g.trial == x.trial)]
        return m.iloc[0] if len(m) else None
    if c["pick"] == "escape":
        m = g[g.escaped]
        m = m if len(m) else g[g.took_off]
    elif c["pick"] == "ceiling_contact":
        # the ceiling first, then the sphere: prefer the trial that escaped from the open perch
        m = g[
            g.ceiling_contact_ms.notna()
            & (g.contact_ms.isna() | (g.ceiling_contact_ms < g.contact_ms))
        ]
        if "perch_escape" in chosen:
            x = chosen["perch_escape"]
            same = m[(m.rv_ms == x.rv_ms) & (m.trial == x.trial)]
            m = same if len(same) else m
        m = m if len(m) else g[g.took_off]
    else:
        m = g[g.took_off & g.escaped]
        m = m if len(m) else g[g.took_off]
    return m.iloc[0] if len(m) else None


def render_clips(cfg: dict, t: pd.DataFrame, out: Path) -> list[dict]:
    import imageio.v3 as iio
    from flygym import render_trajectories
    from PIL import Image, ImageDraw

    from drosophila.body.threat3d import run_trial_3d

    _init(cfg)
    cc = cfg["clips"]
    media = out / "media"
    media.mkdir(exist_ok=True)
    done, chosen = [], {}
    for c in cc["list"]:
        row = pick(t, c, chosen)
        if row is None:
            print("no trial for clip", c, flush=True)
            continue
        if c["scene"] == "perch" and c["pick"] == "escape":
            chosen["perch_escape"] = row
        body, sc = _body(c["scene"], c["variant"])
        tail = float(cc["tail_after_decided_ms"])
        tr = run_trial_3d(
            _W["b"],
            body,
            _W["cells"],
            dict(
                r_mm=float(cfg["r_mm"]),
                rv_ms=float(row.rv_ms),
                elevation_deg=0.0,
                onset_ms=float(cfg["onset_ms"]),
            ),
            int(row.seed),
            tail_ms=float(cfg["tail_ms"]),
            chunk=int(cfg["chunk"]),
            record=True,
            playback=float(cc["playback"]),
            stop_tail_ms=(tail, tail),
            rolling=sc.rolling,
        )
        frames = render_trajectories(
            body.sim.mj_model, tr.recorded, list(sc.cameras), camera_res=tuple(cc["camera_res"])
        )[0]
        n = len(frames[sc.cameras[0]])
        dt_frame = tr.t_stop_ms / n
        start = int(max(0.0, tr.path.onset_ms - float(cc["pre_onset_ms"])) / dt_frame)
        outcome = "HIT" if tr.contact_ms is not None else "ESCAPE"
        var = " | TTMn only (no wing force)" if c["variant"] == "ttmn_only" else ""
        label = f"{sc.label}{var} | r = {cfg['r_mm']:g} mm, r/v = {row.rv_ms:g} ms"
        imgs = []
        for i in range(start, n):
            tm = i * dt_frame
            im = Image.fromarray(np.concatenate([frames[k][i] for k in sc.cameras], axis=1))
            dr = ImageDraw.Draw(im)
            dr.rectangle((0, 0, im.width, 58), fill=(20, 20, 24))
            dr.text((10, 8), label, fill=(255, 255, 255))
            ev = f"t = {tm:7.1f} ms (loom onset {tr.path.onset_ms:.0f})"
            if tr.body.takeoff_ms is not None and tm >= tr.body.takeoff_ms:
                ev += f" | takeoff {tr.body.takeoff_ms:.1f}"
            if tr.obstacle_ms is not None and tm >= tr.obstacle_ms:
                ev += f" | ceiling contact {tr.obstacle_ms:.1f}"
            if tr.contact_ms is not None and tm >= tr.contact_ms:
                ev += f" | sphere contact {tr.contact_ms:.1f}"
            dr.text((10, 24), ev, fill=(255, 255, 255))
            dr.text(
                (10, 40), f"left: {sc.cameras[0]}   right: {sc.cameras[1]}", fill=(180, 180, 180)
            )
            if tm >= tr.t_stop_ms - tail * 0.5:
                dr.text(
                    (im.width - 90, 40),
                    outcome,
                    fill=(255, 80, 80) if outcome == "HIT" else (120, 255, 120),
                )
            imgs.append(np.asarray(im))
        tag = f"p2_{c['scene']}_{c['variant']}_{outcome.lower()}"
        iio.imwrite(media / f"{tag}.mp4", np.stack(imgs), fps=30, codec="libx264")
        iio.imwrite(
            media / f"{tag}_frame.png",
            imgs[
                min(
                    len(imgs) - 1,
                    int((tr.body.takeoff_ms or tr.contact_ms or 0) / dt_frame) - start + 6,
                )
            ],
        )
        done.append(
            {
                "tag": tag,
                "file": f"{tag}.mp4",
                "scene": c["scene"],
                "variant": c["variant"],
                "rv_ms": float(row.rv_ms),
                "trial": int(row.trial),
                "seed": int(row.seed),
                "takeoff_ms": tr.body.takeoff_ms,
                "contact_ms": tr.contact_ms,
                "ceiling_contact_ms": tr.obstacle_ms,
                "outcome": outcome,
                "video_s": len(imgs) / 30,
            }
        )
        print("clip", done[-1], flush=True)
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--report-only")
    ap.add_argument("--clips", action="store_true")
    ap.add_argument("--publish-clips", action="store_true")
    a = ap.parse_args()
    if a.report_only:
        out = Path(a.report_only)
        cfg = json.loads((out / "manifest.json").read_text())["config"]
        t = pd.read_parquet(out / "trials.parquet")
        checks = json.loads((out / "checks.json").read_text())
    else:
        cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
        commit, dirty = git_state()
        if dirty and not (a.smoke or a.allow_dirty):
            raise SystemExit("uncommitted changes: commit first or pass --allow-dirty")
        name = a.name or ("phase2_smoke" if a.smoke else f"phase2_{time.strftime('%Y%m%d_%H%M')}")
        out = REPO_ROOT / cfg["output_root"] / name
        out.mkdir(parents=True, exist_ok=True)
        checks = body_checks(cfg)
        (out / "checks.json").write_text(json.dumps(checks, indent=1, default=float))
        jobs = jobs_for(cfg, int(cfg["smoke"]["trials"]) if a.smoke else int(cfg["trials"]))
        t0 = time.time()
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cfg,)) as ex:
            rows = list(ex.map(run_one, jobs))
        wall = time.time() - t0
        t = pd.DataFrame(rows)
        t.to_parquet(out / "trials.parquet")
        (out / "manifest.json").write_text(
            json.dumps(
                {
                    "config": cfg,
                    "config_path": a.config,
                    "smoke": a.smoke,
                    "git_commit": commit,
                    "git_dirty": dirty,
                    "workers": a.workers,
                    "wall_s": round(wall, 1),
                    "n_trials": len(t),
                },
                indent=1,
            )
        )
        print(f"wrote {out} ({len(t)} trials, {wall:.0f} s, {a.workers} workers)", flush=True)
    p1 = REPO_ROOT / "data/runs/3d/phase1_20261215/trials.parquet"
    summ = {
        "cells": summarize(t),
        "checks": checks,
        "figure": figure(t, out, pd.read_parquet(p1) if p1.exists() else None),
    }
    want = a.clips if a.report_only else not a.smoke
    if want:
        summ["clips"] = render_clips(cfg, t, out)
        if a.publish_clips:
            dest = REPO_ROOT / "docs" / "media" / "3d"
            dest.mkdir(parents=True, exist_ok=True)
            for c in summ["clips"]:
                shutil.copy(out / "media" / c["file"], dest / c["file"])
    elif (out / "summary.json").exists():
        old = json.loads((out / "summary.json").read_text())
        if "clips" in old:
            summ["clips"] = old["clips"]
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ["cells"], indent=0, default=float)[:4000])


if __name__ == "__main__":
    main()
