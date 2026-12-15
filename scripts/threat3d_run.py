"""3D phase 1: flat-arena sphere approaches (size x speed envelope, dorsal-frontal dives),
continuous closed loop from t = 0, plus rendered clips.

Usage:
  uv run python scripts/threat3d_run.py configs/threat3d_phase1.yaml [--workers 8] [--name NAME]
  uv run python scripts/threat3d_run.py configs/threat3d_phase1.yaml --smoke      # 1 trial/cell
  uv run python scripts/threat3d_run.py --report-only data/runs/3d/<run> [--clips]

Output: data/runs/3d/<run>/ with manifest.json, trials.parquet, summary.json, figures/, media/.
Clips are copied to docs/media/3d/ with --publish-clips.
Full runs refuse an uncommitted tree unless --allow-dirty (automatic with --smoke).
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


def trial_seed(base: int, rv_ms: float, trial: int) -> int:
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


def _body(r_mm: float, overrides: dict | None = None):
    from drosophila.body.suite import coupling_from_files
    from drosophila.body.takeoff import Body
    from drosophila.body.threat3d import arena_for

    key = (r_mm, tuple(sorted((overrides or {}).items())))
    if key not in _W["bodies"]:
        cfg = _W["cfg"]
        over = {"adhesion_gain": float(cfg["adhesion_gain"]), **(overrides or {})}
        _W["bodies"][key] = Body(
            coupling_from_files(cfg["body_config"], over), arena=arena_for(r_mm)
        )
    return _W["bodies"][key]


def _row(tr, r, rv, el, trial, block, wall) -> dict:
    res, cmd = tr.body, tr.commands
    return {
        "block": block,
        "r_mm": r,
        "rv_ms": rv,
        "elevation_deg": el,
        "trial": trial,
        "seed": tr.seed,
        "first_gf_ms": cmd.first("GF"),
        "first_ttmn_ms": cmd.first("TTMn"),
        "first_dlmn_ms": cmd.first("DLMn"),
        "motor_onset_ms": res.motor_onset_ms,
        "took_off": bool(res.took_off),
        "takeoff_ms": res.takeoff_ms,
        "stop90_ms": tr.path.stop_ms,
        "surface_at_eye_ms": tr.path.contact_ms,
        "centre_at_eye_ms": tr.path.t_c,
        "takeoff_re_surface_at_eye_ms": (res.takeoff_ms - tr.path.contact_ms)
        if res.took_off
        else None,
        "contact_ms": tr.contact_ms,
        "hit": tr.contact_ms is not None,
        "escaped": tr.contact_ms is None and not tr.unresolved,
        "min_clearance_mm": tr.min_clearance_mm if np.isfinite(tr.min_clearance_mm) else None,
        "unresolved": tr.unresolved,
        "takeoff_before_contact": bool(
            res.took_off and (tr.contact_ms is None or res.takeoff_ms < tr.contact_ms)
        ),
        "ttm_to_liftoff_ms": res.ttm_to_liftoff_ms,
        "takeoff_speed_mm_s": res.takeoff_speed_mm_s,
        "launch_angle_deg": res.launch_angle_deg,
        "standing_drift_mm": tr.standing_drift_mm,
        "t_stop_ms": tr.t_stop_ms,
        "wall_s": wall,
    }


def run_one(job: tuple) -> dict:
    from drosophila.body.threat3d import run_trial_3d

    block, r, rv, el, trial = job
    cfg = _W["cfg"]
    seed = trial_seed(int(cfg["seed"]), rv, trial)
    t0 = time.perf_counter()
    tr = run_trial_3d(
        _W["b"],
        _body(r),
        _W["cells"],
        dict(r_mm=r, rv_ms=rv, elevation_deg=el, onset_ms=float(cfg["onset_ms"])),
        seed,
        tail_ms=float(cfg["tail_ms"]),
        chunk=int(cfg["chunk"]),
    )
    return _row(tr, r, rv, el, trial, block, time.perf_counter() - t0)


def jobs_for(cfg: dict, trials_override: int | None) -> list[tuple]:
    jobs, seen = [], set()
    for block, c in cfg["cells"].items():
        n = trials_override or int(c["trials"])
        for r in c["r_mm"]:
            for rv in c["rv_ms"]:
                for el in c["elevation_deg"]:
                    if (r, rv, el) in seen:
                        continue
                    seen.add((r, rv, el))
                    jobs += [(block, float(r), float(rv), float(el), k) for k in range(n)]
    return sorted(jobs, key=lambda j: -j[2])  # slow looms first (load balance)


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


def summarize(t: pd.DataFrame) -> dict:
    from drosophila.experiments.metrics import binomial_ci95

    cells = []
    for (r, rv, el), g in t.groupby(["r_mm", "rv_ms", "elevation_deg"]):
        n = len(g)
        to = g[g.took_off]
        cells.append(
            {
                "r_mm": r,
                "rv_ms": rv,
                "elevation_deg": el,
                "n": n,
                "p_takeoff": float(g.took_off.mean()),
                "p_escape": float(g.escaped.mean()),
                "ci95_escape": binomial_ci95(float(g.escaped.mean()), n),
                "p_escape_given_takeoff": float(to.escaped.mean()) if len(to) else None,
                "n_takeoff": len(to),
                "p_takeoff_before_contact": float(g.takeoff_before_contact.mean()),
                "median_takeoff_re_surface_at_eye_ms": float(
                    to.takeoff_re_surface_at_eye_ms.median()
                )
                if len(to)
                else None,
                "n_unresolved": int(g.unresolved.sum()),
            }
        )
    to = t[t.took_off]
    return {
        "cells": cells,
        "n_trials": len(t),
        "standing_drift_max_mm": float(t.standing_drift_mm.max()),
        "ttm_to_liftoff_ms": [float(to.ttm_to_liftoff_ms.min()), float(to.ttm_to_liftoff_ms.max())]
        if len(to)
        else None,
        "takeoff_speed_mm_s_median": float(to.takeoff_speed_mm_s.median()) if len(to) else None,
        "takeoff_speed_mm_s_range": [
            float(to.takeoff_speed_mm_s.min()),
            float(to.takeoff_speed_mm_s.max()),
        ]
        if len(to)
        else None,
        "n_unresolved": int(t.unresolved.sum()),
        "wall_s_per_trial_median": float(t.wall_s.median()),
        "sim_s_total": float(t.t_stop_ms.sum() / 1000),
        "wall_s_total_worker": float(t.wall_s.sum()),
    }


def figures(t: pd.DataFrame, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    names = []
    lvl = t[t.elevation_deg == 0]
    rs, rvs = sorted(lvl.r_mm.unique()), sorted(lvl.rv_ms.unique())
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, col, title in ((axes[0], "took_off", "P(takeoff)"), (axes[1], "escaped", "P(escape)")):
        m = np.full((len(rs), len(rvs)), np.nan)
        for i, r in enumerate(rs):
            for j, rv in enumerate(rvs):
                g = lvl[(lvl.r_mm == r) & (lvl.rv_ms == rv)]
                if len(g):
                    m[i, j] = g[col].mean()
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1, origin="lower", aspect="auto")
        for i in range(len(rs)):
            for j in range(len(rvs)):
                if not np.isnan(m[i, j]):
                    n = len(lvl[(lvl.r_mm == rs[i]) & (lvl.rv_ms == rvs[j])])
                    ax.text(
                        j,
                        i,
                        f"{m[i, j]:.2f}\nn={n}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if m[i, j] > 0.55 else "#222222",
                    )
        ax.set_xticks(range(len(rvs)), [f"{v:g}" for v in rvs])
        ax.set_yticks(range(len(rs)), [f"{v:g}" for v in rs])
        ax.set_xlabel("r/v (ms)")
        if ax is axes[0]:
            ax.set_ylabel("sphere radius r (mm)")
        ax.set_title(f"{title}, level frontal approach", fontsize=10)
    fig.colorbar(im, ax=axes[:2], shrink=0.8, label="probability")
    ax = axes[2]
    dv = t[t.r_mm == 5.0]
    colors = {14.0: "#2a6fdb", 40.0: "#d1495b"}
    for rv, col in colors.items():
        g = dv[dv.rv_ms == rv].groupby("elevation_deg")
        els = sorted(g.groups)
        if not els:
            continue
        pe = [g.get_group(e).escaped.mean() for e in els]
        pt = [g.get_group(e).took_off.mean() for e in els]
        ax.plot(els, pe, "o-", color=col, lw=2, label=f"P(escape), r/v {rv:g} ms")
        ax.plot(els, pt, "s--", color=col, lw=1, alpha=0.6, label=f"P(takeoff), r/v {rv:g} ms")
    ax.set_xticks([0, 30, 60])
    ax.set_xlabel("approach elevation (deg above level)")
    ax.set_ylim(0, 1)
    ax.set_title("Dorsal-frontal dives, r = 5 mm", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "3D phase 1: escape envelope (closed loop from t = 0, exact sphere contact)", fontsize=10
    )
    fig.savefig(fig_dir / "escape_envelope.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    names.append("escape_envelope.png")
    return names


# ---- clips -------------------------------------------------------------------------------
def pick_clips(t: pd.DataFrame, r: float) -> list[dict]:
    """fast escape, fast hit, 60 deg dive, TTMn-only failure and GF-silenced non-escape."""
    lvl = t[(t.r_mm == r) & (t.elevation_deg == 0)]
    out = []
    esc = lvl[lvl.escaped].sort_values(["rv_ms", "trial"])
    if len(esc):
        e = esc.iloc[0]
        out.append(
            dict(
                tag="fast_escape",
                rv=e.rv_ms,
                el=0.0,
                trial=int(e.trial),
                over={},
                silence=(),
                cam="cam34",
            )
        )
        out.append(
            dict(
                tag="ttmn_only_failure",
                rv=e.rv_ms,
                el=0.0,
                trial=int(e.trial),
                over={"dlm_force_bw": 0.0},
                silence=(),
                cam="cam34",
            )
        )
        out.append(
            dict(
                tag="gf_silenced_no_escape",
                rv=e.rv_ms,
                el=0.0,
                trial=int(e.trial),
                over={},
                silence=("DNp01",),
                cam="cam34",
            )
        )
    fast = lvl[lvl.rv_ms == lvl.rv_ms.min()]
    hit = fast[fast.took_off & fast.hit]
    hit = hit if len(hit) else fast[fast.hit]
    if len(hit):
        h = hit.iloc[0]
        out.append(
            dict(
                tag="fast_hit",
                rv=h.rv_ms,
                el=0.0,
                trial=int(h.trial),
                over={},
                silence=(),
                cam="cam34",
            )
        )
    dive = t[(t.r_mm == r) & (t.elevation_deg == 60)].sort_values(["rv_ms", "trial"])
    d = dive[dive.took_off]
    d = d if len(d) else dive
    if len(d):
        x = d.iloc[0]
        out.append(
            dict(
                tag=f"dive60_{'escape' if x.escaped else 'hit'}",
                rv=x.rv_ms,
                el=60.0,
                trial=int(x.trial),
                over={},
                silence=(),
                cam="cam34_high",
            )
        )
    return out


def render_clips(cfg: dict, t: pd.DataFrame, out: Path) -> list[dict]:
    import imageio.v3 as iio
    from flygym import render_trajectories
    from PIL import Image, ImageDraw

    from drosophila.body.threat3d import run_trial_3d

    _init(cfg)
    cc = cfg["clips"]
    media = out / "media"
    media.mkdir(exist_ok=True)
    done = []
    for c in pick_clips(t, float(cc["r_mm"])):
        body = _body(float(cc["r_mm"]), c["over"])
        seed = trial_seed(int(cfg["seed"]), c["rv"], c["trial"])
        tail = float(cc["tail_after_decided_ms"])
        tr = run_trial_3d(
            _W["b"],
            body,
            _W["cells"],
            dict(
                r_mm=float(cc["r_mm"]),
                rv_ms=float(c["rv"]),
                elevation_deg=float(c["el"]),
                onset_ms=float(cfg["onset_ms"]),
            ),
            seed,
            silence_types=c["silence"],
            tail_ms=float(cfg["tail_ms"]),
            chunk=int(cfg["chunk"]),
            record=True,
            playback=float(cc["playback"]),
            stop_tail_ms=(tail, tail),
        )
        frames = render_trajectories(
            body.sim.mj_model, tr.recorded, c["cam"], camera_res=tuple(cc["camera_res"])
        )[0][c["cam"]]
        dt_frame = tr.t_stop_ms / len(frames)
        outcome = "HIT" if tr.contact_ms is not None else "ESCAPE"
        label = (
            f"r = {cc['r_mm']:g} mm, r/v = {c['rv']:g} ms, elevation {c['el']:g} deg"
            + (", TTMn only (no DLM)" if c["over"] else "")
            + (", GF silenced" if c["silence"] else "")
        )
        imgs = []
        for i, f in enumerate(frames):
            tm = i * dt_frame
            im = Image.fromarray(f)
            dr = ImageDraw.Draw(im)
            dr.rectangle((0, 0, im.width, 58), fill=(20, 20, 24))
            dr.text((10, 8), label, fill=(255, 255, 255))
            ev = f"t = {tm:7.1f} ms"
            if tr.body.takeoff_ms is not None and tm >= tr.body.takeoff_ms:
                ev += f"  | takeoff {tr.body.takeoff_ms:.1f}"
            if tr.contact_ms is not None and tm >= tr.contact_ms:
                ev += f"  | contact {tr.contact_ms:.1f}"
            dr.text((10, 24), ev, fill=(255, 255, 255))
            if tm >= tr.t_stop_ms - float(cc["tail_after_decided_ms"]) * 0.5:
                dr.text(
                    (10, 40), outcome, fill=(255, 80, 80) if outcome == "HIT" else (120, 255, 120)
                )
            imgs.append(np.asarray(im))
        path = media / f"{c['tag']}.mp4"
        iio.imwrite(path, np.stack(imgs), fps=30, codec="libx264")
        done.append(
            {
                **{k: v for k, v in c.items() if k != "over"},
                "dlm_force_bw": c["over"].get("dlm_force_bw", 1.0),
                "seed": seed,
                "file": path.name,
                "takeoff_ms": tr.body.takeoff_ms,
                "contact_ms": tr.contact_ms,
                "escaped": tr.contact_ms is None,
                "frames": len(frames),
                "sim_ms": tr.t_stop_ms,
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
    ap.add_argument("--clips", action="store_true", help="with --report-only: render clips")
    ap.add_argument("--publish-clips", action="store_true", help="copy clips to docs/media/3d")
    a = ap.parse_args()
    if a.report_only:
        out = Path(a.report_only)
        man = json.loads((out / "manifest.json").read_text())
        cfg = man["config"]
        t = pd.read_parquet(out / "trials.parquet")
    else:
        cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
        commit, dirty = git_state()
        if dirty and not (a.smoke or a.allow_dirty):
            raise SystemExit("uncommitted changes: commit first or pass --allow-dirty")
        name = a.name or ("smoke" if a.smoke else f"phase1_{time.strftime('%Y%m%d_%H%M')}")
        out = REPO_ROOT / cfg["output_root"] / name
        out.mkdir(parents=True, exist_ok=True)
        jobs = jobs_for(cfg, cfg["smoke"]["trials"] if a.smoke else None)
        t0 = time.time()
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cfg,)) as ex:
            rows = list(ex.map(run_one, jobs))
        wall = time.time() - t0
        t = pd.DataFrame(rows)
        t.to_parquet(out / "trials.parquet")
        man = {
            "config": cfg,
            "config_path": a.config,
            "smoke": a.smoke,
            "git_commit": commit,
            "git_dirty": dirty,
            "workers": a.workers,
            "wall_s": round(wall, 1),
            "n_trials": len(t),
        }
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
        print(f"wrote {out} ({len(t)} trials, {wall:.0f} s, {a.workers} workers)", flush=True)
    summ = summarize(t)
    summ["figures"] = figures(t, out)
    want_clips = a.clips if a.report_only else not a.smoke
    if want_clips:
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
    print(json.dumps({k: v for k, v in summ.items() if k != "cells"}, indent=1, default=float))


if __name__ == "__main__":
    main()
