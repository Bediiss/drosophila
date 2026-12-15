"""M4 step 3: closed-loop trials (frozen brain + FlyGym body stepped together) and comparison.

Usage:
  uv run python scripts/m4_closed_loop.py configs/m4_closed_loop.yaml [--workers N] [--name NAME]
  uv run python scripts/m4_closed_loop.py configs/m4_closed_loop.yaml --smoke   # 1 trial per r/v
  uv run python scripts/m4_closed_loop.py --report-only data/runs/m4/<run>

Each trial also reruns its brain open loop with the same seed and the same causal encoder fed
the open-loop theta, so the closed loop's effect is measured trial by trial: the two spike trains
must be identical until the body moves. Output: data/runs/m4/<run>/ with manifest.json,
trials.parquet, theta.parquet (1 ms, trials with motor output), summary.json, figures/.
Full runs refuse an uncommitted git tree unless --allow-dirty (automatic with --smoke).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
    key = f"{base}|closed_loop|{rv_ms}|{trial}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little") & 0x7FFFFFFF


def _init(cfg: dict) -> None:
    import torch

    from drosophila.body.closed_loop import output_cells
    from drosophila.body.suite import coupling_from_files
    from drosophila.body.takeoff import Body
    from drosophila.experiments.baseline import load_baseline

    torch.set_num_threads(1)
    b = load_baseline(REPO_ROOT / cfg["baseline_config"])
    nodes = pd.read_parquet(REPO_ROOT / b.config["subgraph_dir"] / "nodes.parquet")
    _W.update(
        b=b,
        cells=output_cells(b, nodes),
        body=Body(coupling_from_files(cfg["body_config"], {})),
        cfg=cfg,
    )


def run_one(args: tuple[float, int]) -> tuple[dict, pd.DataFrame | None]:
    from drosophila.body.closed_loop import run_closed_loop, run_open_loop
    from drosophila.body.escape import score_escape

    rv, trial = args
    b, cells, body, cfg = _W["b"], _W["cells"], _W["body"], _W["cfg"]
    obj = cfg["object"]
    seed = trial_seed(int(cfg["seed"]), rv, trial)
    t0 = time.time()
    tr = run_closed_loop(
        b,
        body,
        cells,
        rv,
        seed,
        r_mm=float(obj["r_mm"]),
        onset_ms=float(cfg["onset_ms"]),
        tail_ms=float(cfg["tail_ms"]),
    )
    wall = time.time() - t0
    t, sp_open, _, th_open = run_open_loop(
        b, rv, seed, causal=True, onset_ms=float(cfg["onset_ms"]), tail_ms=float(cfg["tail_ms"])
    )
    dt = b.circuit.params.dt
    sp = tr.spikes
    n = min(len(sp), len(sp_open))
    neq = np.nonzero(np.any(sp[:n] != sp_open[:n], axis=1))[0]
    if len(neq):
        first_diff = float(min(sp[neq[0], 1], sp_open[neq[0], 1]) * dt)
    elif len(sp) != len(sp_open):
        first_diff = float((sp if len(sp) > n else sp_open)[n, 1] * dt)
    else:
        first_diff = None
    gf_idx = [i for i, (name, _) in cells.items() if name == "GF"]
    after = sp_open[np.isin(sp_open[:, 0], gf_idx) & (sp_open[:, 1] * dt >= tr.onset_ms)]
    open_first_gf = float(after[:, 1].min() * dt) if len(after) else None

    cmd, res = tr.commands, tr.body
    th_cap = np.minimum(tr.theta_deg, 90.0)
    d = np.abs(th_cap - th_open)
    stop_ms = cmd.loom_stop_ms
    row = {
        "rv_ms": rv,
        "trial": trial,
        "seed": seed,
        "wall_s": wall,
        "collision_ms": tr.collision_ms,
        "loom_stop_ms": stop_ms,
        "first_gf_ms": cmd.first("GF"),
        "first_ttmn_ms": cmd.first("TTMn"),
        "first_dlmn_ms": cmd.first("DLMn"),
        "ttmn_sides": cmd.ttmn_sides,
        "motor_onset_ms": res.motor_onset_ms,
        "took_off": res.took_off,
        "takeoff_ms": res.takeoff_ms,
        "takeoff_re_collision_ms": (res.takeoff_ms - tr.collision_ms) if res.took_off else None,
        "takeoff_before_stop": bool(res.took_off and res.takeoff_ms < stop_ms),
        "takeoff_speed_mm_s": res.takeoff_speed_mm_s,
        "launch_angle_deg": res.launch_angle_deg,
        "open_causal_first_gf_ms": open_first_gf,
        "spikes_identical_to_open_causal": first_diff is None,
        "first_spike_difference_ms": first_diff,
    }
    mo = res.motor_onset_ms
    k_mo = int(round(mo / dt)) if mo is not None else len(d)
    row["max_dtheta_before_motor_deg"] = float(d[:k_mo].max())
    row["max_dtheta_after_motor_deg"] = float(d[k_mo:].max()) if k_mo < len(d) else 0.0
    if res.took_off:
        k = int(round(res.takeoff_ms / dt))
        for ms in (10, 20, 50):
            j = min(k + int(ms / dt), len(d) - 1)
            row[f"theta_open_takeoff_plus{ms}_deg"] = float(th_open[j])
            row[f"theta_closed_takeoff_plus{ms}_deg"] = float(tr.theta_deg[j])
        reach = np.nonzero(tr.theta_deg[k:] >= 90.0)[0]
        row["closed_reaches_90_ms"] = float(t[k + reach[0]]) if len(reach) else None
        row["closed_90_delay_vs_open_ms"] = float(t[k + reach[0]] - stop_ms) if len(reach) else None
        row["theta_closed_at_open_stop_deg"] = float(
            tr.theta_deg[min(int(stop_ms / dt), len(d) - 1)]
        )
    for r in [obj["r_mm"], *obj["r_mm_sensitivity"]]:
        s = (
            score_escape(
                res.took_off,
                res.takeoff_ms,
                tr.collision_ms,
                res.trajectory,
                res.head_xyz_standing,
                float(r),
                float(obj["clearance_margin_mm"]),
                rv,
                dlm_on_at_end=res.dlm_on_at_end,
                grounded_at_end=res.grounded_at_end,
                ground_z_mm=res.trajectory["com_z"][0] if res.trajectory.get("com_z") else None,
            )
            if res.trajectory
            else {"escaped": False, "outran": False}
        )
        row[f"escaped_r{r:g}"] = bool(s["escaped"])
        row[f"outran_r{r:g}"] = bool(s.get("outran", False))
    row["escaped"] = row[f"escaped_r{obj['r_mm']:g}"]
    theta = None
    if mo is not None:
        every = int(round(1.0 / dt))
        sl = slice(int(tr.onset_ms / dt), len(t), every)
        theta = pd.DataFrame(
            {
                "rv_ms": rv,
                "trial": trial,
                "t_ms": t[sl],
                "theta_open_deg": th_open[sl],
                "theta_closed_deg": tr.theta_deg[sl],
                "eye_x": tr.eye_xyz[sl, 0],
                "eye_y": tr.eye_xyz[sl, 1],
                "eye_z": tr.eye_xyz[sl, 2],
            }
        )
    return row, theta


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


def summarize(trials: pd.DataFrame, cfg: dict) -> dict:
    from scipy.stats import fisher_exact, mannwhitneyu

    from drosophila.experiments.metrics import binomial_ci95

    ref = pd.read_parquet(REPO_ROOT / cfg["open_loop_reference"]["m4_run"] / "bodies.parquet")
    ref = ref[(ref.variant == "coupled") & (ref.condition == "control")]
    out = {"per_rv": {}}
    ce_path = REPO_ROOT / cfg["open_loop_reference"].get(
        "causal_e1", "data/runs/m4/causal_e1/summary.json"
    )
    causal = json.loads(ce_path.read_text()) if ce_path.is_file() else {}
    for rv, g in trials.groupby("rv_ms"):
        o = ref[ref.rv_ms == rv]
        n, k = len(g), int(g.took_off.sum())
        no, ko = len(o), int(o.took_off.sum())
        k_oc = int(g.open_causal_first_gf_ms.notna().sum())
        tc = g.loc[g.took_off, "takeoff_re_collision_ms"].to_numpy(float)
        to = o.loc[o.took_off, "takeoff_re_collision_ms"].to_numpy(float)
        mw = mannwhitneyu(tc, to).pvalue if len(tc) >= 2 and len(to) >= 2 else None
        out["per_rv"][str(rv)] = {
            "n_closed": n,
            "p_takeoff_closed": k / n,
            "ci95_closed": binomial_ci95(k / n, n),
            "p_gf_closed": float(g.first_gf_ms.notna().mean()),
            "p_gf_open_causal_same_seeds": k_oc / n,
            "p_escape_closed_r5": float(g.escaped.mean()),
            "n_open": no,
            "p_takeoff_open": ko / no,
            "ci95_open": binomial_ci95(ko / no, no),
            "p_escape_open_r5": float(o.escaped.mean()),
            "fisher_p_takeoff": float(fisher_exact([[k, n - k], [ko, no - ko]]).pvalue),
            "closed_inside_open_ci": bool(
                binomial_ci95(ko / no, no)[0] <= k / n <= binomial_ci95(ko / no, no)[1]
            ),
            "takeoff_re_collision_closed_ms": [round(x, 1) for x in sorted(tc)],
            "median_takeoff_re_collision_open_ms": float(np.median(to)) if len(to) else None,
            "iqr_takeoff_re_collision_open_ms": [
                float(np.percentile(to, 25)),
                float(np.percentile(to, 75)),
            ]
            if len(to)
            else None,
            "mannwhitney_p_timing": mw,
            "n_identical_spike_trains": int(g.spikes_identical_to_open_causal.sum()),
            "max_dtheta_before_motor_deg": float(g.max_dtheta_before_motor_deg.max()),
        }
        ce = causal.get(f"{rv:g}") or causal.get(str(int(rv)))
        if ce:
            kc = round(ce["p_gf_causal"] * 300)
            out["per_rv"][str(rv)].update(
                p_takeoff_open_causal_300=ce["p_gf_causal"],
                ci95_open_causal_300=ce["ci"],
                fisher_p_vs_open_causal_300=float(
                    fisher_exact([[k, n - k], [kc, 300 - kc]]).pvalue
                ),
                median_first_gf_re_collision_causal_300_ms=ce["median_first_gf_re_coll_causal"],
                median_first_gf_re_collision_nnls_300_ms=ce["median_first_gf_re_coll_nnls"],
            )
    m = trials[trials.motor_onset_ms.notna()]
    ok = m[m.first_spike_difference_ms.notna()]
    out["spike_divergence_after_motor_onset_ms"] = sorted(
        (ok.first_spike_difference_ms - ok.motor_onset_ms).round(1).tolist()
    )
    out["n_with_motor_output"] = len(m)
    out["n_motor_identical_whole_trial"] = int(m.spikes_identical_to_open_causal.sum())
    out["any_divergence_before_motor_onset"] = bool(
        (trials.first_spike_difference_ms < trials.motor_onset_ms.fillna(np.inf)).any()
    )
    k, n = int(trials.took_off.sum()), len(trials)
    ko, no = int(ref.took_off.sum()), len(ref)
    out["pooled"] = {
        "takeoff_closed": [k, n],
        "takeoff_open": [ko, no],
        "fisher_p": float(fisher_exact([[k, n - k], [ko, no - ko]]).pvalue),
    }
    return out


def figures(trials: pd.DataFrame, theta: pd.DataFrame, summ: dict, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, grey, orange = "#2a6fdb", "#333333", "#edae49"
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    names = []
    # 1. P(takeoff) vs r/v
    rvs = sorted(float(x) for x in summ["per_rv"])
    s = [summ["per_rv"][str(r)] for r in rvs]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    x = np.arange(len(rvs))
    for off, key, ci, col, lab in (
        (-0.12, "p_takeoff_open", "ci95_open", grey, "open loop, NNLS encoder, step 2 (n = 300)"),
        (0.12, "p_takeoff_closed", "ci95_closed", blue, "closed loop, causal encoder (n = 10)"),
    ):
        p = np.array([d[key] for d in s])
        lo = p - np.array([d[ci][0] for d in s])
        hi = np.array([d[ci][1] for d in s]) - p
        ax.errorbar(
            x + off, p, yerr=[lo, hi], fmt="o", color=col, ms=6, capsize=3, lw=1.5, label=lab
        )
    if "p_takeoff_open_causal_300" in s[0]:
        p = np.array([d["p_takeoff_open_causal_300"] for d in s])
        lo = p - np.array([d["ci95_open_causal_300"][0] for d in s])
        hi = np.array([d["ci95_open_causal_300"][1] for d in s]) - p
        ax.errorbar(
            x,
            p,
            yerr=[lo, hi],
            fmt="s",
            color=orange,
            ms=5,
            capsize=3,
            lw=1.5,
            label="open loop, causal encoder (n = 300; P(GF) = P(takeoff))",
        )
    ax.plot(
        x + 0.12,
        [d["p_gf_open_causal_same_seeds"] for d in s],
        "x",
        color=grey,
        ms=7,
        label="closed-loop seeds rerun open loop (causal)",
    )
    ax.set_xticks(x, [f"{r:g}" for r in rvs])
    ax.set_xlabel("r/v (ms)")
    ax.set_ylabel("P(takeoff)")
    ax.set_ylim(0, 1)
    ax.set_title("Closed vs open loop: takeoff probability (95% Wilson CIs)", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "p_takeoff_closed_vs_open.png", dpi=130)
    plt.close(fig)
    names.append("p_takeoff_closed_vs_open.png")
    # 2. theta: open vs live, a few takeoff trials
    took = trials[trials.took_off].sort_values(["rv_ms", "trial"])
    pick = took.groupby("rv_ms").head(1).head(4)
    if len(pick) and len(theta):
        fig, axes = plt.subplots(1, len(pick), figsize=(3.2 * len(pick), 3.2), squeeze=False)
        for ax, (_, r) in zip(axes[0], pick.iterrows(), strict=False):
            th = theta[(theta.rv_ms == r.rv_ms) & (theta.trial == r.trial)]
            tc = th.t_ms - r.collision_ms
            m = (th.t_ms > r.takeoff_ms - 60) & (tc < 30)
            ax.plot(tc[m], th.theta_open_deg[m], color=grey, lw=1.5, label="open loop (90° hold)")
            ax.plot(tc[m], th.theta_closed_deg[m], color=blue, lw=1.5, label="closed loop, live")
            ax.axvline(r.takeoff_ms - r.collision_ms, color=orange, lw=1, label="takeoff")
            ax.axhline(90, color="#999999", lw=0.8, ls=":")
            ax.set_title(f"r/v {r.rv_ms:g} ms, trial {int(r.trial)}", fontsize=9)
            ax.set_xlabel("time re projected collision (ms)")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].set_ylabel("θ (deg)")
        axes[0, 0].legend(fontsize=7, frameon=False)
        fig.suptitle(
            "Angular size seen by the fly: closed loop diverges after liftoff "
            "(encoder caps at 90°)",
            fontsize=9,
        )
        fig.tight_layout()
        fig.savefig(fig_dir / "theta_closed_vs_open.png", dpi=130)
        plt.close(fig)
        names.append("theta_closed_vs_open.png")
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--name")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--report-only")
    a = ap.parse_args()
    if a.report_only:
        out = Path(a.report_only)
        cfg = json.loads((out / "manifest.json").read_text())["config"]
        trials = pd.read_parquet(out / "trials.parquet")
        theta = pd.read_parquet(out / "theta.parquet")
    else:
        cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
        n_tr = 1 if a.smoke else int(cfg["trials"])
        commit, dirty = git_state()
        if dirty and not (a.smoke or a.allow_dirty):
            raise SystemExit("uncommitted changes: commit first or pass --allow-dirty")
        name = a.name or (
            "closed_loop_smoke" if a.smoke else f"closed_loop_{time.strftime('%Y%m%d_%H%M')}"
        )
        out = REPO_ROOT / cfg["output_root"] / name
        out.mkdir(parents=True, exist_ok=True)
        jobs = [(float(rv), k) for rv in cfg["rv_ms"] for k in range(n_tr)]
        t0 = time.time()
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cfg,)) as ex:
            res = list(ex.map(run_one, jobs))
        wall = time.time() - t0
        trials = pd.DataFrame([r for r, _ in res])
        th = [x for _, x in res if x is not None]
        theta = pd.concat(th, ignore_index=True) if th else pd.DataFrame()
        trials.to_parquet(out / "trials.parquet")
        theta.to_parquet(out / "theta.parquet")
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
                    "n_trials": len(trials),
                },
                indent=1,
            )
        )
        print(f"wrote {out} ({len(trials)} trials, {wall:.0f} s, {a.workers} workers)")
    summ = summarize(trials, cfg)
    summ["figures"] = figures(trials, theta, summ, out)
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
