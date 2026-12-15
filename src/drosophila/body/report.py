"""M4 open-loop report: metrics, figures, renders and report.md from a saved run folder."""

# ruff: noqa: E501  (report-template strings)

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from drosophila.experiments.metrics import binomial_ci95  # noqa: E402

BLUE, GREY, RED, ORANGE, GREEN = "#2a6fdb", "#333333", "#d1495b", "#edae49", "#3d9970"
VR2014 = {8.0: 0.368, 14.0: 0.241, 40.0: 0.210, 70.0: 0.178, 140.0: 0.085}


def _rate(d, col):
    n = len(d)
    p = float(d[col].fillna(False).astype(bool).mean()) if n else float("nan")
    lo, hi = binomial_ci95(p, n) if n else (float("nan"), float("nan"))
    return p, lo, hi, n


def summarise(b: pd.DataFrame, r_main: float, r_sens: list[float]) -> dict:
    out = {}
    # takeoff / escape rates per variant x condition x r/v (over all trials, incl. no spikes)
    rows = []
    full = b[~b.standing_control]
    for (v, cond, rv), d in full.groupby(["variant", "condition", "rv_ms"]):
        p, lo, hi, n = _rate(d, "took_off")
        e, elo, ehi, _ = _rate(d, "escaped")
        to = d[d.took_off.fillna(False).astype(bool)]
        rows.append(
            {
                "variant": v,
                "condition": cond,
                "rv_ms": rv,
                "n": n,
                "p_takeoff": p,
                "ci_lo": lo,
                "ci_hi": hi,
                "p_escape": e,
                "esc_ci_lo": elo,
                "esc_ci_hi": ehi,
                "takeoff_re_collision_ms_median": float(to.takeoff_re_collision_ms.median())
                if len(to)
                else None,
                "frac_takeoff_before_collision": float((to.takeoff_re_collision_ms < 0).mean())
                if len(to)
                else None,
                **{
                    f"p_escape_r{r:g}": float(
                        d[f"escaped_r{r:g}"].fillna(False).astype(bool).mean()
                    )
                    if f"escaped_r{r:g}" in d
                    else None
                    for r in [r_main, *r_sens]
                },
            }
        )
    out["rates"] = rows
    # kinematics per variant (control, took off)
    kin = []
    cols = [
        "ttm_to_liftoff_ms",
        "takeoff_speed_mm_s",
        "launch_angle_deg",
        "body_pitch_deg",
        "body_roll_deg",
        "head_rise_at_takeoff_mm",
        "max_height_mm",
        "mean_angular_speed_deg_ms",
    ]
    for v, d in b[
        (b.condition == "control") & b.took_off.fillna(False).astype(bool) & ~b.standing_control
    ].groupby("variant"):
        k = {
            "variant": v,
            "n_takeoffs": len(d),
            "relanded_frac": float(d.relanded.fillna(False).astype(bool).mean()),
        }
        for c in cols:
            x = d[c].astype(float)
            k[c] = {
                "median": float(x.median()),
                "p25": float(x.quantile(0.25)),
                "p75": float(x.quantile(0.75)),
            }
        if "abs_roll" not in k:
            k["abs_roll_deg_median"] = float(d.body_roll_deg.astype(float).abs().median())
        kin.append(k)
    out["kinematics"] = kin
    # by TTMn sides (literal vs coupled on one-sided trials)
    sides = []
    for (v, s), d in b[(b.condition == "control") & b.simulated & ~b.standing_control].groupby(
        ["variant", "ttmn_sides"]
    ):
        p, lo, hi, n = _rate(d, "took_off")
        e, *_ = _rate(d, "escaped")
        sides.append(
            {
                "variant": v,
                "ttmn_sides": s or "none",
                "n": n,
                "p_takeoff": p,
                "p_escape": e,
                "abs_roll_median": float(
                    d[d.took_off.fillna(False).astype(bool)]
                    .body_roll_deg.astype(float)
                    .abs()
                    .median()
                )
                if d.took_off.any()
                else None,
            }
        )
    out["by_ttmn_sides"] = sides
    st = b[b.standing_control]
    out["standing_controls"] = {
        "n": int(len(st)),
        "false_takeoffs": int(st.took_off.fillna(False).astype(bool).sum()),
        "max_height_mm_max": float(st.max_height_mm.max()) if len(st) else None,
    }
    # checks: pitch sign and DLM force frame
    c = b[(b.variant == "coupled") & b.took_off.fillna(False).astype(bool)]
    out["checks"] = {
        "pitch_negative_and_head_up_frac": float(
            ((c.body_pitch_deg < 0) == (c.head_rise_at_takeoff_mm > 0)).mean()
        )
        if len(c)
        else None,
        "median_pitch_deg": float(c.body_pitch_deg.median()) if len(c) else None,
        "median_head_rise_mm": float(c.head_rise_at_takeoff_mm.median()) if len(c) else None,
        "com_vz_sd_with_dlm_mm_s_median": float(c.vz_sd_airborne_dlm_mm_s.median())
        if c.vz_sd_airborne_dlm_mm_s.notna().any()
        else None,
    }
    # d_DLM sensitivity: same trials, model latency vs biological latency
    bio = b[b.variant == "coupled_dlm_bio_latency"]
    if len(bio):
        key = ["condition", "rv_ms", "trial"]
        m = bio.merge(b[b.variant == "coupled"], on=key, suffixes=("_bio", "_model"))
        out["dlm_latency_sensitivity"] = {
            "n": int(len(m)),
            **{
                f"{c}_{s}_median": float(m[f"{c}_{s}"].astype(float).median())
                for c in (
                    "takeoff_speed_mm_s",
                    "launch_angle_deg",
                    "body_pitch_deg",
                    "max_height_mm",
                    "ttm_to_liftoff_ms",
                )
                for s in ("model", "bio")
            },
            "escaped_model": float(m.escaped_model.fillna(False).astype(bool).mean()),
            "escaped_bio": float(m.escaped_bio.fillna(False).astype(bool).mean()),
            "dlm_onset_re_gf_ms_model_median": float(
                (m.dlm_onset_ms_model - m.first_gf_ms_model).median()
            ),
            "dlm_onset_re_gf_ms_bio_median": float(
                (m.dlm_onset_ms_bio - m.first_gf_ms_bio).median()
            ),
        }
    return out


def figures(b: pd.DataFrame, traj: pd.DataFrame, s: dict, fig_dir: Path, r_main: float) -> None:
    fig_dir.mkdir(exist_ok=True)
    r = pd.DataFrame(s["rates"])
    # 1. takeoff and escape probability vs r/v (control)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, col, title in (
        (
            axes[0],
            "p_takeoff",
            "P(takeoff): identical for all variants (every TTMn trial takes off)",
        ),
        (axes[1], "p_escape", f"P(escape), object r = {r_main:g} mm"),
    ):
        for v, colr in (("coupled", BLUE), ("literal", ORANGE), ("coupled_ttmn_only", GREEN)):
            x = r[(r.variant == v) & (r.condition == "control")].sort_values("rv_ms")
            if len(x):
                ax.plot(x.rv_ms, x[col], "o-", color=colr, label=v.replace("_", " "))
        ax.plot(
            list(VR2014),
            list(VR2014.values()),
            "s--",
            color=GREY,
            label="von Reyn 2014 short-mode share",
        )
        ax.set_xscale("log")
        ax.set_xlabel("loom r/v (ms)")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("probability per loom")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "takeoff_escape_vs_rv.png", dpi=130)
    plt.close(fig)
    # 2. takeoff time relative to collision (coupled, control)
    c = b[
        (b.variant == "coupled")
        & (b.condition == "control")
        & b.took_off.fillna(False).astype(bool)
    ]
    if len(c):
        rvs = sorted(c.rv_ms.unique())
        fig, axes = plt.subplots(1, len(rvs), figsize=(3 * len(rvs), 2.8), squeeze=False)
        for ax, rv in zip(axes[0], rvs, strict=True):
            x = c[c.rv_ms == rv].takeoff_re_collision_ms.astype(float)
            ax.hist(x, bins=20, color=BLUE)
            ax.axvline(0, color=RED, lw=1, label="collision")
            ax.axvline(-rv, color="#999999", lw=1, ls="--", label="loom stops")
            ax.set_title(f"r/v {rv:g} (n={len(x)})", fontsize=8)
            ax.set_xlabel("takeoff re collision (ms)")
        axes[0, -1].legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "takeoff_timing.png", dpi=130)
        plt.close(fig)
    # 3. kinematics: coupled vs literal
    k = b[(b.condition == "control") & b.took_off.fillna(False).astype(bool) & ~b.standing_control]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, col, lab in (
        (axes[0], "takeoff_speed_mm_s", "takeoff speed (mm/s)"),
        (axes[1], "launch_angle_deg", "launch angle (deg)"),
        (axes[2], "body_roll_deg", "roll at takeoff (deg)"),
    ):
        for v, colr in (("coupled", BLUE), ("literal", ORANGE), ("coupled_ttmn_only", GREEN)):
            x = k[k.variant == v][col].astype(float).dropna()
            if len(x):
                ax.hist(x, bins=25, histtype="step", lw=1.6, color=colr, label=v.replace("_", " "))
        ax.set_xlabel(lab)
    if s.get("kinematics"):
        axes[0].axvline(
            480, color=GREY, ls="--", lw=1, label="escape takeoff ~480 mm/s (attributed)"
        )
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "kinematics.png", dpi=130)
    plt.close(fig)
    # 4. example trajectories (height vs time re takeoff)
    if len(traj):
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for v, colr in (("coupled", BLUE), ("literal", ORANGE), ("coupled_ttmn_only", GREEN)):
            ids = b[
                (b.variant == v)
                & (b.condition == "control")
                & b.took_off.fillna(False).astype(bool)
            ]
            for _, row in ids.head(15).iterrows():
                t = traj[
                    (traj.variant == v)
                    & (traj.rv_ms == row.rv_ms)
                    & (traj.trial == row.trial)
                    & (traj.condition == row.condition)
                ]
                ax.plot(t.t_ms - row.takeoff_ms, t.com_z, color=colr, lw=0.6, alpha=0.6)
            ax.plot([], [], color=colr, label=v.replace("_", " "))
        ax.axhline(
            r_main + 1.15, color=RED, ls=":", lw=1, label=f"top of object path (r = {r_main:g} mm)"
        )
        ax.set_xlim(-10, 100)
        ax.set_xlabel("time re takeoff (ms)")
        ax.set_ylabel("centre-of-mass height (mm)")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "trajectories.png", dpi=130)
        plt.close(fig)


def _fmt(x, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:.{nd}f}"


def report_md(s: dict, man: dict) -> str:
    L = [
        f"# M4 open-loop report: {Path(man['run_dir']).name}",
        "",
        f"M3 spikes `{man['m3_run']}`; body FlyGym {man.get('flygym', '2.1.1')}; object radius "
        f"{man['object']['r_mm']} mm (sensitivity {man['object']['r_mm_sensitivity']}). "
        f"{man['n_simulated']} trials simulated in {man['wall_seconds']} s on {man['workers']} "
        f"workers; git `{man['git_hash'][:7]}`{' (dirty)' if man['git_dirty'] else ''}"
        f"{', smoke' if man['smoke'] else ''}.",
        "",
        "## Takeoff and escape vs loom speed (all trials, incl. no-spike trials)",
        "",
        "| variant | condition | r/v | n | P(takeoff) [95% CI] | P(escape) | escape r 2.5 / 10 mm | "
        "takeoff re collision (median ms) | takeoffs before collision |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in s["rates"]:
        L.append(
            f"| {r['variant']} | {r['condition']} | {r['rv_ms']:g} | {r['n']} | "
            f"{r['p_takeoff']:.2f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}] | {r['p_escape']:.2f} | "
            f"{_fmt(r.get('p_escape_r2.5'))} / {_fmt(r.get('p_escape_r10'))} | "
            f"{_fmt(r['takeoff_re_collision_ms_median'], 0)} | "
            f"{_fmt(r['frac_takeoff_before_collision'])} |"
        )
    L += [
        "",
        "![rates](figures/takeoff_escape_vs_rv.png)",
        "",
        "![timing](figures/takeoff_timing.png)",
        "",
        "## Kinematics at takeoff (control, median [p25, p75])",
        "",
        "| variant | takeoffs | TTM → liftoff (ms) | speed (mm/s) | launch (deg) | pitch (deg) | "
        "|roll| (deg) | max height (mm) | tumbling (deg/ms) | relanded |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in s["kinematics"]:

        def q(c, nd=1, k=k):
            v = k[c]
            return f"{v['median']:.{nd}f} [{v['p25']:.{nd}f}, {v['p75']:.{nd}f}]"

        L.append(
            f"| {k['variant']} | {k['n_takeoffs']} | {q('ttm_to_liftoff_ms', 2)} | "
            f"{q('takeoff_speed_mm_s', 0)} | {q('launch_angle_deg', 0)} | {q('body_pitch_deg', 0)} | "
            f"{k['abs_roll_deg_median']:.0f} | {q('max_height_mm')} | "
            f"{q('mean_angular_speed_deg_ms')} | {k['relanded_frac']:.2f} |"
        )
    L += [
        "",
        "![kinematics](figures/kinematics.png)",
        "",
        "![trajectories](figures/trajectories.png)",
        "",
        "## One-sided vs two-sided TTMn (control, simulated trials)",
        "",
        "| variant | TTMn sides | n | P(takeoff) | P(escape) | median |roll| at takeoff |",
        "|---|---|---|---|---|---|",
    ]
    for r in s["by_ttmn_sides"]:
        L.append(
            f"| {r['variant']} | {r['ttmn_sides']} | {r['n']} | {r['p_takeoff']:.2f} | "
            f"{r['p_escape']:.2f} | {_fmt(r['abs_roll_median'], 0)} |"
        )
    st, ck = s["standing_controls"], s["checks"]
    L += [
        "",
        "## Checks",
        "",
        f"- Standing controls: {st['false_takeoffs']} false takeoffs in {st['n']} simulated zero-spike "
        f"trials (max height {_fmt(st['max_height_mm_max'], 4)} mm).",
        f"- Pitch sign: median pitch {_fmt(ck['median_pitch_deg'], 1)}° with the head rising "
        f"{_fmt(ck['median_head_rise_mm'])} mm relative to the abdomen tip; negative pitch = nose up in "
        f"{_fmt(ck['pitch_negative_and_head_up_frac'])} of coupled takeoffs.",
        f"- DLM force frame: whole-fly centre-of-mass vertical speed while airborne with the DLM force on "
        f"varies by a median SD of {_fmt(ck['com_vz_sd_with_dlm_mm_s_median'])} mm/s (constant => the "
        "1 body-weight force is world +z, not rotating with the tumble).",
    ]
    d = s.get("dlm_latency_sensitivity")
    if d:
        L += [
            f"- d_DLM sensitivity ({d['n']} trials): DLM onset re GF {d['dlm_onset_re_gf_ms_model_median']:.2f} ms "
            f"(model) vs {d['dlm_onset_re_gf_ms_bio_median']:.2f} ms (biological 1.25 ms). Speed "
            f"{d['takeoff_speed_mm_s_model_median']:.0f} vs {d['takeoff_speed_mm_s_bio_median']:.0f} mm/s, "
            f"launch {d['launch_angle_deg_model_median']:.0f} vs {d['launch_angle_deg_bio_median']:.0f}°, "
            f"max height {d['max_height_mm_model_median']:.1f} vs {d['max_height_mm_bio_median']:.1f} mm, "
            f"escape {d['escaped_model']:.2f} vs {d['escaped_bio']:.2f}."
        ]
    if man.get("clips"):
        L += ["", "## Renders", ""] + [f"- `{c}`" for c in man["clips"]]
    return "\n".join(L) + "\n"


def build_report(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    man["run_dir"] = str(run_dir)
    b = pd.read_parquet(run_dir / "bodies.parquet")
    traj = pd.read_parquet(run_dir / "trajectories.parquet")
    o = man["object"]
    s = summarise(b, float(o["r_mm"]), [float(x) for x in o["r_mm_sensitivity"]])
    (run_dir / "summary.json").write_text(json.dumps(s, indent=2, default=float), encoding="utf-8")
    figures(b, traj, s, run_dir / "figures", float(o["r_mm"]))
    (run_dir / "report.md").write_text(report_md(s, man), encoding="utf-8")
    print(f"report: {run_dir / 'report.md'}")
    return s
