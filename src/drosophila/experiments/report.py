"""M3 report: metrics, figures and report.md from a saved suite run folder (no simulation).

build_report(run_dir) reads manifest.json, trials/spikes/vm parquet and the frozen baseline's
subgraph (for GF/PSI/DLMn pairings), and writes summary.json, figures/*.png and report.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2, norm  # noqa: E402

from drosophila.connectome.cache import REPO_ROOT  # noqa: E402
from drosophila.experiments.metrics import binomial_ci95, size_threshold_fit  # noqa: E402
from drosophila.sim.encoder import vonreyn2017_gf_vm  # noqa: E402
from drosophila.sim.stimulus import Loom  # noqa: E402

BLUE, GREY, RED, ORANGE, GREEN = "#2a6fdb", "#333333", "#d1495b", "#edae49", "#3d9970"


def _yerr(d):
    """Error-bar lengths from CI bounds, clipped at 0 (rounding can put P a hair outside)."""
    return [(d.p_gf - d.ci_lo).clip(lower=0), (d.ci_hi - d.p_gf).clip(lower=0)]


def _slope(rvs, ps):
    return float(np.polyfit(np.log10(rvs), 100 * np.asarray(ps), 1)[0])


def _e1(trials, vm, a, rng):
    c = trials[(trials.experiment == "E1_control")]
    vr = {float(k): v for k, v in a["von_reyn_2014_short_mode"].items()}
    ref = a["m2_frozen_reference"]
    peaks = {}
    pk = vm[vm.experiment == "E1_peak"]
    for rv, d in pk.groupby("rv_ms"):
        v = (d.vm_gf_r_mv + d.vm_gf_l_mv) / 2
        peaks[rv] = float(d.t_rel_collision_ms.iloc[int(np.argmax(v.to_numpy()))])
    pw = a["peak_window_ms"]
    rows = []
    for rv, d in c.groupby("rv_ms"):
        n, p = len(d), float(d.responded.mean())
        lo, hi = binomial_ci95(p, n)
        rel = (d.first_gf_spike_ms - d.collision_ms).dropna()
        stop = -rv
        win = pw["slow"] if rv >= pw["slow_from_rv_ms"] else pw["fast"]
        total = float((d.duration_ms - d.loom_onset_ms).iloc[0])
        row = {
            "rv_ms": rv,
            "n": n,
            "p_gf": p,
            "ci_lo": lo,
            "ci_hi": hi,
            "von_reyn_2014": vr.get(rv),
            "false_alarm_share": float(d.false_alarm.mean()),
            "first_spike_median_re_coll_ms": float(rel.median()) if len(rel) else None,
            "frac_first_before_stop": float((rel < stop).mean()) if len(rel) else None,
            "noise_free_peak_re_coll_ms": peaks.get(rv),
            "peak_window_ms": win,
            "frac_first_within_peak_window": float((abs(rel - peaks[rv]) <= win).mean())
            if len(rel) and rv in peaks
            else None,
            "uniform_expectation": min(2 * win, total) / total,
            "max_spikes_per_gf": int(d.max_spikes_per_gf.max()),
            "frac_responding_with_double": float((d[d.responded].max_spikes_per_gf > 1).mean())
            if d.responded.any()
            else 0.0,
        }
        # config keys become strings after the manifest's JSON round trip
        ref_p = {float(k): v for k, v in (ref or {}).get("p_gf", {}).items()}
        ref_ci = {float(k): v for k, v in (ref or {}).get("ci95", {}).items()}
        f = ref_p.get(float(rv))
        if f is not None:
            flo, fhi = ref_ci[float(rv)]
            row["m2_frozen_p"] = f
            row["m2_frozen_ci"] = [flo, fhi]
            # two-proportion z test against the frozen run (owner rule, 2026-12-15)
            n_ref = int((ref or {}).get("n_trials", 300))
            pool = (p * n + f * n_ref) / (n + n_ref)
            se = np.sqrt(pool * (1 - pool) * (1 / n + 1 / n_ref))
            z = (p - f) / se if se > 0 else 0.0
            row["m2_z"] = float(z)
            row["m2_p_value"] = float(2 * norm.sf(abs(z)))
        rows.append(row)
    rvs = [r["rv_ms"] for r in rows]
    ps = [r["p_gf"] for r in rows]
    boot = []
    groups = [c[c.rv_ms == rv].responded.to_numpy() for rv in rvs]
    for _ in range(int(a["bootstrap"]["reps"])):
        boot.append(_slope(rvs, [rng.choice(g, len(g)).mean() for g in groups]))
    tv = np.array([vr[rv] for rv in rvs])
    pv = np.array(ps)
    fast = np.isin(rvs, [8.0, 14.0])
    out = {
        "per_rv": rows,
        "slope_pct_per_decade": _slope(rvs, ps),
        "slope_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "slope_target": _slope(rvs, tv),
        "rmse_vs_von_reyn": float(np.sqrt(np.mean((pv - tv) ** 2))),
        "rmse_without_8_14": float(np.sqrt(np.mean((pv[~fast] - tv[~fast]) ** 2))),
    }
    resp = c[c.responded]
    try:
        f = size_threshold_fit(
            resp.rv_ms.to_numpy(), (resp.first_gf_spike_ms - resp.collision_ms).to_numpy()
        )
        out["size_threshold"] = {
            "threshold_deg": f.threshold_deg,
            "delay_ms": f.delay_ms,
            "r2": f.r2,
            "n": f.n,
        }
    except ValueError:
        out["size_threshold"] = None
    tested = [r for r in rows if "m2_z" in r]
    if tested:
        k = len(tested)
        for r in tested:
            r["m2_p_bonferroni"] = min(1.0, r["m2_p_value"] * k)
        chi2_stat = float(sum(r["m2_z"] ** 2 for r in tested))
        chi2_p = float(chi2.sf(chi2_stat, k))
        flag = chi2_p < 0.05 or any(r["m2_p_bonferroni"] < 0.01 for r in tested)
        out["m2_agreement"] = {
            "rule": "flag if overall chi2 (sum of z^2, df = speeds) p < 0.05 or any speed's "
            "Bonferroni-corrected two-proportion p < 0.01",
            "chi2": chi2_stat,
            "df": k,
            "chi2_p": chi2_p,
            "flag": bool(flag),
        }
    else:
        out["m2_agreement"] = None
    return out, peaks


def _e2(vm, trials, cfg, a):
    d2 = vm[vm.experiment == "E2_voltage"]
    rows, traces = [], {}
    onset = float(cfg["onset_ms"])
    lo_w, hi_w = a["post_stop_window_ms"]
    for rv, d in d2.groupby("rv_ms"):
        lm = Loom(rv_ms=rv, start_deg=10, stop_deg=90, onset_ms=onset)
        t = d.t_ms.to_numpy()
        ours = ((d.vm_gf_r_mv + d.vm_gf_l_mv) / 2).to_numpy()
        ref = vonreyn2017_gf_vm(lm, t, float(np.median(np.diff(t))))["vm"]
        stop = lm.collision_ms - rv
        win = t >= onset
        post = (t >= stop + lo_w) & (t < stop + hi_w)
        rows.append(
            {
                "rv_ms": rv,
                "rmse_mv": float(np.sqrt(np.mean((ours[win] - ref[win]) ** 2))),
                "peak_mv": float(ours.max()),
                "peak_ref_mv": float(ref.max()),
                "peak_t_re_coll_ms": float(t[np.argmax(ours)] - lm.collision_ms),
                "peak_t_ref_re_coll_ms": float(t[np.argmax(ref)] - lm.collision_ms),
                "post_stop_mean_mv": float(ours[post].mean()),
                "post_stop_ref_mv": float(ref[post].mean()),
            }
        )
        traces[rv] = (t - lm.collision_ms, ours, ref, -rv)
    return {"per_rv": rows, "post_stop_window_ms": [lo_w, hi_w]}, traces


def _e3(trials):
    rows = []
    for (cond, rv), d in trials[trials.experiment.isin(["E1_control", "E3_silencing"])].groupby(
        ["condition", "rv_ms"]
    ):
        p = float(d.responded.mean())
        lo, hi = binomial_ci95(p, len(d))
        rows.append(
            {
                "condition": cond,
                "rv_ms": rv,
                "n": len(d),
                "p_gf": p,
                "ci_lo": lo,
                "ci_hi": hi,
                "ttmn_per_trial": float(d.n_ttmn.mean()),
                "psi_per_trial": float(d.n_psi.mean()),
                "dlmn_per_trial": float(d.n_dlmn.mean()),
            }
        )
    return {"rows": rows}


def _e4(spikes, trials, edges, fw):
    s = spikes[(spikes.experiment == "E1_control")]
    elec = edges[edges.kind == "electrical"]
    pair = {
        k: dict(zip(e.bodyId_pre, e.bodyId_post, strict=False))
        for k, e in (
            ("TTMn", elec[elec.type_post == "TTMn"]),
            ("PSI", elec[elec.type_post == "PSI"]),
        )
    }
    chem = edges[
        (edges.kind == "chemical")
        & (edges.type_pre == "PSI")
        & edges.type_post.isin(["DLMn a, b", "DLMn c-f"])
    ]
    dl_targets = chem.groupby("bodyId_pre").bodyId_post.apply(list).to_dict()
    res, lat = {}, {"TTMn": [], "PSI": [], "DLMn": []}
    key = ["condition", "rv_ms", "trial"]
    by_trial = {k: g for k, g in s.groupby(key)}
    gf_sp = s[s.cell_type == "GF"]
    hit = {"TTMn": 0, "PSI": 0}
    for _, r in gf_sp.iterrows():
        g = by_trial[(r.condition, r.rv_ms, r.trial)]
        for typ in ("TTMn", "PSI"):
            tgt = pair[typ].get(r.body_id)
            m = g[(g.body_id == tgt) & (g.t_ms >= r.t_ms) & (g.t_ms <= r.t_ms + fw[typ])]
            if len(m):
                hit[typ] += 1
                lat[typ].append(float(m.t_ms.min() - r.t_ms))
        psi = pair["PSI"].get(r.body_id)
        tg = dl_targets.get(psi, [])
        m = g[g.body_id.isin(tg) & (g.t_ms > r.t_ms) & (g.t_ms <= r.t_ms + fw["DLMn"])]
        if len(m):
            lat["DLMn"].append(float(m.t_ms.min() - r.t_ms))
    psi_sp = s[s.cell_type == "PSI"]
    dl_follow = []
    for _, r in psi_sp.iterrows():
        g = by_trial[(r.condition, r.rv_ms, r.trial)]
        tg = dl_targets.get(r.body_id, [])
        m = g[g.body_id.isin(tg) & (g.t_ms > r.t_ms) & (g.t_ms <= r.t_ms + fw["DLMn"])]
        dl_follow.append(m.body_id.nunique() / max(len(tg), 1))
    n_gf = len(gf_sp)
    res["gf_spikes"] = n_gf
    res["ttmn_follow"] = hit["TTMn"] / n_gf if n_gf else None
    res["psi_follow"] = hit["PSI"] / n_gf if n_gf else None
    res["dlmn_follow_per_psi_spike"] = float(np.mean(dl_follow)) if dl_follow else None
    for typ in lat:
        res[f"latency_gf_to_{typ.lower()}_ms_median"] = (
            float(np.median(lat[typ])) if lat[typ] else None
        )
    rest = spikes[spikes.experiment == "E4_rest"]
    rt = trials[trials.experiment == "E4_rest"]
    res["rest"] = {
        "trials": int(len(rt)),
        "duration_ms": float(rt.duration_ms.iloc[0]) if len(rt) else None,
        **{
            f"{t.lower()}_spikes": int((rest.cell_type == t).sum())
            for t in ("GF", "TTMn", "PSI", "DLMn")
        },
    }
    sil = spikes[(spikes.experiment == "E3_silencing") & (spikes.condition == "silence_GF")]
    res["gf_silenced_outputs"] = {
        f"{t.lower()}_spikes": int((sil.cell_type == t).sum()) for t in ("TTMn", "PSI", "DLMn")
    }
    return res, lat


def _figures(fig_dir, e1, peaks, traces, e3, lat, trials):
    fig_dir.mkdir(exist_ok=True)
    # 1. P(GF) vs r/v
    fig, ax = plt.subplots(figsize=(5, 3.4))
    r = pd.DataFrame(e1["per_rv"])
    ax.errorbar(
        r.rv_ms,
        r.p_gf,
        yerr=_yerr(r),
        fmt="o-",
        color=BLUE,
        capsize=3,
        label="model (95% CI)",
    )
    ax.plot(r.rv_ms, r.von_reyn_2014, "s--", color=GREY, label="von Reyn 2014 Fig. 1f")
    ax.set_xscale("log")
    ax.set_xlabel("loom r/v (ms)")
    ax.set_ylabel("P(GF spike)")
    ax.set_title(
        f"GF response vs loom speed (slope {e1['slope_pct_per_decade']:.1f} %/decade; "
        f"target {e1['slope_target']:.1f})",
        fontsize=8,
    )
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "p_gf_vs_rv.png", dpi=130)
    plt.close(fig)
    # 2. Vm traces
    if traces:
        fig, axes = plt.subplots(1, len(traces), figsize=(3.3 * len(traces), 3), squeeze=False)
        for ax, (rv, (t, ours, ref, stop)) in zip(axes[0], traces.items(), strict=True):
            sel = (t > -Loom(rv_ms=rv).expansion_ms - rv - 50) & (t < 200)
            ax.plot(t[sel], ref[sel], color=GREY, lw=1.4, label="von Reyn 2017 model")
            ax.plot(t[sel], ours[sel], color=BLUE, lw=1.4, label="model (trial mean)")
            ax.axvspan(
                stop + 50,
                stop + 150,
                color=ORANGE,
                alpha=0.15,
                label="post-stop window (parked limitation)",
            )
            ax.axvline(stop, color="#999999", lw=0.8, ls="--")
            ax.set_title(f"r/v {rv:g} ms", fontsize=9)
            ax.set_xlabel("time re collision (ms)")
        axes[0, 0].set_ylabel("GF Vm re rest (mV)")
        axes[0, -1].legend(fontsize=6, frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(fig_dir / "vm_traces.png", dpi=130)
        plt.close(fig)
    # 3. silencing
    fig, ax = plt.subplots(figsize=(5, 3.4))
    d = pd.DataFrame(e3["rows"])
    for cond, col in (
        ("control", BLUE),
        ("silence_LC4", RED),
        ("silence_LPLC2", ORANGE),
        ("silence_GF", GREEN),
    ):
        x = d[d.condition == cond]
        if len(x):
            ax.errorbar(
                x.rv_ms,
                x.p_gf,
                yerr=_yerr(x),
                fmt="o-",
                color=col,
                capsize=2,
                label=cond.replace("_", " "),
            )
    ax.set_xscale("log")
    ax.set_xlabel("loom r/v (ms)")
    ax.set_ylabel("P(GF spike)")
    ax.set_title("Silencing (silence GF removes outputs, not GF spikes)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "silencing.png", dpi=130)
    plt.close(fig)
    # 4. first-spike histograms
    c = trials[(trials.experiment == "E1_control") & trials.responded]
    rvs = sorted(c.rv_ms.unique())
    if rvs:
        fig, axes = plt.subplots(1, len(rvs), figsize=(3 * len(rvs), 2.8), squeeze=False)
        for ax, rv in zip(axes[0], rvs, strict=True):
            rel = c[c.rv_ms == rv].first_gf_spike_ms - c[c.rv_ms == rv].collision_ms
            ax.hist(rel, bins=25, color=BLUE)
            if rv in peaks:
                ax.axvline(peaks[rv], color=GREY, lw=1.2, label="noise-free Vm peak")
            ax.axvline(-rv, color="#999999", lw=1, ls="--", label="loom stops (90°)")
            ax.set_title(f"r/v {rv:g} ms (n={len(rel)})", fontsize=8)
            ax.set_xlabel("first GF spike re collision (ms)")
        axes[0, 0].set_ylabel("trials")
        axes[0, -1].legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "first_spike_hist.png", dpi=130)
        plt.close(fig)
    # 5. motor latencies
    fig, ax = plt.subplots(figsize=(5, 3))
    for typ, col, ls in (("TTMn", BLUE, "-"), ("PSI", ORANGE, "--"), ("DLMn", GREEN, "-")):
        if lat[typ]:
            ax.hist(
                lat[typ],
                bins=np.arange(0, 5.01, 0.1),
                color=col,
                histtype="step",
                linewidth=1.8,
                linestyle=ls,
                label=f"GF -> {typ} (median {np.median(lat[typ]):.1f} ms)",
            )
    ax.set_xlabel("latency after the GF spike (ms)")
    ax.set_ylabel("GF spikes")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "motor_latency.png", dpi=130)
    plt.close(fig)


def _agreement_line(ag):
    if not ag:
        return "no frozen reference."
    verdict = "**FLAGGED: differs from frozen M2**" if ag["flag"] else "agrees (not flagged)"
    return (
        f"{verdict}. Overall χ² {ag['chi2']:.2f}, {ag['df']} df, p {ag['chi2_p']:.2f}; rule: "
        "flag if χ² p < 0.05 or any speed's Bonferroni-corrected p < 0.01."
    )


def _fmt(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _report_md(m, man):
    e1, e2, e3, e4 = m["E1"], m["E2"], m["E3"], m["E4"]
    L = [
        f"# M3 report: {Path(man['run_dir']).name}",
        "",
        f"Frozen M2 baseline (`{man['baseline_config_path']}`), dataset {man['dataset']}, git "
        f"`{man['git_hash'][:7]}`{' (dirty)' if man['git_dirty'] else ''}"
        f"{', **smoke preset**' if man['smoke'] else ''}. {man['n_jobs']} jobs, "
        f"{man['simulated_trial_seconds']} simulated trial-seconds, {man['wall_seconds']} s on "
        f"{man['workers']} workers × {man['threads_per_worker']} threads.",
        "",
        "## E1: GF response vs loom speed (control)",
        "",
        "| r/v (ms) | n | P(GF) [95% CI] | von Reyn 2014 | M2 frozen | first spikes before stop | "
        "within peak window (uniform) | max spikes per GF | false alarms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in e1["per_rv"]:
        fz = (
            f"{r['m2_frozen_p']:.2f} (z {r['m2_z']:+.2f}, p {r['m2_p_value']:.2f}, "
            f"Bonferroni {r['m2_p_bonferroni']:.2f})"
            if "m2_frozen_p" in r
            else "–"
        )
        L.append(
            f"| {r['rv_ms']:g} | {r['n']} | {r['p_gf']:.2f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]"
            f" | {_fmt(r['von_reyn_2014'])} | {fz} | {_fmt(r['frac_first_before_stop'])} | "
            f"{_fmt(r['frac_first_within_peak_window'])} ({r['uniform_expectation']:.2f}) | "
            f"{r['max_spikes_per_gf']} | {r['false_alarm_share']:.3f} |"
        )
    st = e1["size_threshold"]
    L += [
        "",
        f"- **Speed trend:** {e1['slope_pct_per_decade']:.1f} %/decade, 95% CI "
        f"[{e1['slope_ci95'][0]:.1f}, {e1['slope_ci95'][1]:.1f}] (von Reyn 2014: "
        f"{e1['slope_target']:.1f}).",
        f"- **RMSE vs von Reyn 2014:** {e1['rmse_vs_von_reyn']:.3f} "
        f"({e1['rmse_without_8_14']:.3f} without r/v 8 and 14).",
        "- **Size threshold** (first spikes): "
        + (
            f"{st['threshold_deg']:.0f}°, delay {st['delay_ms']:.0f} ms, R² {st['r2']:.2f}, "
            f"n {st['n']} (von Reyn 2014: about 40°)."
            if st
            else "not enough responses."
        ),
        "- **Agreement with the frozen M2 numbers:** " + _agreement_line(e1["m2_agreement"]),
        "",
        "![P(GF)](figures/p_gf_vs_rv.png)",
        "",
        "![first spikes](figures/first_spike_hist.png)",
        "",
        "## E2: GF voltage vs von Reyn 2017 (GF spikes blocked)",
        "",
        "| r/v (ms) | RMSE (mV) | peak, model / vR (mV) | peak time re collision, model / vR "
        "(ms) | post-stop 50–150 ms, model / vR (mV) |",
        "|---|---|---|---|---|",
    ]
    for r in e2["per_rv"]:
        L.append(
            f"| {r['rv_ms']:g} | {r['rmse_mv']:.2f} | {r['peak_mv']:.2f} / {r['peak_ref_mv']:.2f}"
            f" | {r['peak_t_re_coll_ms']:.0f} / {r['peak_t_ref_re_coll_ms']:.0f} | "
            f"{r['post_stop_mean_mv']:+.2f} / {r['post_stop_ref_mv']:+.2f} |"
        )
    L += [
        "",
        "The post-stop window is a **parked limitation**: the model has no sustained "
        'size-dependent inhibition (STATUS, "M2 frozen baseline").',
        "",
        "![Vm](figures/vm_traces.png)",
        "",
        "## E3: silencing",
        "",
        "| condition | "
        + " | ".join(f"r/v {rv:g}" for rv in sorted({r["rv_ms"] for r in e3["rows"]}))
        + " |",
    ]
    rvs = sorted({r["rv_ms"] for r in e3["rows"]})
    L.append("|---|" + "---|" * len(rvs))
    d = pd.DataFrame(e3["rows"])
    for cond in ("control", "silence_LC4", "silence_LPLC2", "silence_GF"):
        x = d[d.condition == cond].set_index("rv_ms")
        if len(x):
            L.append(
                f"| {cond} | "
                + " | ".join(f"{x.loc[rv, 'p_gf']:.2f}" if rv in x.index else "–" for rv in rvs)
                + " |"
            )
    L += [
        "",
        f"With the GF silenced: {e4['gf_silenced_outputs']} (outputs must be 0).",
        "",
        "![silencing](figures/silencing.png)",
        "",
        "## E4: motor outputs",
        "",
        f"- GF spikes analysed (E1 control): {e4['gf_spikes']}.",
        f"- TTMn follow {_fmt(e4['ttmn_follow'])}, PSI follow {_fmt(e4['psi_follow'])} (same side, "
        f"electrical); DLMn follow per PSI spike {_fmt(e4['dlmn_follow_per_psi_spike'])}.",
        "- Median latency after the GF spike: TTMn "
        f"{_fmt(e4['latency_gf_to_ttmn_ms_median'], 1)} ms, "
        f"PSI {_fmt(e4['latency_gf_to_psi_ms_median'], 1)} ms, DLMn "
        f"{_fmt(e4['latency_gf_to_dlmn_ms_median'], 1)} ms (fly GF → DLM about 1.25 ms; "
        "uniform-delay floor, G7).",
        f"- At rest: {e4['rest']}.",
        "",
        "![latency](figures/motor_latency.png)",
        "",
        "## Parked limitations (not M3 work)",
        "",
        "1. r/v 8 vs 14: von Reyn's drop isn't produced; GF peak voltage is flat there in his "
        "model too (likely the GF-independent long-mode race).",
        "2. GF voltage shape: no sustained post-stop hyperpolarisation; slow-loom peaks late.",
        "3. Timing floor from the uniform 1.8 ms delay and τ_syn/τ_m kinetics.",
        "4. About 0.3× real time per fly.",
    ]
    return "\n".join(L) + "\n"


def build_report(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    man["run_dir"] = str(run_dir)
    cfg = man["config"]
    a = cfg["analysis"]
    trials = pd.read_parquet(run_dir / "trials.parquet")
    spikes = pd.read_parquet(run_dir / "spikes.parquet")
    vm = pd.read_parquet(run_dir / "vm.parquet")
    edges = pd.read_parquet(REPO_ROOT / man["baseline_config"]["subgraph_dir"] / "edges.parquet")
    rng = np.random.default_rng(int(a["bootstrap"]["seed"]))
    e1, peaks = _e1(trials, vm, a, rng)
    e2, traces = _e2(vm, trials, cfg, a) if len(vm) else ({"per_rv": []}, {})
    e3 = _e3(trials)
    e4, lat = _e4(spikes, trials, edges, a["follow_window_ms"])
    m = {"E1": e1, "E2": e2, "E3": e3, "E4": e4}
    (run_dir / "summary.json").write_text(json.dumps(m, indent=2, default=float), encoding="utf-8")
    _figures(run_dir / "figures", e1, peaks, traces, e3, lat, trials)
    (run_dir / "report.md").write_text(_report_md(m, man), encoding="utf-8")
    print(f"report: {run_dir / 'report.md'}")
    return m
