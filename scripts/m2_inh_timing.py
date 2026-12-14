"""M2 step 4 diagnostic: timing, waveform and size of the synaptic input reaching the GF (v1).

Usage: uv run python scripts/m2_inh_timing.py [trials] [encoder] [config.json]
       defaults 100, analytic. encoder: analytic (m2c as fitted) or nnls (regularised
       deconvolution, 2026-12-14). config.json (optional) overrides the m2c model: keys
       gain_lc4_hz, gain_lplc2_hz, n_ref, n0 (in-degree normalisation, ADR 0005; w_syn then
       stays at Shiu's 0.275 mV), tag, out_dir; background {mu_v_mv, sigma_v_mv} (ADR 0006,
       central interneurons), onset_ms (default 200), baseline_ms (default 200: the window
       before onset used as the tonic baseline). With background, every group's drive is also
       reported above its pre-loom baseline, the GF's baseline shift is logged, and the
       top-17 inhibitory types' loom-evoked rate change is written to inh_recruit<tag>.csv.

Runs the m2c model (inverse-filter encoder, fitted w_syn, calibrated electrical jump) on
subgraph v1 at r/v 10 and 40 ms, with GF spikes blocked so its input stays linear (no
refractory drops, no loops through GF spikes). The GF's synaptic drive g(t) (mV, Shiu's
current-based model: tau_m dv/dt = -(v - v0) + g, dg/dt = -g / tau_syn) is rebuilt from the
recorded presynaptic spikes, split by source group:

  LC4 direct, LPLC2 direct, other excitatory, inhibitory (top-17 visual types),
  inhibitory (all other).

For each group: peak, time of peak and 10%-onset relative to collision, area. For the
inhibition: correlation with and best lag behind the LC4 drive, which tests whether the
inhibition is just a scaled, barely delayed copy of LC4. Output: data/runs/m2c/inh_timing.*
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

from drosophila.connectome.cache import REPO_ROOT  # noqa: E402
from drosophila.experiments.loom import (  # noqa: E402
    Circuit,
    background_targets,
    indegree_norm,
    run_loom,
)
from drosophila.sim.encoder import LoomEncoder  # noqa: E402
from drosophila.sim.lif import Background, LIFParams  # noqa: E402
from drosophila.sim.stimulus import Loom  # noqa: E402

RUN = REPO_ROOT / "data/runs/m2c"
RV_MS = [10, 40]
TAIL_MS = 300


def main() -> int:
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    method = sys.argv[2] if len(sys.argv) > 2 else "analytic"
    tag = "" if method == "analytic" else f"_{method}"
    over = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")) if len(sys.argv) > 3 else {}
    run_dir = REPO_ROOT / over.get("out_dir", "data/runs/m2c")
    run_dir.mkdir(parents=True, exist_ok=True)
    tag = over.get("tag", tag)
    sub = REPO_ROOT / "data/processed/escape_subgraph"
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    cal = json.loads((RUN / "calibration.json").read_text(encoding="utf-8"))["best"]
    kick = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))["electrical_calibration"][
        "chosen_kick_mv"
    ]
    norm = None
    if "n_ref" in over:  # in-degree normalised model, w_syn pinned at Shiu's value
        norm = indegree_norm(over["n_ref"], over["n0"])
        p = LIFParams()
        enc = LoomEncoder(over["gain_lc4_hz"], over["gain_lplc2_hz"], inverse_filter=method)
    else:
        p = LIFParams().with_w_syn(float(cal["w_syn_mv"]))
        enc = LoomEncoder(cal["gain_lc4_hz"], cal["gain_lplc2_hz"], inverse_filter=method)
    circ = Circuit.from_tables(nodes, edges, p, electrical_kick_mv=kick, norm=norm)
    ranked = pd.read_csv(REPO_ROOT / "data/runs/m2_vpn/inhibitory_inputs_ranked.csv", index_col=0)
    major = set(ranked.index[:17])
    onset = float(over.get("onset_ms", 200))
    base_ms = float(over.get("baseline_ms", 200))
    bg = None
    if "background" in over:
        b = over["background"]
        bg = Background(
            tuple(background_targets(circ, nodes)), float(b["mu_v_mv"]), float(b["sigma_v_mv"])
        )
        print(
            f"background: mu_V {bg.mu_v_mv} mV, sigma_V {bg.sigma_v_mv} mV, "
            f"{len(bg.targets)} central interneurons"
        )
    recruit = []

    gf_ids = set(nodes.query("type == 'DNp01'").bodyId)
    to_gf = edges[edges.bodyId_post.isin(gf_ids) & (edges.kind == "chemical")]
    to_gf = to_gf[to_gf.sign != 0]
    scale = 1.0 if norm is None else norm.factor(to_gf.bodyId_post).to_numpy()
    w = (to_gf.weight * to_gf.sign * p.w_syn * scale).groupby(to_gf.bodyId_pre).sum() / len(gf_ids)
    typ = to_gf.drop_duplicates("bodyId_pre").set_index("bodyId_pre").type_pre

    def group(b):
        t, s = typ[b], np.sign(w[b])
        if t == "LC4":
            return "LC4 direct"
        if t == "LPLC2":
            return "LPLC2 direct"
        if s > 0:
            return "other excitatory"
        return "inhibitory: top-17 visual" if t in major else "inhibitory: other"

    groups = [
        "LC4 direct",
        "LPLC2 direct",
        "other excitatory",
        "inhibitory: top-17 visual",
        "inhibitory: other",
    ]
    idx_of = circ.built.index
    pre_idx = np.array([idx_of[int(b)] for b in w.index])
    pre_w = w.to_numpy()
    pre_g = np.array([groups.index(group(b)) for b in w.index])
    lut_w = np.zeros(circ.built.ids.size)
    lut_g = np.full(circ.built.ids.size, -1)
    lut_w[pre_idx], lut_g[pre_idx] = pre_w, pre_g
    print(
        f"model: delay {p.t_delay} ms and tau_syn {p.tau_syn} ms for every chemical synapse; "
        f"tau_m {p.tau_m} ms; w_syn {p.w_syn} mV; GF electrical jump {kick} mV (GF outputs)"
    )
    print("synapses onto one GF (mean of L/R), by group:")
    for k, gname in enumerate(groups):
        sel = pre_g == k
        print(
            f"  {gname:26s} cells {sel.sum():4d}, drive per presyn. spike summed "
            f"{pre_w[sel].sum():8.1f} mV"
        )

    a_s = np.exp(-p.dt / p.tau_syn)
    a_m = np.exp(-p.dt / p.tau_m)
    rows, curves = [], {}
    for i, rv in enumerate(RV_MS):
        loom = Loom(rv_ms=rv, start_deg=10, stop_deg=90, onset_ms=onset)
        dur = loom.onset_ms + loom.expansion_ms + TAIL_MS
        run = run_loom(
            circ,
            loom,
            enc,
            duration_ms=dur,
            n_trials=trials,
            seed=9100 + i,
            block_gf_spikes=True,
            record_gf_vm=True,
            background=bg,
        )
        r = run.result
        n = r.n_steps
        g_in = lut_g[r.neuron]
        keep = g_in >= 0
        step = r.step[keep] + p.delay_steps
        ok = step < n
        x = np.zeros((len(groups), n))
        np.add.at(x, (g_in[keep][ok], step[ok]), lut_w[r.neuron][keep][ok])
        g = lfilter([1.0], [1.0, -a_s], x / trials, axis=1)  # mean g per GF, mV
        v = lfilter([1 - a_m], [1.0, -a_m], g, axis=1)  # each group's share of Vm
        t = np.arange(n) * p.dt - loom.collision_ms
        t_abs = np.arange(n) * p.dt
        bwin = (t_abs >= onset - base_ms) & (t_abs < onset)
        base = g[:, bwin].mean(axis=1)
        vm_mean = run.gf_vm.mean(axis=(1, 2))
        gf_base = float(vm_mean[bwin].mean())
        print(
            f"r/v {rv}: GF baseline (pre-loom mean Vm re rest) {gf_base:+.2f} mV; "
            f"tonic drive by group (mV): " + ", ".join(f"{x:+.3f}" for x in base)
        )
        raw = g.copy()
        g = g - base[:, None]  # drive above the tonic pre-loom baseline
        curves[rv] = (t, g, v, vm_mean - gf_base)
        # loom-evoked recruitment of the top-17 inhibitory types: rate during the expansion
        # minus the pre-loom rate
        lwin_steps = (onset / p.dt, (onset + loom.expansion_ms) / p.dt)
        bwin_steps = ((onset - base_ms) / p.dt, onset / p.dt)
        for tname in sorted(major):
            cells = np.array(circ.idx(tname))
            sel = np.isin(r.neuron, cells)
            st = r.step[sel]
            n_l = np.sum((st >= lwin_steps[0]) & (st < lwin_steps[1]))
            n_b = np.sum((st >= bwin_steps[0]) & (st < bwin_steps[1]))
            rate_l = n_l / trials / len(cells) / (loom.expansion_ms / 1000)
            rate_b = n_b / trials / len(cells) / (base_ms / 1000)
            recruit.append(
                {
                    "rv_ms": rv,
                    "type": tname,
                    "baseline_hz": rate_b,
                    "loom_hz": rate_l,
                    "delta_hz": rate_l - rate_b,
                }
            )
        # How often do the presynaptic cells of each group fire?
        cnt = np.bincount(r.neuron, minlength=lut_g.size) / trials
        for k, gname in enumerate(groups):
            cells = pre_idx[pre_g == k]
            print(
                f"r/v {rv}: {gname:26s} spikes per cell per trial {cnt[cells].mean():6.3f}; "
                f"cells firing at least once per 10 trials {np.mean(cnt[cells] >= 0.1):.2f}"
            )
        exc = g[:3].sum(0)
        inh = g[3:].sum(0)
        win = (t > -loom.expansion_ms - rv - 50) & (t < 200)
        for k, gname in enumerate(groups + ["all excitatory", "all inhibitory"]):
            y = g[k] if k < len(groups) else (exc if k == len(groups) else inh)
            ya = np.abs(y)
            pk = int(np.argmax(ya * win))
            on = int(np.argmax((ya >= 0.1 * ya[pk]) & win))
            rows.append(
                {
                    "rv_ms": rv,
                    "group": gname,
                    "peak_mV": float(y[pk]),
                    "t_peak_rel_coll_ms": float(t[pk]),
                    "t_onset10_rel_coll_ms": float(t[on]),
                    "area_mV_ms": float(y[win].sum() * p.dt),
                    "tonic_baseline_mV": float(
                        (
                            raw[k]
                            if k < len(groups)
                            else (raw[:3].sum(0) if k == len(groups) else raw[3:].sum(0))
                        )[bwin].mean()
                    ),
                }
            )
        rows.append({"rv_ms": rv, "group": "GF baseline shift", "peak_mV": gf_base})
        # Is inhibition a scaled, lagged copy of LC4? Best lag by cross-correlation.
        a, b = g[0][win], -inh[win]
        lags = np.arange(0, round(60 / p.dt))
        cc = [np.corrcoef(a[: a.size - L], b[L:])[0, 1] for L in lags]
        best = int(np.nanargmax(cc))
        ratio = float(-inh[win].sum() / exc[win].sum())
        rows.append(
            {
                "rv_ms": rv,
                "group": "inh vs LC4",
                "peak_mV": np.nan,
                "t_peak_rel_coll_ms": np.nan,
                "t_onset10_rel_coll_ms": np.nan,
                "area_mV_ms": np.nan,
                "corr_at_0": float(cc[0]),
                "best_lag_ms": float(lags[best] * p.dt),
                "corr_best": float(cc[best]),
                "inh_over_exc_area": ratio,
            }
        )
        # check: rebuilt voltage vs recorded voltage (both GF spikes blocked)
        vm = vm_mean
        err = float(np.max(np.abs(v.sum(0) - vm)))
        print(
            f"r/v {rv}: expansion {loom.expansion_ms:.0f} ms; rebuilt vs recorded Vm, max "
            f"abs diff {err:.2f} mV (electrical/Poisson terms are not in the rebuild)"
        )
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))
    df.to_csv(run_dir / f"inh_timing{tag}.csv", index=False)
    rc = pd.DataFrame(recruit)
    rc.to_csv(run_dir / f"inh_recruit{tag}.csv", index=False)
    print(
        rc.pivot_table(index="type", columns="rv_ms", values=["baseline_hz", "loom_hz", "delta_hz"])
        .round(2)
        .to_string()
    )

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex="col")
    colors = ["#2a6fdb", "#5aa9e6", "#9bc53d", "#d1495b", "#edae49"]
    for c, rv in enumerate(RV_MS):
        t, g, v, vm = curves[rv]
        sel = (t > -(Loom(rv_ms=rv).expansion_ms + rv) - 60) & (t < 150)
        for k, gname in enumerate(groups):
            axes[0, c].plot(t[sel], g[k][sel], color=colors[k], lw=1.5, label=gname)
        axes[0, c].plot(t[sel], g.sum(0)[sel], color="#333333", lw=1.5, ls="--", label="net")
        axes[1, c].plot(t[sel], vm[sel], color="#333333", lw=1.5, label="recorded Vm re baseline")
        axes[1, c].plot(t[sel], v[:3].sum(0)[sel], color="#2a6fdb", lw=1.2, label="exc share")
        axes[1, c].plot(t[sel], v[3:].sum(0)[sel], color="#d1495b", lw=1.2, label="inh share")
        axes[0, c].set_title(f"r/v = {rv} ms")
        axes[1, c].set_xlabel("time relative to collision (ms)")
        for ax in axes[:, c]:
            ax.axvline(-rv, color="#999999", lw=0.8)  # loom reaches 90 deg (stops)
            ax.axhline(0, color="#cccccc", lw=0.6)
    axes[0, 0].set_ylabel("synaptic drive g (mV)")
    axes[1, 0].set_ylabel("GF Vm re rest (mV)")
    axes[0, 1].legend(fontsize=7, frameon=False)
    axes[1, 1].legend(fontsize=7, frameon=False)
    fig.suptitle(
        "GF synaptic input by source, v1 model, GF spikes blocked "
        f"(mean of {trials} trials; grey line = loom stops at 90°)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(run_dir / f"inh_timing{tag}.png", dpi=130)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
