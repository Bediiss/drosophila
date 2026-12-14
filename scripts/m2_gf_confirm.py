"""M2 GF readout, step 3: full-network confirmation of the offline (dV_th, sigma_GF) choice.

Usage: uv run python scripts/m2_gf_confirm.py configs/m2_gf_confirm.yaml

GF spikes allowed; GF threshold and noise from ADR 0007; no interneuron background. Per
perturbation and r/v: P(GF) (either GF, loom onset to 300 ms after the 90 deg stop) with a
Wilson 95% CI, against the offline prediction for control; pre-loom false alarms; first-spike
timing (before/after the stop, and clustering around the noise-free peak time); GF spikes per
responding loom; TTMn following of GF spikes; TTMn/DLMn output. Output: <output_dir>/*.csv,
first_spike_hist.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from drosophila.connectome.cache import REPO_ROOT  # noqa: E402
from drosophila.experiments.loom import Circuit, gf_readout, indegree_norm, run_loom  # noqa: E402
from drosophila.experiments.metrics import binomial_ci95  # noqa: E402
from drosophila.sim.encoder import LoomEncoder  # noqa: E402
from drosophila.sim.lif import LIFParams  # noqa: E402
from drosophila.sim.stimulus import Loom  # noqa: E402


def main() -> int:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = REPO_ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    sub = REPO_ROOT / cfg["subgraph_dir"]
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    p = LIFParams()
    circ = Circuit.from_tables(
        nodes,
        edges,
        p,
        electrical_kick_mv=float(cfg["electrical_kick_mv"]),
        norm=indegree_norm(cfg["norm"]["n_ref"], cfg["norm"]["n0"]),
    )
    th, gf_bg = gf_readout(circ, cfg["gf_readout"]["dv_th_mv"], cfg["gf_readout"]["sigma_mv"])
    enc = LoomEncoder(
        float(cfg["gains_hz"]["lc4"]), float(cfg["gains_hz"]["lplc2"]), inverse_filter="nnls"
    )
    gf = np.array(circ.idx("DNp01"))
    ttmn = np.array(circ.idx("TTMn"))
    dlmn = np.array(circ.idx("DLMn a, b", "DLMn c-f"))
    sw = pd.read_csv(REPO_ROOT / cfg["offline_sweep_csv"])
    sel = sw[
        np.isclose(sw.sigma_gf_mv, cfg["gf_readout"]["sigma_mv"])
        & np.isclose(sw.dv_th_mv, cfg["gf_readout"]["dv_th_mv"])
    ].iloc[0]
    peaks = pd.read_csv(REPO_ROOT / cfg["record_summary_csv"])
    peaks = peaks[peaks.variant == "no_background"].set_index("rv_ms").peak_t_re_coll_ms
    onset, fw = float(cfg["onset_ms"]), float(cfg["follow_window_ms"])
    rows, first_spikes = [], {}
    for pi, pert in enumerate(cfg["perturbations"]):
        for ri, rv in enumerate(cfg["rv_ms"]):
            lm = Loom(rv_ms=rv, start_deg=10, stop_deg=90, onset_ms=onset)
            run = run_loom(
                circ,
                lm,
                enc,
                duration_ms=onset + lm.expansion_ms + cfg["tail_ms"],
                n_trials=cfg["trials"],
                seed=31000 + 100 * pi + ri,
                silence_types=tuple(pert["silence_types"]),
                background=gf_bg,
                v_th_mv=th,
            )
            r = run.result
            n = cfg["trials"]
            t_ms = r.step * r.dt
            is_gf = np.isin(r.neuron, gf)
            pre = is_gf & (t_ms < onset)
            post = is_gf & (t_ms >= onset)
            fa = len(np.unique(r.trial[pre])) / n
            resp_trials = np.unique(r.trial[post])
            prob = len(resp_trials) / n
            lo, hi = binomial_ci95(prob, n)
            first = np.array([t_ms[post & (r.trial == tr)].min() for tr in resp_trials])
            rel = first - lm.collision_ms
            stop_rel = -rv
            # spikes per responding loom, per GF that fired
            per_gf = [
                np.sum(post & (r.trial == tr) & (r.neuron == g))
                for tr in resp_trials
                for g in gf
                if np.any(post & (r.trial == tr) & (r.neuron == g))
            ]
            # TTMn following: a TTMn spike within fw ms after each GF spike (same trial)
            gs = np.nonzero(is_gf)[0]
            tt = np.isin(r.neuron, ttmn)
            followed = 0
            for k in gs:
                m = tt & (r.trial == r.trial[k]) & (t_ms >= t_ms[k]) & (t_ms <= t_ms[k] + fw)
                followed += bool(m.any())
            row = {
                "perturbation": pert["name"],
                "rv_ms": rv,
                "p_gf": prob,
                "ci_lo": lo,
                "ci_hi": hi,
                "false_alarm_share_preloom": fa,
                "first_spike_median_re_coll_ms": float(np.median(rel)) if len(rel) else np.nan,
                "frac_first_before_stop": float(np.mean(rel < stop_rel)) if len(rel) else np.nan,
                "frac_first_in_tail": float(np.mean(rel >= stop_rel)) if len(rel) else np.nan,
                "gf_spikes_per_responding_gf_mean": float(np.mean(per_gf)) if per_gf else np.nan,
                "gf_spikes_per_responding_gf_max": int(np.max(per_gf)) if per_gf else 0,
                "frac_responding_gf_over_2_spikes": float(np.mean(np.array(per_gf) > 2))
                if per_gf
                else np.nan,
                "ttmn_follow_rate": followed / len(gs) if len(gs) else np.nan,
                "ttmn_spikes_per_trial": float(np.sum(tt) / n),
                "dlmn_spikes_per_trial": float(np.sum(np.isin(r.neuron, dlmn)) / n),
            }
            if pert["name"] == "control":
                row["offline_p_gf"] = float(sel[f"p_{rv}"])
                pk = float(peaks[rv])
                win = 50.0 if rv < 70 else 100.0
                row["noise_free_peak_re_coll_ms"] = pk
                row["frac_first_within_peak_pm_window"] = (
                    float(np.mean(np.abs(rel - pk) <= win)) if len(rel) else np.nan
                )
                total = lm.expansion_ms + cfg["tail_ms"]
                row["uniform_expectation_same_window"] = min(2 * win, total) / total
                row["peak_window_ms"] = win
                first_spikes[rv] = (rel, pk, stop_rel)
            rows.append(row)
            print(
                f"{pert['name']} r/v {rv}: P {prob:.2f} [{lo:.2f}, {hi:.2f}]"
                + (
                    f" offline {row.get('offline_p_gf', np.nan):.2f}"
                    if "offline_p_gf" in row
                    else ""
                ),
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(out / "confirm.csv", index=False)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    print(df.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, len(first_spikes), figsize=(3.2 * len(first_spikes), 2.8))
    for ax, (rv, (rel, pk, stop)) in zip(axes, first_spikes.items(), strict=True):
        ax.hist(rel, bins=25, color="#2a6fdb")
        ax.axvline(pk, color="#333333", lw=1.2, label="noise-free peak")
        ax.axvline(stop, color="#999999", lw=1.0, ls="--", label="loom stops (90°)")
        ax.set_title(f"r/v {rv} ms (n={len(rel)})", fontsize=9)
        ax.set_xlabel("first GF spike re collision (ms)")
    axes[0].set_ylabel("trials")
    axes[-1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "first_spike_hist.png", dpi=130)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
