"""M2 baseline: calibrate the PSI -> DLMn synapse as one fixed weight per connection (ADR 0008).

Usage: uv run python scripts/m2_psi_dlmn_calibrate.py configs/m2_psi_dlmn.yaml

Under in-degree normalisation PSI -> DLMn is too weak to fire the DLMn (0.05-0.23 mV per PSI
spike), although PSI follows every GF spike. In the fly the GF -> PSI -> DLMn route follows 1:1
(Tanouye & Wyman 1980). Like the electrical jumps, this connection is calibrated: each chemical
PSI -> DLMn connection gets the same weight W (mV, sign kept), whatever its synapse count. For each
W on a grid (looms at the configured r/v, GF readout of ADR 0007): the fraction of each PSI
spike's DLMn targets that spike within the follow window, DLMn spikes per target per PSI spike,
GF -> DLMn latency, and DLMn spikes not explained by a PSI spike. The smallest W reaching the
target follow rate (with at most max_spikes_per_target DLMn spikes per
PSI spike) is chosen and checked at rest (no loom; GF noise on) and with the GF silenced.
Also re-checks GF -> TTMn and GF -> PSI following. Output: <output_dir>/calibration.csv, chosen.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.loom import Circuit, gf_readout, indegree_norm, run_loom
from drosophila.sim.encoder import LoomEncoder
from drosophila.sim.lif import LIFParams
from drosophila.sim.stimulus import Loom


def follow_stats(r, pre_idx, targets_of, window):
    """For each spike of a pre cell: fraction of its targets spiking within `window` ms after it,
    spikes per target in that window, and latency to the first target spike."""
    t = r.step * r.dt
    fr, cnt, lat = [], [], []
    for k in np.nonzero(np.isin(r.neuron, pre_idx))[0]:
        tg = targets_of[int(r.neuron[k])]
        m = (r.trial == r.trial[k]) & (t > t[k]) & (t <= t[k] + window)
        hits = [np.sum(m & (r.neuron == c)) for c in tg]
        fr.append(np.mean([h > 0 for h in hits]))
        cnt.append(np.mean(hits))
        tm = t[m & np.isin(r.neuron, tg)]
        if len(tm):
            lat.append(tm.min() - t[k])
    return fr, cnt, lat


def main() -> int:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = REPO_ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    sub = REPO_ROOT / cfg["subgraph_dir"]
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    p = LIFParams()
    norm = indegree_norm(cfg["norm"]["n_ref"], cfg["norm"]["n0"])
    enc = LoomEncoder(
        float(cfg["gains_hz"]["lc4"]), float(cfg["gains_hz"]["lplc2"]), inverse_filter="nnls"
    )
    win = float(cfg["follow_window_ms"])

    def build(w_mv):
        fixed = {("PSI", t): float(w_mv) for t in cfg["dlmn_types"]} if w_mv else None
        return Circuit.from_tables(
            nodes,
            edges,
            p,
            electrical_kick_mv=float(cfg["electrical_kick_mv"]),
            norm=norm,
            fixed_chemical_mv=fixed,
        )

    def targets(circ, pre_type, post_types, kind="chemical"):
        e = edges[
            (edges.type_pre == pre_type) & edges.type_post.isin(post_types) & (edges.kind == kind)
        ]
        ix = circ.built.index
        out_ = {}
        for _, r in e.iterrows():
            out_.setdefault(ix[int(r.bodyId_pre)], []).append(ix[int(r.bodyId_post)])
        return out_

    def loom_runs(circ, silence=()):
        th, bg = gf_readout(circ, cfg["gf_readout"]["dv_th_mv"], cfg["gf_readout"]["sigma_mv"])
        runs = []
        for i, rv in enumerate(cfg["rv_ms"]):
            lm = Loom(rv_ms=rv, start_deg=10, stop_deg=90, onset_ms=float(cfg["onset_ms"]))
            runs.append(
                run_loom(
                    circ,
                    lm,
                    enc,
                    duration_ms=cfg["onset_ms"] + lm.expansion_ms + cfg["tail_ms"],
                    n_trials=cfg["trials"],
                    seed=41000 + i,
                    background=bg,
                    v_th_mv=th,
                    silence_types=silence,
                ).result
            )
        return runs

    rows = []
    for w_mv in cfg["weight_grid_mv"]:
        circ = build(w_mv)
        psi, dlm = circ.idx("PSI"), circ.idx(*cfg["dlmn_types"])
        tg = targets(circ, "PSI", cfg["dlmn_types"])
        fr, cnt, lat, n_psi, unexplained, n_dlm = [], [], [], 0, 0, 0
        for r in loom_runs(circ):
            a, b, c = follow_stats(r, psi, tg, win)
            fr += a
            cnt += b
            lat += c
            n_psi += int(np.isin(r.neuron, psi).sum())
            t = r.step * r.dt
            d = np.nonzero(np.isin(r.neuron, dlm))[0]
            ps = np.nonzero(np.isin(r.neuron, psi))[0]
            n_dlm += len(d)
            for k in d:
                prior = ps[(r.trial[ps] == r.trial[k]) & (t[ps] < t[k]) & (t[ps] >= t[k] - win)]
                unexplained += int(len(prior) == 0)
        rows.append(
            {
                "w_mv": w_mv,
                "psi_spikes": n_psi,
                "follow_mean": float(np.mean(fr)) if fr else np.nan,
                "all_targets_follow": float(np.mean(np.array(fr) == 1.0)) if fr else np.nan,
                "dlmn_spikes_per_target_per_psi_spike": float(np.mean(cnt)) if cnt else np.nan,
                "latency_psi_to_dlmn_ms": float(np.median(lat)) if lat else np.nan,
                "dlmn_spikes": n_dlm,
                "dlmn_spikes_unexplained": unexplained,
            }
        )
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "calibration.csv", index=False)
    ok = df[
        (df.all_targets_follow >= cfg["target_follow"])
        & (df.dlmn_spikes_per_target_per_psi_spike <= cfg["max_spikes_per_target"] + 1e-9)
    ]
    chosen = float(ok.w_mv.min()) if len(ok) else None
    res = {"chosen_w_mv": chosen, "grid": rows}
    if chosen is not None:
        circ = build(chosen)
        gf, psi = circ.idx("DNp01"), circ.idx("PSI")
        ttmn, dlm = circ.idx("TTMn"), circ.idx(*cfg["dlmn_types"])
        tg_tt = targets(circ, "DNp01", ["TTMn"], kind="electrical")  # same-side pairs
        tg_psi = targets(circ, "DNp01", ["PSI"], kind="electrical")
        lat_gf_dlm, f_tt, f_psi = [], [], []
        for r in loom_runs(circ):
            f_tt += follow_stats(r, gf, tg_tt, 0.5)[0]
            f_psi += follow_stats(r, gf, tg_psi, 0.5)[0]
            t = r.step * r.dt
            for k in np.nonzero(np.isin(r.neuron, gf))[0]:
                m = (
                    (r.trial == r.trial[k])
                    & (t > t[k])
                    & (t <= t[k] + win)
                    & np.isin(r.neuron, dlm)
                )
                if m.any():
                    lat_gf_dlm.append(t[m].min() - t[k])
        th, bg = gf_readout(circ, cfg["gf_readout"]["dv_th_mv"], cfg["gf_readout"]["sigma_mv"])
        steps = round(cfg["rest"]["duration_ms"] / p.dt)
        rest, _ = circ.built.net.run(
            steps, n_trials=cfg["rest"]["trials"], seed=42000, background=bg, v_th_mv=th
        )
        sil = loom_runs(circ, silence=("DNp01",))
        res.update(
            {
                "gf_to_dlmn_latency_ms_median": float(np.median(lat_gf_dlm))
                if lat_gf_dlm
                else None,
                "gf_to_dlmn_latency_ms_range": [
                    float(np.min(lat_gf_dlm)),
                    float(np.max(lat_gf_dlm)),
                ]
                if lat_gf_dlm
                else None,
                "ttmn_follow_same_side": float(np.mean(f_tt)),
                "psi_follow_same_side": float(np.mean(f_psi)),
                "rest": {
                    "trials": cfg["rest"]["trials"],
                    "duration_ms": cfg["rest"]["duration_ms"],
                    "gf_spikes": int(np.isin(rest.neuron, gf).sum()),
                    "psi_spikes": int(np.isin(rest.neuron, psi).sum()),
                    "dlmn_spikes": int(np.isin(rest.neuron, dlm).sum()),
                    "ttmn_spikes": int(np.isin(rest.neuron, ttmn).sum()),
                },
                "gf_silenced": {
                    "dlmn_spikes": int(sum(np.isin(r.neuron, dlm).sum() for r in sil)),
                    "ttmn_spikes": int(sum(np.isin(r.neuron, ttmn).sum() for r in sil)),
                    "psi_spikes": int(sum(np.isin(r.neuron, psi).sum() for r in sil)),
                },
            }
        )
    (out / "chosen.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in res.items() if k != "grid"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
