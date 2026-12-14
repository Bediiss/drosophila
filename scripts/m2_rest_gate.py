"""M2 background input, step B: resting-stability gate over (mu_V, sigma_V). ADR 0006.

Usage: uv run python scripts/m2_rest_gate.py configs/m2_rest_gate.yaml

No stimulus. For each setting: resting rates of the background cells (median, P90, P99, max;
top-17 inhibitory types and the rest), the same with all chemical connections removed (to see
recurrent amplification), first- vs second-half population rate (runaway check), GF spikes and
GF membrane potential relative to rest, motor/efferent and LC rates. Applies the owner's gate,
picks a setting (prefer sigma_V >= 1.5 mV, median closest to 2 Hz), then runs that setting with
mu scaled by each cell's missing-input fraction (relative to the median) for comparison.
Output: <output_dir>/rest_gate.csv, chosen.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.loom import Circuit, background_targets, indegree_norm
from drosophila.sim.lif import Background, LIFParams


def rest_run(circ, bg, cfg, seed, rec):
    p = circ.params
    settle = round(cfg["settle_ms"] / p.dt)
    n_steps = settle + round(cfg["measure_ms"] / p.dt)
    res, v = circ.built.net.run(
        n_steps, n_trials=cfg["trials"], seed=seed, background=bg, record_v=rec
    )
    keep = res.step >= settle
    half = settle + (n_steps - settle) // 2
    cnt = np.bincount(res.neuron[keep], minlength=circ.types.size) / cfg["trials"]
    rate = cnt / (cfg["measure_ms"] / 1000)
    first = np.sum(keep & (res.step < half))
    second = np.sum(res.step >= half)
    return res, rate, first, second, v.numpy()[settle:] - p.v_0


def main() -> int:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = REPO_ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    sub = REPO_ROOT / cfg["subgraph_dir"]
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    p = LIFParams()
    norm = indegree_norm(cfg["norm"]["n_ref"], cfg["norm"]["n0"])
    kick = float(cfg["electrical_kick_mv"])
    circ = Circuit.from_tables(nodes, edges, p, electrical_kick_mv=kick, norm=norm)
    open_loop = Circuit.from_tables(nodes, edges.iloc[0:0], p, norm=norm)  # no connections
    assert np.array_equal(open_loop.built.ids, circ.built.ids)
    bgt = background_targets(circ, nodes)
    major = list(
        pd.read_csv(REPO_ROOT / "data/runs/m2_vpn/inhibitory_inputs_ranked.csv", index_col=0).index[
            :17
        ]
    )
    top = np.array([i for i in bgt if circ.types[i] in major])
    rest = np.array([i for i in bgt if circ.types[i] not in major])
    gf = circ.idx("DNp01")
    sc = nodes.set_index("bodyId").superclass.reindex(circ.built.ids)
    motor = np.nonzero(sc.isin(["vnc_motor", "vnc_efferent"]).to_numpy())[0]
    lc = np.array(circ.idx("LC4", "LPLC2"))
    g = cfg["gate"]

    def evaluate(bg, seed, label):
        res, rate, first, second, vgf = rest_run(circ, bg, cfg, seed, gf)
        _, rate_ol, *_ = rest_run(open_loop, bg, cfg, seed, gf)
        b = rate[bgt]
        row = {
            "setting": label,
            "mu_v_mv": bg.mu_v_mv,
            "sigma_v_mv": bg.sigma_v_mv,
            "median_hz": np.median(b),
            "p90_hz": np.quantile(b, 0.9),
            "p99_hz": np.quantile(b, 0.99),
            "max_hz": b.max(),
            "top17_median_hz": np.median(rate[top]),
            "rest_median_hz": np.median(rate[rest]),
            "open_loop_median_hz": np.median(rate_ol[bgt]),
            "open_loop_p99_hz": np.quantile(rate_ol[bgt], 0.99),
            "half_ratio": second / max(first, 1) - 1,
            "gf_spikes": int(np.isin(res.neuron, gf).sum()),
            "gf_shift_mv": float(vgf.mean()),
            "gf_sd_mv": float(vgf.std()),
            "motor_max_hz": float(rate[motor].max()),
            "lc_max_hz": float(rate[lc].max()),
        }
        row["pass"] = bool(
            g["median_rate_hz"][0] <= row["median_hz"] <= g["median_rate_hz"][1]
            and row["p99_hz"] < g["p99_rate_hz_max"]
            and abs(row["half_ratio"]) <= g["half_ratio_max"]
            and row["gf_spikes"] <= g["gf_spikes_max"]
            and g["gf_shift_mv"][0] <= row["gf_shift_mv"] <= g["gf_shift_mv"][1]
        )
        return row

    rows = []
    for i, mu in enumerate(cfg["mu_v_mv"]):
        for j, sd in enumerate(cfg["sigma_v_mv"]):
            bg = Background(tuple(bgt), float(mu), float(sd))
            rows.append(evaluate(bg, 100 + 10 * i + j, "grid"))
            r = rows[-1]
            print(
                f"mu {mu} sigma {sd}: median {r['median_hz']:.2f} Hz, p99 {r['p99_hz']:.1f}, "
                f"GF spikes {r['gf_spikes']}, GF shift {r['gf_shift_mv']:+.2f} mV, "
                f"pass {r['pass']}",
                flush=True,
            )
    df = pd.DataFrame(rows)

    ok = df[df["pass"]]
    chosen = None
    if len(ok):
        c = cfg["choose"]
        pref = ok[ok.sigma_v_mv >= c["prefer_sigma_min_mv"]]
        pool = pref if len(pref) else ok
        k = (pool.median_hz - c["target_median_hz"]).abs().sort_values().index[0]
        chosen = df.loc[k]
        # sensitivity: mu scaled by missing-input fraction (relative to the median)
        miss = pd.read_csv(
            REPO_ROOT / "data/runs/m2_gate/interneuron_drive_missing_ei.csv", index_col=0
        ).missing_pct
        m = miss.reindex(circ.built.ids[bgt]).fillna(miss.median()).to_numpy()
        scale = tuple(float(x) for x in m / np.median(m))
        bg = Background(tuple(bgt), float(chosen.mu_v_mv), float(chosen.sigma_v_mv), mu_scale=scale)
        df = pd.concat([df, pd.DataFrame([evaluate(bg, 999, "chosen, mu x missing frac")])])
        (out / "chosen.json").write_text(
            json.dumps(
                {
                    "mu_v_mv": float(chosen.mu_v_mv),
                    "sigma_v_mv": float(chosen.sigma_v_mv),
                    "n_background_cells": len(bgt),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    df.to_csv(out / "rest_gate.csv", index=False)
    pd.set_option("display.width", 300)
    print(df.round(2).to_string(index=False))
    print("chosen:", None if chosen is None else (chosen.mu_v_mv, chosen.sigma_v_mv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
