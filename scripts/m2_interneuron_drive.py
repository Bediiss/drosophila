"""M2 input scaling, diagnostic before the background-input plan (no model changes).

Usage: uv run python scripts/m2_interneuron_drive.py [trials]   (default 20)

Model: as the step 3 gate's main variant (configs/m2_gate.yaml): in-degree normalised weights
(N_ref 730, N0 311), w_syn 0.275 mV, NNLS encoder, GF spikes blocked.

1. Loom-evoked depolarisation of the top-17 inhibitory types: peak of the trial-mean membrane
   potential above rest, per cell, at gains 20 and 40 Hz and r/v 10 and 40 ms, against the
   threshold gap (v_th - v_rest).
2. Inhibition ceiling at the GF: synapses of each top-17 type onto the GF, against LC4 + LPLC2;
   and the extra spikes per interneuron (and rate during the expansion) needed for a 30% or
   50% inhibitory share of the GF's synaptic drive at gain 20 Hz. Linear: each spike adds
   w x tau_syn to the drive's area.
3. Missing input, excitatory vs inhibitory: for every v1 cell, full-CNS input (bulk weights,
   all presynaptic bodies) minus the input v1 models (chemical edges among v1 nodes), split
   by the presynaptic transmitter (consensus, else the body's own prediction): E = ACh;
   I = GABA + Glu + His (assumptions C1-C4; Glu reported separately); other = modulatory,
   unclear or no prediction.
Output: data/runs/m2_gate/interneuron_drive*.csv
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from drosophila.connectome.bulk import NEUROTRANSMITTERS, RAW_DIR, WEIGHTS, read_bodies, read_edges
from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.loom import Circuit, indegree_norm
from drosophila.sim.encoder import LoomEncoder
from drosophila.sim.lif import LIFParams
from drosophila.sim.stimulus import Loom

OUT = REPO_ROOT / "data/runs/m2_gate"
N_REF, N0 = 730, 311
TAIL_MS = 300
EXC_AREA_G20 = {10: 236.27, 40: 550.62}  # mV ms, GF excitatory drive at gain 20 (timing run)
TOP17_DRIVE_PER_SPIKE = 23.9  # mV summed over the 48 top-17 cells per GF (timing run)


def run_with_v(circ, loom, enc, trials, seed, record):
    p = circ.params
    n_steps = round((loom.onset_ms + loom.expansion_ms + TAIL_MS) / p.dt)
    t = np.arange(n_steps) * p.dt
    rates = enc.rates(loom, t, p.dt)
    lc4, lplc2 = circ.idx("LC4"), circ.idx("LPLC2")
    per = np.concatenate(
        [
            np.repeat(rates["LC4"][:, None], len(lc4), 1),
            np.repeat(rates["LPLC2"][:, None], len(lplc2), 1),
        ],
        axis=1,
    )
    _, rec = circ.built.net.run(
        n_steps,
        n_trials=trials,
        seed=seed,
        poisson_targets=lc4 + lplc2,
        poisson_rate_hz=per,
        no_spike=circ.idx("DNp01"),
        record_v=record,
    )
    return rec.numpy() - p.v_0  # (steps, trials, cells)


def main() -> int:
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    sub = REPO_ROOT / "data/processed/escape_subgraph"
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    ranked = pd.read_csv(REPO_ROOT / "data/runs/m2_vpn/inhibitory_inputs_ranked.csv", index_col=0)
    major = list(ranked.index[:17])
    p = LIFParams()
    norm = indegree_norm(N_REF, N0)
    circ = Circuit.from_tables(nodes, edges, p, electrical_kick_mv=8.0, norm=norm)
    pd.set_option("display.width", 250)

    # ---- 1. depolarisation ------------------------------------------------------------
    inh = circ.idx(*major)
    types = circ.types[inh]
    rows = []
    for g in (20.0, 40.0):
        enc = LoomEncoder(g, g, inverse_filter="nnls")
        for i, rv in enumerate((10, 40)):
            loom = Loom(rv_ms=rv, start_deg=10, stop_deg=90, onset_ms=200)
            v = run_with_v(circ, loom, enc, trials, 9500 + i, inh)
            peak_mean = v.mean(axis=1).max(axis=0)  # peak of trial-mean dV per cell
            peak_trial = v.max(axis=0).mean(axis=0)  # mean of per-trial peaks per cell
            for k, c in enumerate(inh):
                rows.append(
                    {
                        "gain_hz": g,
                        "rv_ms": rv,
                        "type": types[k],
                        "cell": int(c),
                        "dV_peak_mean_mV": peak_mean[k],
                        "dV_peak_per_trial_mV": peak_trial[k],
                    }
                )
    dv = pd.DataFrame(rows)
    dv.to_csv(OUT / "interneuron_drive_dv.csv", index=False)
    tab = dv.pivot_table(
        index="type", columns=["gain_hz", "rv_ms"], values="dV_peak_mean_mV", aggfunc="max"
    )
    print(
        f"1. Peak loom-evoked dV above rest (trial mean, max over cells of the type), mV. "
        f"Threshold gap v_th - v_rest = {p.v_th - p.v_0:.1f} mV"
    )
    print(tab.reindex(major).round(2).to_string())

    # ---- 2. inhibition ceiling ------------------------------------------------------------
    gf_ids = set(nodes.query("type == 'DNp01'").bodyId)
    chem = edges[(edges.kind == "chemical") & edges.bodyId_post.isin(gf_ids)]
    syn = chem.groupby("type_pre").weight.sum()
    cells = nodes[nodes.type.isin(major)].groupby("type").size()
    ceil = pd.DataFrame({"syn_onto_GF": syn.reindex(major), "cells": cells.reindex(major)})
    lc = int(syn.get("LC4", 0) + syn.get("LPLC2", 0))
    print(
        f"\n2. Synapses onto the GF (both GFs): top-17 total {int(ceil.syn_onto_GF.sum())}, "
        f"LC4 {int(syn.get('LC4', 0))} + LPLC2 {int(syn.get('LPLC2', 0))} = {lc}"
    )
    print(ceil.sort_values("syn_onto_GF", ascending=False).to_string())
    print(
        "   Needed for an inhibitory share s of the GF's drive at gain 20 Hz, if all 48 top-17 "
        "cells add the same spikes (linear):"
    )
    for rv, e in EXC_AREA_G20.items():
        exp_s = Loom(rv_ms=rv).expansion_ms / 1000
        for s in (0.3, 0.5):
            k = s * e / (TOP17_DRIVE_PER_SPIKE * p.tau_syn)
            print(
                f"   r/v {rv}: s = {s:.0%}: {k:.2f} extra spikes per cell per loom "
                f"= +{k / exp_s:.1f} Hz over the {exp_s * 1000:.0f} ms expansion"
            )

    # ---- 3. missing input E/I -----------------------------------------------------------
    v1 = set(nodes.bodyId)
    full = read_edges(RAW_DIR / WEIGHTS, post=v1)
    nt = read_bodies(RAW_DIR / NEUROTRANSMITTERS, set(full.bodyId_pre), "body")
    nt = nt.drop_duplicates("body").set_index("body")
    lab = nt.consensus_nt.where(
        nt.consensus_nt.notna() & (nt.consensus_nt != "unclear"), nt.predicted_nt
    )
    full["nt"] = full.bodyId_pre.map(lab).fillna("none")
    full["in_v1"] = full.bodyId_pre.isin(v1)
    # v1 models only chemical edges >= 5 synapses among its nodes (ADR 0002)
    modelled = edges[edges.kind == "chemical"][["bodyId_pre", "bodyId_post"]].assign(m=True)
    full = full.merge(modelled, on=["bodyId_pre", "bodyId_post"], how="left")
    miss = full[full.m.isna()]
    cls = {"acetylcholine": "E", "gaba": "I_gaba", "glutamate": "I_glu", "histamine": "I_his"}
    miss = miss.assign(c=miss.nt.map(cls).fillna("other"))
    m = miss.pivot_table(
        index="bodyId_post", columns="c", values="weight", aggfunc="sum", fill_value=0
    )
    for c in ("E", "I_gaba", "I_glu", "I_his", "other"):
        if c not in m:
            m[c] = 0
    m["I"] = m.I_gaba + m.I_glu + m.I_his
    tot = full.groupby("bodyId_post").weight.sum()
    m["missing_pct"] = 100 * m[["E", "I", "other"]].sum(axis=1) / tot.reindex(m.index)
    frac = m[["E", "I", "I_glu", "other"]].div(m[["E", "I", "other"]].sum(axis=1), axis=0)
    frac.columns = ["E_frac", "I_frac", "Glu_frac", "other_frac"]
    m = m.join(frac)
    m["E_minus_I"] = m.E_frac - m.I_frac
    m["type"] = m.index.map(nodes.set_index("bodyId").type)
    m.to_csv(OUT / "interneuron_drive_missing_ei.csv")

    def grp(t):
        if t == "DNp01":
            return "GF"
        if t in major:
            return "top-17"
        if t in ("LC4", "LPLC2"):
            return "LC4/LPLC2"
        return "rest of v1"

    m["group"] = m.type.map(grp)
    print("\n3. Missing input (full-CNS minus modelled), fractions of the missing synapses")
    print("   per top-17 type (cell-weighted mean):")
    print(
        m[m.group == "top-17"]
        .groupby("type")[["missing_pct", "E_frac", "I_frac", "Glu_frac", "other_frac"]]
        .mean()
        .reindex(major)
        .round(2)
        .to_string()
    )
    g = m.groupby("group")
    summ = pd.DataFrame(
        {
            "cells": g.size(),
            "missing_pct_median": g.missing_pct.median(),
            "E_frac_median": g.E_frac.median(),
            "I_frac_median": g.I_frac.median(),
            "Glu_frac_median": g.Glu_frac.median(),
            "other_frac_median": g.other_frac.median(),
            "cells_E_gt_I": g.E_minus_I.apply(lambda x: int((x > 0).sum())),
            "cells_I_gt_E": g.E_minus_I.apply(lambda x: int((x < 0).sum())),
            "E_minus_I_p10": g.E_minus_I.quantile(0.1),
            "E_minus_I_p90": g.E_minus_I.quantile(0.9),
        }
    )
    print("\n   by group:")
    print(summ.round(2).to_string())
    noglu = (m.E_frac - (m.I_frac - m.Glu_frac)) > 0
    print(
        f"\n   if glutamate were excitatory (C3 sensitivity): cells with E > I: "
        f"{int(((m.E_frac + m.Glu_frac) > (m.I_frac - m.Glu_frac)).sum())} of {len(m)} "
        f"(E > GABA+His alone: {int(noglu.sum())})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
