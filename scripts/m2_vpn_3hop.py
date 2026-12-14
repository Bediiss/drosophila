"""M2: 1-, 2- and 3-hop paths from loom/size VPNs into every inhibitory input of the GF.

Usage: uv run python scripts/m2_vpn_3hop.py   (bulk files; a few minutes)

No simulation. F[a, b] = synapses a -> b / N_in,full(b) (the fraction of b's total input that
comes from a; N_in,full = body-stats post, ADR 0005). For a VPN population V and a target cell
I (an inhibitory input of the GF in v1), the k-hop drive is the sum over paths of the product of
F along the path:
  1 hop: F[V, I];  2 hops: F[V, X] F[X, I];  3 hops: F[V, X] F[X, Y] F[Y, I]
with intermediates X, Y any annotated neuron. Signs: VPNs are cholinergic (+); an intermediate's
sign is from its transmitter (ACh +, GABA/Glu/His -, else 0). A path's sign is the product of
the signs of the cells *before* I. + means the path excites I, i.e. inhibits the GF; - means it
disinhibits the GF (net excitation). Paths through a sign-0 cell are reported separately.

Outputs (data/runs/m2_vpn/): hop_drive_by_target_type.csv, hop_routes_named.csv, and a printed
summary: per VPN type, drive into all GF inhibitory inputs by hop and sign; per named target
type; the top last-intermediate (Y) and first-intermediate (X) types for the named targets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from drosophila.connectome.bulk import NEUROTRANSMITTERS, RAW_DIR, WEIGHTS, read_bodies, read_edges
from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.loom import INDEGREE_TABLE

VPNS = ["LPLC2", "LC6", "LC16", "LPLC1", "LC12", "LC17", "LC4"]
NAMED = ["CL038", "CL367", "SAD073", "PVLP010", "GNG300"]
SIGN = {"acetylcholine": 1, "gaba": -1, "glutamate": -1, "histamine": -1}


def main() -> int:
    out = REPO_ROOT / "data/runs/m2_vpn"
    nodes = pd.read_parquet(REPO_ROOT / "data/processed/escape_subgraph/nodes.parquet")
    edges = pd.read_parquet(REPO_ROOT / "data/processed/escape_subgraph/edges.parquet")
    deg = pd.read_parquet(REPO_ROOT / INDEGREE_TABLE).set_index("bodyId")
    gf = set(nodes.query("type == 'DNp01'").bodyId)
    inh = edges[edges.bodyId_post.isin(gf) & (edges.sign == -1) & (edges.kind == "chemical")]
    targets = np.array(sorted(set(inh.bodyId_pre)))
    ttype = nodes.set_index("bodyId").type.reindex(targets).fillna("(untyped)").to_numpy()
    vpn_cells = deg[deg.type.isin(VPNS)]
    print(f"GF inhibitory inputs in v1: {len(targets)} cells; VPN cells: {len(vpn_cells)}")

    # edges into the targets, into their inputs (Y), and out of the VPNs
    e_i = read_edges(RAW_DIR / WEIGHTS, post=set(targets))
    e_i = e_i[e_i.bodyId_pre.isin(deg.index)]
    ys = np.array(sorted(set(e_i.bodyId_pre)))
    e_y = read_edges(RAW_DIR / WEIGHTS, post=set(ys))
    e_y = e_y[e_y.bodyId_pre.isin(deg.index)]
    e_v = read_edges(RAW_DIR / WEIGHTS, pre=set(vpn_cells.index))
    e_v = e_v[e_v.bodyId_post.isin(deg.index)]
    allids = np.array(
        sorted(
            set(e_i.bodyId_pre)
            | set(e_y.bodyId_pre)
            | set(e_v.bodyId_post)
            | set(targets)
            | set(ys)
            | set(vpn_cells.index)
        )
    )
    ix = pd.Series(np.arange(len(allids)), index=allids)
    n = len(allids)
    print(f"cells in the 3-hop neighbourhood: {n}; edges {len(e_i)}, {len(e_y)}, {len(e_v)}")

    nt = read_bodies(RAW_DIR / NEUROTRANSMITTERS, allids, "body").drop_duplicates("body")
    nt = nt.set_index("body").consensus_nt.reindex(allids)
    sign = nt.map(SIGN).fillna(0).to_numpy()
    nin = deg.in_full.reindex(allids).to_numpy(dtype=float)

    def mat(e):
        f = e.weight.to_numpy() / nin[ix[e.bodyId_post].to_numpy()]
        return sp.csr_matrix(
            (f, (ix[e.bodyId_pre].to_numpy(), ix[e.bodyId_post].to_numpy())), shape=(n, n)
        )

    full = pd.concat([e_i, e_y, e_v]).drop_duplicates(["bodyId_pre", "bodyId_post"])
    f_abs = mat(full)  # all edges we have, fraction of the post's input
    d_sign = sp.diags(sign)  # sign of the presynaptic cell
    d_def = sp.diags((sign != 0).astype(float))
    s_mat = d_sign @ f_abs  # signed
    a_mat = d_def @ f_abs  # sign-defined only
    t_idx = ix[targets].to_numpy()

    rows = []
    for v in VPNS:
        vi = ix[vpn_cells[vpn_cells.type == v].index].to_numpy()
        r0 = sp.csr_matrix((np.ones(len(vi)), (np.zeros(len(vi)), vi)), shape=(1, n))
        # hop k: r0 @ M^(k) restricted to targets. VPN sign is +, so start with f_abs row.
        h_abs, h_s, h_a = r0 @ f_abs, r0 @ f_abs, r0 @ f_abs
        for hop in (1, 2, 3):
            if hop > 1:
                h_abs, h_s, h_a = h_abs @ f_abs, h_s @ s_mat, h_a @ a_mat
            tot = np.asarray(h_abs[:, t_idx].todense()).ravel()
            sgn = np.asarray(h_s[:, t_idx].todense()).ravel()
            dfd = np.asarray(h_a[:, t_idx].todense()).ravel()
            if hop == 1:
                sgn, dfd = tot, tot  # direct: VPN (+) onto I
            for k, t in enumerate(targets):
                rows.append(
                    {
                        "vpn": v,
                        "hop": hop,
                        "target": int(t),
                        "target_type": ttype[k],
                        "excites_I": (dfd[k] + sgn[k]) / 2,
                        "disinhibits_GF": (dfd[k] - sgn[k]) / 2,
                        "sign0": tot[k] - dfd[k],
                    }
                )
    df = pd.DataFrame(rows)
    # weight targets by their synapses onto the GF, for a GF-relevant total
    w_gf = inh.groupby("bodyId_pre").weight.sum()
    df["syn_onto_gf"] = df.target.map(w_gf)
    by_type = df.groupby(["vpn", "hop", "target_type"])[
        ["excites_I", "disinhibits_GF", "sign0"]
    ].mean()
    by_type.to_csv(out / "hop_drive_by_target_type.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    g = (
        df.assign(exc_w=df.excites_I * df.syn_onto_gf, dis_w=df.disinhibits_GF * df.syn_onto_gf)
        .groupby(["vpn", "hop"])[["exc_w", "dis_w"]]
        .sum()
        / w_gf.sum()
    )
    g.columns = ["excites_GF_inhibition (GF-synapse-weighted mean fraction)", "disinhibition"]
    print(
        "\nDrive from each VPN into all GF inhibitory inputs, mean input fraction weighted by "
        "each input's synapses onto the GF:"
    )
    print(g.unstack("hop").round(4).to_string())

    named = by_type.reset_index()
    named = named[named.target_type.isin(NAMED)]
    piv = named.pivot_table(
        index=["target_type", "vpn"], columns="hop", values=["excites_I", "disinhibits_GF"]
    )
    print("\nNamed targets: mean input fraction from each VPN type, by hop:")
    print(piv.round(4).to_string())
    named.to_csv(out / "hop_routes_named.csv", index=False)

    # Which intermediates carry the 2- and 3-hop drive into the named targets?
    nt_idx = ix[targets[np.isin(ttype, NAMED)]].to_numpy()
    tt = ttype[np.isin(ttype, NAMED)]
    alltype = deg.type.reindex(allids).fillna("(untyped)").to_numpy()
    for v in ("LPLC2", "LC6", "LC4", "LC12"):
        vi = ix[vpn_cells[vpn_cells.type == v].index].to_numpy()
        r0 = np.asarray(f_abs[vi].sum(axis=0)).ravel()  # VPN -> X fractions
        into = f_abs[:, nt_idx]  # Y -> named target
        # 3 hops: (VPN -> X -> Y) per Y, times Y -> target; credit to Y
        vy = np.asarray((sp.csr_matrix(r0) @ f_abs).todense()).ravel()  # VPN -> X -> Y
        for t in NAMED:
            cols = into[:, tt == t]
            y_contrib = vy * np.asarray(cols.sum(axis=1)).ravel() / max((tt == t).sum(), 1)
            x_contrib = (
                r0 * np.asarray((f_abs @ cols).sum(axis=1)).ravel() / max((tt == t).sum(), 1)
            )
            ys_top = pd.Series(y_contrib).groupby(alltype).sum().sort_values(ascending=False)
            xs_top = pd.Series(x_contrib).groupby(alltype).sum().sort_values(ascending=False)
            print(
                f"\n{v} -> {t}, 3-hop total {y_contrib.sum():.4f}: last intermediate (Y) top "
                f"{[(a, round(b, 4)) for a, b in ys_top.head(4).items()]}; first (X) top "
                f"{[(a, round(b, 4)) for a, b in xs_top.head(4).items()]}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
