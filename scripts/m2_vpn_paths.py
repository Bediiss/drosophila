"""M2 step 1 (data side): visual drive of the GF's inhibitory inputs, path signs, VPN feedback.

Usage: uv run python scripts/m2_vpn_paths.py [n_major]   (default 17; ~5 min, bulk files only)

1. Ranks the GF's inhibitory input types (escape subgraph v1, sign -1) by visual drive:
   synapses onto the GF x fraction of the type's input that is visual, directly (1 hop) or
   through central-brain neurons in proportion to their own visual input (2 hops).
2. For the visual projection neuron (VPN) types feeding the top `n_major` of those types,
   classifies every path VPN -> I and VPN -> X -> I (I = an inhibitory GF input) by the signs
   along it, so disinhibition (VPN -> inhibitory X -> I -> GF, net excitatory) is separate.
3. Measures feedback onto each VPN type from the central brain (subgraph v1 neurons and the
   2-hop intermediates) as a fraction of its total input.

Signs follow configs/escape_subgraph.yaml (ACh +1, GABA/Glu/His -1, rest 0). The PSI override
doesn't matter here. Output: data/runs/m2_vpn/*.csv and a printed summary.
"""

from __future__ import annotations

import sys

import pandas as pd

from drosophila.connectome.bulk import (
    ANNOTATIONS,
    NEUROTRANSMITTERS,
    RAW_DIR,
    WEIGHTS,
    read_bodies,
    read_edges,
)
from drosophila.connectome.cache import REPO_ROOT

VIS = {"visual_projection", "ol_intrinsic", "visual_centrifugal"}
SIGN = {"acetylcholine": 1, "gaba": -1, "glutamate": -1, "histamine": -1}
VPN_TYPES = ["LC12", "LC17", "LC16", "LC18", "LC11", "LC15", "LPLC1", "LLPC1", "LPC1"]
REF_TYPES = ["LC4", "LPLC2", "LC6"]
MIN_SYN = 5
MIN_VIS_FRAC = 0.2  # central-brain intermediates kept if >= 20% of their input is visual


def annotate(ids):
    a = read_bodies(RAW_DIR / ANNOTATIONS, ids, "bodyId")[["bodyId", "type", "superclass"]]
    nt = read_bodies(RAW_DIR / NEUROTRANSMITTERS, ids, "body")[["body", "consensus_nt"]]
    a = a.merge(nt.rename(columns={"body": "bodyId"}), on="bodyId", how="left")
    a["sign"] = a.consensus_nt.map(SIGN).fillna(0).astype(int)
    return a.set_index("bodyId")


def main() -> int:
    n_major = int(sys.argv[1]) if len(sys.argv) > 1 else 17
    out = REPO_ROOT / "data/runs/m2_vpn"
    out.mkdir(parents=True, exist_ok=True)
    sub = REPO_ROOT / "data/processed/escape_subgraph"
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    gf = set(nodes.query("type == 'DNp01'").bodyId)
    inh = edges[edges.bodyId_post.isin(gf) & (edges.sign == -1) & (edges.kind == "chemical")]

    # ---- 1. visual drive of each inhibitory input type --------------------------------
    inh_ids = set(inh.bodyId_pre)
    up = read_edges(RAW_DIR / WEIGHTS, post=inh_ids)
    up2 = read_edges(RAW_DIR / WEIGHTS, post=set(up.bodyId_pre))
    ann = annotate(set(up2.bodyId_pre) | set(up.bodyId_pre) | inh_ids)
    is_vis = ann.superclass.isin(VIS)
    up2["vis"] = up2.bodyId_pre.map(is_vis).fillna(False).astype(bool)
    tot2 = up2.groupby("bodyId_post").weight.sum()
    visfrac = up2[up2.vis].groupby("bodyId_post").weight.sum().reindex(tot2.index, fill_value=0)
    visfrac = visfrac / tot2
    up["vis1"] = up.bodyId_pre.map(is_vis).fillna(False).astype(float)
    up["vis2"] = up.bodyId_pre.map(visfrac).fillna(0) * (1 - up.vis1)
    up["itype"] = up.bodyId_post.map(ann.type)
    g = up.assign(w1=up.weight * up.vis1, w2=up.weight * up.vis2).groupby("itype")
    vis_pct = 100 * (g.w1.sum() + g.w2.sum()) / g.weight.sum()
    rank = inh.groupby("type_pre").weight.sum().rename("syn_onto_gf").to_frame()
    rank["visual_pct"] = vis_pct.reindex(rank.index).fillna(0)
    rank["visual_syn"] = rank.syn_onto_gf * rank.visual_pct / 100
    rank = rank.sort_values("visual_syn", ascending=False)
    rank["cum_pct"] = 100 * rank.visual_syn.cumsum() / rank.visual_syn.sum()
    rank.to_csv(out / "inhibitory_inputs_ranked.csv")
    major = list(rank.index[:n_major])
    print(f"GF inhibitory synapses {inh.weight.sum()}; visual-weighted {rank.visual_syn.sum():.0f}")
    print(f"top {n_major} types carry {rank.cum_pct.iloc[n_major - 1]:.0f}%: {major}")

    # ---- 2. path signs VPN -> (X) -> I ---------------------------------------------------
    inh_major = set(nodes[nodes.type.isin(major)].bodyId)
    e1 = up[up.bodyId_post.isin(inh_major) & (up.weight >= MIN_SYN)][
        ["bodyId_pre", "bodyId_post", "weight"]
    ]
    in_tot = up.groupby("bodyId_post").weight.sum()  # total input of each I
    x_ids = set(e1.bodyId_pre[e1.bodyId_pre.map(ann.superclass) == "cb_intrinsic"])
    x_ids = {x for x in x_ids if visfrac.get(x, 0) >= MIN_VIS_FRAC}
    e2 = up2[up2.bodyId_post.isin(x_ids) & (up2.weight >= MIN_SYN)]
    x_tot = up2.groupby("bodyId_post").weight.sum()
    vpn_all = VPN_TYPES + REF_TYPES
    rows = []
    for _, r in e1.iterrows():  # direct VPN -> I
        t = ann.type.get(r.bodyId_pre)
        if t in vpn_all:
            rows.append({"vpn": t, "path": "VPN->I", "x_sign": None,
                         "eff": r.weight / in_tot[r.bodyId_post]})  # fmt: skip
    e1x = e1[e1.bodyId_pre.isin(x_ids)].rename(columns={"bodyId_pre": "x", "weight": "w_xi"})
    j = e2.rename(columns={"bodyId_post": "x", "weight": "w_vx"}).merge(e1x, on="x")
    j["vpn"] = j.bodyId_pre.map(ann.type)
    j = j[j.vpn.isin(vpn_all)]
    j["x_sign"] = j.x.map(ann.sign)
    # effective drive: fraction of X's input from the VPN x fraction of I's input from X
    j["eff"] = j.w_vx / j.x.map(x_tot) * j.w_xi / j.bodyId_post.map(in_tot)
    paths = pd.concat(
        [
            pd.DataFrame(rows).assign(x_in_v1=True),
            j.assign(path="VPN->X->I", x_in_v1=j.x.isin(nodes.bodyId))[
                ["vpn", "path", "x_sign", "eff", "x_in_v1"]
            ],
        ]
    )
    paths["vpn_sign"] = paths.vpn.map(
        ann.reset_index().drop_duplicates("type").set_index("type").sign
    )

    def label(r):
        s = r.vpn_sign if r.path == "VPN->I" else r.vpn_sign * r.x_sign
        if s == 0:
            return "sign 0 (unclear or modulatory)"
        return "net inhibition of GF" if s > 0 else "disinhibition (net excitation of GF)"

    paths["class"] = paths.apply(label, axis=1)
    paths.to_csv(out / "paths.csv", index=False)
    route = paths.assign(
        route=paths.path.where(
            paths.path == "VPN->I",
            "via X " + paths.x_in_v1.map({True: "in v1", False: "missing from v1"}),
        )
    ).pivot_table(index="vpn", columns="route", values="eff", aggfunc="sum", fill_value=0)
    print("\nEffective drive by route (X = central-brain intermediate):")
    print(route.reindex(vpn_all).fillna(0).round(3).to_string())
    route.to_csv(out / "routes.csv")
    summ = paths.pivot_table(
        index="vpn", columns="class", values="eff", aggfunc="sum", fill_value=0
    )
    summ = summ.reindex(vpn_all).fillna(0)
    summ["total_eff"] = summ.sum(axis=1)

    # ---- 3. feedback onto the VPN types ---------------------------------------------------
    allann = pd.read_feather(RAW_DIR / ANNOTATIONS, columns=["bodyId", "type"])
    vpn_cells = allann[allann.type.isin(vpn_all)]
    vin = read_edges(RAW_DIR / WEIGHTS, post=set(vpn_cells.bodyId))
    vin["vpn"] = vin.bodyId_post.map(vpn_cells.set_index("bodyId").type)
    circuit = set(nodes.bodyId) | x_ids
    fb = vin[vin.bodyId_pre.isin(circuit)].groupby("vpn").weight.sum()
    vtot = vin.groupby("vpn").weight.sum()
    vnt = annotate(set(vpn_cells.bodyId))
    summ["cells"] = vpn_cells.type.value_counts().reindex(summ.index)
    summ["nt"] = vnt.groupby("type").consensus_nt.agg(lambda s: s.value_counts().index[0])
    summ["feedback_syn"] = fb.reindex(summ.index).fillna(0).astype(int)
    summ["feedback_pct_of_input"] = (100 * fb / vtot).reindex(summ.index).fillna(0).round(2)
    summ.to_csv(out / "vpn_summary.csv")
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
