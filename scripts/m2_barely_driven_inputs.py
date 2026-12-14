"""M2: what feeds the GF inhibitory types that LC4/LPLC2 barely reach (no circuit change).

Usage: uv run python scripts/m2_barely_driven_inputs.py [types...]
       (default SAD073 CL038 CL367, the largest of the "barely driven" tier)

For each type: its full-CNS input (bulk weights, all presynaptic bodies) split by source class,
and the share from LC12 and LPC1 (the two large missing VPN types, step 1), LC4/LPLC2, and
other visual neurons, directly (1 hop) and through central-brain intermediates in proportion
to the intermediates' own input (2 hops), as in scripts/m2_vpn_paths.py.
"""

from __future__ import annotations

import sys

import pandas as pd

from drosophila.connectome.bulk import ANNOTATIONS, RAW_DIR, WEIGHTS, read_bodies, read_edges
from drosophila.connectome.cache import REPO_ROOT

VIS = {"visual_projection", "ol_intrinsic", "visual_centrifugal"}


def source(t, sc):
    if t in ("LC12", "LPC1", "LC4", "LPLC2"):
        return t
    if sc in VIS:
        return "other visual"
    if isinstance(sc, str) and "sensory" in sc:
        return "sensory (non-visual)"
    if sc == "cb_intrinsic":
        return "central brain"
    if sc in ("descending_neuron", "ascending_neuron", "vnc_intrinsic"):
        return "DN/AN/VNC"
    if sc is None or (isinstance(sc, float)):
        return "unannotated fragment"
    return "other"


def main() -> int:
    types = sys.argv[1:] or ["SAD073", "CL038", "CL367"]
    nodes = pd.read_parquet(REPO_ROOT / "data/processed/escape_subgraph/nodes.parquet")
    tgt = nodes[nodes.type.isin(types)]
    up = read_edges(RAW_DIR / WEIGHTS, post=set(tgt.bodyId))
    up2 = read_edges(RAW_DIR / WEIGHTS, post=set(up.bodyId_pre))
    ann = read_bodies(RAW_DIR / ANNOTATIONS, set(up.bodyId_pre) | set(up2.bodyId_pre), "bodyId")
    ann = ann.drop_duplicates("bodyId").set_index("bodyId")
    cls = {b: source(ann.type.get(b), ann.superclass.get(b)) for b in set(ann.index)}
    up["src"] = up.bodyId_pre.map(cls).fillna("unannotated fragment")
    up2["src"] = up2.bodyId_pre.map(cls).fillna("unannotated fragment")
    up["ttype"] = up.bodyId_post.map(tgt.set_index("bodyId").type)

    one = up.pivot_table(index="ttype", columns="src", values="weight", aggfunc="sum", fill_value=0)
    one_pct = 100 * one.div(one.sum(axis=1), axis=0)
    pd.set_option("display.width", 250)
    print("Direct input, % of each type's full-CNS input:")
    print(one_pct.round(1).to_string())

    # 2 hops: share of each central-brain intermediate's own input from each source
    sub = up2.pivot_table(
        index="bodyId_post", columns="src", values="weight", aggfunc="sum", fill_value=0
    )
    sub = sub.div(sub.sum(axis=1), axis=0)
    cb = up[up.src == "central brain"]
    rows = []
    for t, d in cb.groupby("ttype"):
        tot = up[up.ttype == t].weight.sum()
        w = d.groupby("bodyId_pre").weight.sum()
        mix = sub.reindex(w.index).fillna(0).mul(w, axis=0).sum() / tot * 100
        rows.append(mix.rename(t))
    two = pd.DataFrame(rows)
    print("\nVia central-brain intermediates (2 hops), % of each type's full-CNS input:")
    print(two.round(1).to_string())
    keys = ["LC12", "LPC1", "LC4", "LPLC2", "other visual", "sensory (non-visual)"]
    summ = pd.DataFrame({k: one_pct.get(k, 0) + two.get(k, 0) for k in keys}).fillna(0)
    print("\n1 + 2 hops combined (%):")
    print(summ.round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
