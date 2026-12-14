"""M2 input-scaling plan: full-CNS in-degree of the GF vs its inhibitory inputs vs the rest of v1.

Usage: uv run python scripts/m2_indegree.py   (bulk files only; a few minutes)

"Full" in-degree = all incoming synapses in the whole MaleCNS v1.0 connectome (bulk weights
file, minconf 0.5), not just those inside the escape subgraph. Groups: GF (DNp01), the top 17
visual inhibitory input types (data/runs/m2_vpn/inhibitory_inputs_ranked.csv), LC4, LPLC2, and
the rest of v1. Also reports the subgraph in-degree, to show how much each group's input the
subgraph keeps. Output: data/runs/m2_vpn/indegree.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from drosophila.connectome.bulk import RAW_DIR, WEIGHTS, read_edges
from drosophila.connectome.cache import REPO_ROOT


def main() -> int:
    sub = REPO_ROOT / "data/processed/escape_subgraph"
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    ranked = pd.read_csv(REPO_ROOT / "data/runs/m2_vpn/inhibitory_inputs_ranked.csv", index_col=0)
    major = set(ranked.index[:17])

    def grp(t):
        if t == "DNp01":
            return "GF (DNp01)"
        if t in major:
            return "top-17 inhibitory types"
        if t in ("LC4", "LPLC2"):
            return t
        return "rest of v1"

    nodes["group"] = nodes.type.map(grp)
    full = read_edges(RAW_DIR / WEIGHTS, post=set(nodes.bodyId))
    nodes["in_full"] = nodes.bodyId.map(full.groupby("bodyId_post").weight.sum()).fillna(0)
    chem = edges[edges.kind == "chemical"]
    nodes["in_sub"] = nodes.bodyId.map(chem.groupby("bodyId_post").weight.sum()).fillna(0)
    nodes["kept_pct"] = 100 * nodes.in_sub / nodes.in_full.replace(0, np.nan)
    nodes.to_csv(REPO_ROOT / "data/runs/m2_vpn/indegree.csv", index=False)

    def q(s, p):
        return s.quantile(p)

    rows = []
    for g, d in nodes.groupby("group"):
        s = d.in_full
        rows.append(
            {
                "group": g,
                "cells": len(d),
                "min": s.min(),
                "p10": q(s, 0.1),
                "median": s.median(),
                "p90": q(s, 0.9),
                "max": s.max(),
                "log10_span_p10_p90": np.log10(q(s, 0.9) / max(q(s, 0.1), 1)),
                "median_kept_in_subgraph_pct": d.kept_pct.median(),
            }
        )
    df = pd.DataFrame(rows).set_index("group")
    order = ["GF (DNp01)", "LC4", "LPLC2", "top-17 inhibitory types", "rest of v1"]
    df = df.reindex([o for o in order if o in df.index])
    pd.set_option("display.width", 250)
    print(df.round(2).to_string())
    allv = nodes[nodes.group != "GF (DNp01)"].in_full
    print(
        f"\nGF in-degree / median of all other v1 cells: "
        f"{nodes[nodes.group == 'GF (DNp01)'].in_full.median() / allv.median():.1f}x"
    )
    print(
        f"v1 cells (excluding GF) with in-degree above the GF's: "
        f"{(allv >= nodes[nodes.group == 'GF (DNp01)'].in_full.min()).sum()}"
    )
    top = nodes.sort_values("in_full", ascending=False).head(10)
    print("\nlargest in-degree cells in v1:")
    print(top[["type", "instance", "in_full", "in_sub"]].to_string(index=False))
    t17 = nodes[nodes.group == "top-17 inhibitory types"].groupby("type").in_full.median()
    print("\nmedian in-degree per top-17 type:")
    print(t17.sort_values().astype(int).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
