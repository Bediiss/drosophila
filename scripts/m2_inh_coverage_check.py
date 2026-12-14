"""M2 sanity check: does v1 hold every direct inhibitory input of the GF (>= 5 synapses)?

Usage: uv run python scripts/m2_inh_coverage_check.py   (bulk files; ~1 min)

From the MaleCNS bulk weights, every presynaptic body of either GF (DNp01, bodies from v1) is
classified by the same sign rule as v1 (ACh +1; GABA, Glu, His -1; other 0; consensus
transmitter from the bulk neurotransmitter file). For connections of >= 5 synapses (v1's
threshold, per pre -> GF pair), the inhibitory ones are compared with v1's inhibitory GF
inputs. Also reported: inhibitory synapses onto the GF below the threshold, and sign-0 input
(unclear or modulatory) that could hide inhibition.
"""

from __future__ import annotations

import pandas as pd

from drosophila.connectome.bulk import NEUROTRANSMITTERS, RAW_DIR, WEIGHTS, read_bodies, read_edges
from drosophila.connectome.cache import REPO_ROOT

SIGN = {"acetylcholine": 1, "gaba": -1, "glutamate": -1, "histamine": -1}


def main() -> int:
    nodes = pd.read_parquet(REPO_ROOT / "data/processed/escape_subgraph/nodes.parquet")
    edges = pd.read_parquet(REPO_ROOT / "data/processed/escape_subgraph/edges.parquet")
    gf = set(nodes.query("type == 'DNp01'").bodyId)
    v1_inh = edges[edges.bodyId_post.isin(gf) & (edges.sign == -1) & (edges.kind == "chemical")]
    v1_set = set(v1_inh.bodyId_pre)

    e = read_edges(RAW_DIR / WEIGHTS, post=gf)
    nt = read_bodies(RAW_DIR / NEUROTRANSMITTERS, set(e.bodyId_pre), "body")
    nt = nt.drop_duplicates("body").set_index("body").consensus_nt
    e["nt"] = e.bodyId_pre.map(nt).fillna("none")
    e["sign"] = e.nt.map(SIGN).fillna(0).astype(int)
    total = e.weight.sum()
    strong = e[e.weight >= 5]
    s_inh = strong[strong.sign == -1]
    full_set = set(s_inh.bodyId_pre)
    print(f"GF input synapses (both GFs): {total}")
    print(f"inhibitory, >= 5 per connection: {len(full_set)} cells, {s_inh.weight.sum()} synapses")
    print(f"v1 inhibitory GF inputs:         {len(v1_set)} cells, {v1_inh.weight.sum()} synapses")
    missing = full_set - v1_set
    extra = v1_set - full_set
    print(
        f"in MaleCNS but not v1: {len(missing)} cells, "
        f"{s_inh[s_inh.bodyId_pre.isin(missing)].weight.sum()} synapses"
    )
    print(
        f"in v1 but not inhibitory >= 5 by the bulk rule: {len(extra)} cells "
        f"(sign or transmitter label differs between sources)"
    )
    if missing:
        print(s_inh[s_inh.bodyId_pre.isin(missing)].groupby("nt").weight.sum().to_string())
    weak_inh = e[(e.weight < 5) & (e.sign == -1)].weight.sum()
    print(
        f"inhibitory synapses onto the GF in connections < 5: {weak_inh} "
        f"({100 * weak_inh / total:.1f}% of all GF input)"
    )
    s0 = e[e.sign == 0].groupby("nt").weight.sum().sort_values(ascending=False)
    print(
        f"sign-0 input onto the GF: {s0.sum()} synapses ({100 * s0.sum() / total:.1f}%), by label:"
    )
    print(s0.head(8).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
