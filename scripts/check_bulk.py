"""Check the downloaded bulk files against neuPrint, using the Giant Fiber (DNp01).

Run after scripts/download_data.py and scripts/dnp01_inputs.py / dnp01_outputs.py / dnp01_nt.py
(it reuses their cached neuPrint results; no new queries). Prints:
  1. total input synapses onto each GF: bulk (all segments) vs neuPrint's `post` count,
  2. connections from proofread Neurons onto / out of the GF: bulk vs neuPrint, edge by edge,
  3. annotations: bulk `type` and `consensus_nt` vs neuPrint, for the GF's partners,
  4. how the GF's input splits by the partner's bulk `status` (to interpret the
     "-traced-only" variant, which is not downloaded).

Usage: uv run python scripts/check_bulk.py
"""

from __future__ import annotations

import sys

import pandas as pd

from drosophila.connectome.bulk import (
    ANNOTATIONS,
    NEUROTRANSMITTERS,
    RAW_DIR,
    WEIGHTS,
    compare_edge_weights,
    read_bodies,
    read_edges,
)
from drosophila.connectome.cache import cache_path

GF_TYPE = "DNp01"


def main() -> int:
    needed = {
        "gf": cache_path(f"neurons_type={GF_TYPE}"),
        "up": cache_path(f"conn_upstream_of_type={GF_TYPE}"),
        "down": cache_path(f"conn_downstream_of_type={GF_TYPE}"),
        "nt": cache_path(f"nt_partners_of_type={GF_TYPE}"),
    }
    missing = [str(p) for p in needed.values() if not p.exists()] + [
        str(RAW_DIR / f) for f in (WEIGHTS, ANNOTATIONS, NEUROTRANSMITTERS)
        if not (RAW_DIR / f).exists()
    ]  # fmt: skip
    if missing:
        print("Missing inputs (run download_data.py and the dnp01_* scripts first):")
        print("\n".join(f"  {m}" for m in missing))
        return 1

    gf = pd.read_parquet(needed["gf"])
    gf_ids = gf["bodyId"].astype(int).tolist()
    labels = dict(zip(gf["bodyId"], gf["instance"], strict=True))
    np_up = pd.read_parquet(needed["up"])
    np_down = pd.read_parquet(needed["down"])
    np_nt = pd.read_parquet(needed["nt"])

    bulk_in = read_edges(RAW_DIR / WEIGHTS, post=gf_ids)
    bulk_out = read_edges(RAW_DIR / WEIGHTS, pre=gf_ids)

    print("1. Total input synapses onto each GF (all segments)")
    post = gf.set_index("bodyId")["post"]
    for b in gf_ids:
        bulk_total = int(bulk_in.loc[bulk_in["bodyId_post"] == b, "weight"].sum())
        print(f"  {labels[b]}: bulk {bulk_total}, neuPrint post {int(post[b])}")
    print()

    print("2. Connections with proofread Neurons: bulk vs neuPrint (a = bulk, b = neuPrint)")
    neurons_up = set(np_up["bodyId_pre"])
    neurons_down = set(np_down["bodyId_post"])
    cmp_in = compare_edge_weights(
        bulk_in[bulk_in["bodyId_pre"].isin(neurons_up)],
        np_up[["bodyId_pre", "bodyId_post", "weight"]],
    )
    cmp_out = compare_edge_weights(
        bulk_out[bulk_out["bodyId_post"].isin(neurons_down)],
        np_down[["bodyId_pre", "bodyId_post", "weight"]],
    )
    print(f"  inputs : {cmp_in}")
    print(f"  outputs: {cmp_out}")
    print()

    print("3. Annotations of the GF's partners: bulk vs neuPrint")
    ids = sorted(set(np_nt["bodyId"]))
    ann = read_bodies(RAW_DIR / ANNOTATIONS, ids, "bodyId").set_index("bodyId")
    nts = read_bodies(RAW_DIR / NEUROTRANSMITTERS, ids, "body").set_index("body")
    ref = np_nt.set_index("bodyId")
    same_type = (ann["type"].reindex(ref.index).fillna("") == ref["type"].fillna("")).mean()
    same_nt = nts["consensus_nt"].reindex(ref.index).fillna("") == ref["consensusNt"].fillna("")
    print(f"  partners: {len(ref)}; found in bulk annotations: {ann.index.isin(ref.index).sum()}")
    print(f"  same type: {same_type:.1%}; same consensusNt: {same_nt.mean():.1%}")
    if not same_nt.all():
        diff = pd.DataFrame(
            {"bulk": nts["consensus_nt"].reindex(ref.index), "neuprint": ref["consensusNt"]}
        )
        print(diff[~same_nt].head(10).to_string())
    print()

    print("4. GF input by partner status in the bulk annotations")
    status = read_bodies(RAW_DIR / ANNOTATIONS, bulk_in["bodyId_pre"].unique(), "bodyId")
    status = status.set_index("bodyId")["status"]
    s = bulk_in["bodyId_pre"].map(status).fillna("(not annotated)")
    by = bulk_in.groupby(s)["weight"].sum().sort_values(ascending=False)
    print((by / by.sum()).rename("frac").to_frame().assign(synapses=by).to_string(
        float_format="{:.3f}".format))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
