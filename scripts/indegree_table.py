"""Full-CNS in-degree (total incoming synapses) of every MaleCNS v1.0 neuron.

Usage: uv run python scripts/indegree_table.py   (seconds)

N_in_full = the `post` column of body-stats-male-cns-v1.0-minconf-0.5.feather: all
postsynaptic sites on the body at synapse confidence >= 0.5, whatever the presynaptic body
(annotated neuron or unannotated fragment), with no per-connection threshold. Checked equal,
for all 1,099 escape-subgraph v1 neurons, to the sum of incoming weights in
connectome-weights-male-cns-v1.0-minconf-0.5.feather over all presynaptic bodies (ADR 0005).

Writes data/processed/indegree_male-cns-v1.0.parquet (bodyId, type, superclass, in_full) for
in-degree weight normalisation, and prints in-degree quantiles per superclass group (for N_ref
and N0).
"""

from __future__ import annotations

import pandas as pd
import pyarrow.dataset as ds

from drosophila.connectome.bulk import RAW_DIR
from drosophila.connectome.cache import REPO_ROOT

STATS = "body-stats-male-cns-v1.0-minconf-0.5.feather"
OUT = REPO_ROOT / "data/processed/indegree_male-cns-v1.0.parquet"


def main() -> int:
    t = ds.dataset(str(RAW_DIR / STATS), format="feather").to_table(
        columns=["body", "post", "superclass", "type"]
    )
    df = t.to_pandas().rename(columns={"body": "bodyId", "post": "in_full"})
    df = df.drop_duplicates("bodyId")
    all_bodies = df
    # neurons with a type or superclass, plus every v1 node (3 are untyped orphan fragments)
    nodes = pd.read_parquet(REPO_ROOT / "data/processed/escape_subgraph/nodes.parquet")
    df = df[df.superclass.notna() | df["type"].notna() | df.bodyId.isin(nodes.bodyId)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)

    sc = df.superclass
    groups = {
        "all annotated neurons (with superclass)": sc.notna(),
        "central brain (cb_intrinsic)": sc == "cb_intrinsic",
        "central brain, all cb_* + DN/AN": sc.str.startswith("cb_", na=False)
        | sc.isin(["descending_neuron", "ascending_neuron"]),
        "optic lobe (ol_intrinsic)": sc == "ol_intrinsic",
        "visual projection": sc == "visual_projection",
        "VNC intrinsic": sc == "vnc_intrinsic",
    }
    rows = []
    for name, m in groups.items():
        s = df.loc[m, "in_full"]
        rows.append(
            {
                "group": name,
                "cells": int(m.sum()),
                "p10": s.quantile(0.1),
                "median": s.median(),
                "p90": s.quantile(0.9),
            }
        )
    out = pd.DataFrame(rows).set_index("group")
    pd.set_option("display.width", 200)
    print(out.round(0).to_string())
    missing = set(nodes.bodyId) - set(df.bodyId)
    if missing:
        raise SystemExit(f"{len(missing)} v1 nodes have no in-degree")
    print(f"unannotated bodies (fragments) left out of the table: {len(all_bodies) - len(df)}")
    print(f"wrote {OUT.relative_to(REPO_ROOT)} ({len(df)} neurons; all v1 nodes covered)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
