"""M0 task 3: rank the Giant Fiber's (DNp01) upstream partners by synapse count.

Prints:
  1. how much of DNp01's input is attributable to named neurons (the rest comes from small
     unproofread fragments with no type),
  2. the exact dataset type strings matching LC4 / LPLC2, so we never assume names,
  3. the top partner types, split by which GF (left/right) they synapse onto and by the
     partner's soma side,
  4. where LC4 and LPLC2 rank,
  5. how many connections and synapses survive a per-connection synapse threshold
     (input for choosing the subgraph threshold in task 6).

Writes the full ranking to data/processed/dnp01_inputs_by_type.parquet.

Usage: uv run python scripts/dnp01_inputs.py [--refresh] [--top N]
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd
from neuprint import NeuronCriteria as NC
from neuprint import fetch_neurons, fetch_simple_connections

from drosophila.connectome.cache import REPO_ROOT, cached_frame
from drosophila.connectome.neuprint_client import DATASET, get_client
from drosophila.connectome.partners import summarize_partner_types, threshold_table

GF_TYPE = "DNp01"
LOOMING_PATTERN = "LC4|LPLC2"  # substring search; exact strings are printed, not assumed
PARTNER_COLS = ["bodyId", "type", "instance", "somaSide", "superclass", "class", "status"]
THRESHOLDS = [1, 2, 3, 5, 10, 20]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="ignore the cache and re-query")
    parser.add_argument("--top", type=int, default=30, help="rows of the ranking to print")
    args = parser.parse_args()
    client = get_client()

    gf = cached_frame(
        f"neurons_type={GF_TYPE}",
        lambda: fetch_neurons(NC(type=GF_TYPE), client=client)[0],
        refresh=args.refresh,
    )
    labels = {int(b): _gf_label(i) for b, i in zip(gf["bodyId"], gf["instance"], strict=True)}

    conn = cached_frame(
        f"conn_upstream_of_type={GF_TYPE}",
        lambda: fetch_simple_connections(None, NC(type=GF_TYPE), client=client)[
            ["bodyId_pre", "bodyId_post", "weight", "type_pre", "instance_pre"]
        ],
        refresh=args.refresh,
    )
    partners = cached_frame(
        f"neurons_upstream_of_type={GF_TYPE}",
        lambda: fetch_neurons(NC(bodyId=conn["bodyId_pre"].unique().tolist()), client=client)[0][
            PARTNER_COLS
        ],
        refresh=args.refresh,
    )
    looming_types = cached_frame(
        "types_matching_looming",
        lambda: client.fetch_custom(
            f"MATCH (n:Neuron) WHERE n.type =~ '.*({LOOMING_PATTERN}).*' "
            "RETURN n.type AS type, count(*) AS n_neurons ORDER BY type"
        ),
        refresh=args.refresh,
    )

    print(f"dataset: {DATASET}    focal: {GF_TYPE} {labels}\n")

    # 1. coverage
    gf_post = gf.set_index("bodyId")["post"]
    attributed = conn.groupby("bodyId_post")["weight"].sum()
    print("Input attributable to Neurons (the rest is from untyped fragments):")
    for body, label in labels.items():
        a, total = attributed.get(body, 0), gf_post[body]
        print(f"  {label}: {a} of {total} input synapses ({a / total:.1%})")
    print()

    # 2. exact type strings
    print(f"Dataset types matching /{LOOMING_PATTERN}/:")
    print(looming_types.to_string(index=False), "\n")

    # 3. ranking
    ranking = summarize_partner_types(conn, partners, labels, direction="upstream")
    print(
        f"{len(ranking)} upstream partner types, {conn['bodyId_pre'].nunique()} neurons. "
        f"Top {args.top}:"
    )
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(ranking.head(args.top).to_string(index=False, float_format="{:.3f}".format))
    print()

    # 4. where the looming types rank
    hits = ranking[ranking["type"].isin(looming_types["type"])]
    print("Looming-type ranks:")
    print(hits[["rank", "type", "n_neurons", "syn_total", "frac"]].to_string(index=False))
    print()

    # 5. threshold sensitivity
    print("Per-connection synapse threshold (neuron -> GF connections):")
    print(threshold_table(conn["weight"], THRESHOLDS).to_string(index=False))

    out = REPO_ROOT / "data" / "processed" / "dnp01_inputs_by_type.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    ranking.to_parquet(out)
    print(f"\nwrote {out.relative_to(REPO_ROOT)}")
    return 0


def _gf_label(instance: str) -> str:
    """'DNp01(GF)_R' -> 'GF_R'. Falls back to the instance string if there is no side suffix."""
    side = instance.rsplit("_", 1)[-1] if "_" in instance else ""
    return f"GF_{side}" if side in {"L", "R"} else instance


if __name__ == "__main__":
    sys.exit(main())
