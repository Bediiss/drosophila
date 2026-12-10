"""M0 task 5: compare the neurotransmitter (NT) columns across the Giant Fiber's partners.

Uses the DNp01 upstream and downstream connections cached by scripts/dnp01_inputs.py and
scripts/dnp01_outputs.py (run those first). Prints:
  1. NT labels and confidence for DNp01 itself,
  2. how often predictedNt / celltypePredictedNt / consensusNt agree,
  3. the confidence distribution, overall and for neurons whose consensusNt is "unclear",
  4. the GF's input and output synapses grouped by the partner's consensusNt,
  5. the "unclear" partners that carry the most synapses (candidates for literature
     overrides), and the NT labels of the key escape-circuit types.

Usage: uv run python scripts/dnp01_nt.py [--refresh]
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd
from neuprint import NeuronCriteria as NC
from neuprint import fetch_neurons

from drosophila.connectome.cache import cache_path, cached_frame
from drosophila.connectome.neuprint_client import DATASET, get_client
from drosophila.connectome.nt import (
    NT_CONFIDENCE_COLUMNS,
    NT_LABEL_COLUMNS,
    UNCLEAR,
    column_agreement,
    synapses_by_label,
)

GF_TYPE = "DNp01"
KEY_TYPES = ["DNp01", "LC4", "LPLC2", "DNp70", "PVLP122", "SAD064", "SAD073", "JO-B1_a",
             "TTMn", "PSI", "GFC1", "GFC2", "GFC3", "GFC4", "IN06B008"]  # fmt: skip
NT_COLS = ["bodyId", "type", "superclass", *NT_LABEL_COLUMNS, *NT_CONFIDENCE_COLUMNS]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="ignore the cache and re-query")
    args = parser.parse_args()

    up_path = cache_path(f"conn_upstream_of_type={GF_TYPE}")
    down_path = cache_path(f"conn_downstream_of_type={GF_TYPE}")
    if not (up_path.exists() and down_path.exists()):
        print("Run scripts/dnp01_inputs.py and scripts/dnp01_outputs.py first.")
        return 1
    up, down = pd.read_parquet(up_path), pd.read_parquet(down_path)

    client = get_client()
    ids = sorted(set(up["bodyId_pre"]) | set(down["bodyId_post"]) | set(up["bodyId_post"]))
    neurons = cached_frame(
        f"nt_partners_of_type={GF_TYPE}",
        lambda: fetch_neurons(NC(bodyId=ids), client=client)[0][NT_COLS],
        refresh=args.refresh,
    )
    partners = neurons[neurons["type"] != GF_TYPE]
    wide = {"display.width": 200, "display.max_columns": None}

    print(f"dataset: {DATASET}    {len(partners)} partner neurons of {GF_TYPE}\n")

    print(f"1. {GF_TYPE} itself:")
    with pd.option_context(*sum(wide.items(), ())):
        print(neurons[neurons["type"] == GF_TYPE].to_string(index=False), "\n")

    print("2. Agreement between NT label columns (partner neurons):")
    print(column_agreement(partners).to_string(index=False, float_format="{:.3f}".format))
    print("\nrows: celltypePredictedNt, columns: consensusNt")
    with pd.option_context(*sum(wide.items(), ())):
        print(pd.crosstab(partners["celltypePredictedNt"], partners["consensusNt"]), "\n")

    print("3. Confidence (celltypePredictedNtConfidence):")
    conf = partners["celltypePredictedNtConfidence"]
    unclear = partners["consensusNt"] == UNCLEAR
    print(pd.DataFrame({"all": conf.describe(), "consensus unclear": conf[unclear].describe()})
          .to_string(float_format="{:.3f}".format))  # fmt: skip
    for cut in (0.5, 0.7, 0.9):
        print(f"  neurons below {cut}: {(conf < cut).sum()} ({(conf < cut).mean():.1%})")
    print()

    print("4. GF synapses by partner consensusNt ('missing' = GF<->GF, DNp01 is not a partner)")
    print("  inputs (partner -> GF):")
    print(synapses_by_label(up, partners, "bodyId_pre", "consensusNt")
          .to_string(index=False, float_format="{:.3f}".format))  # fmt: skip
    print("  outputs (GF -> partner):")
    print(synapses_by_label(down, partners, "bodyId_post", "consensusNt")
          .to_string(index=False, float_format="{:.3f}".format))  # fmt: skip
    print()

    print("5. Partner types with consensusNt 'unclear', by synapses with the GF:")
    up_by_partner = up.rename(columns={"bodyId_pre": "bodyId"})
    down_by_partner = down.rename(columns={"bodyId_post": "bodyId"})
    syn = pd.concat([up_by_partner, down_by_partner]).groupby("bodyId")["weight"].sum()
    u = partners[unclear].assign(syn_with_gf=lambda d: d["bodyId"].map(syn))
    u = u.groupby("type", dropna=False).agg(
        n=("bodyId", "size"),
        syn_with_gf=("syn_with_gf", "sum"),
        celltypePredictedNt=("celltypePredictedNt", "first"),
        conf=("celltypePredictedNtConfidence", "first"),
    )
    print(u.sort_values("syn_with_gf", ascending=False).head(15)
          .to_string(float_format="{:.3f}".format))  # fmt: skip
    print("\nKey escape-circuit types:")
    key = neurons[neurons["type"].isin(KEY_TYPES)].drop_duplicates("type")
    key = key.set_index("type").loc[[t for t in KEY_TYPES if t in set(key["type"])]]
    print(key[["celltypePredictedNt", "celltypePredictedNtConfidence", "consensusNt"]]
          .to_string(float_format="{:.3f}".format))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
