"""M0 task 4: the Giant Fiber's (DNp01) downstream partners, focusing on the nerve cord (VNC).

Prints:
  1. how DNp01's chemical output splits between brain and VNC,
  2. downstream partner types ranked by synapses inside the VNC,
  3. motor and efferent targets, found by the dataset's `superclass` annotation, not by name,
  4. the classic Giant Fiber system cell types (exact dataset strings, confirmed by query):
     whether each is a direct chemical target, and the PSI -> DLMn second step.

Electrical synapses are NOT in the connectome. Known GF gap-junction targets are documented
in docs/STATUS.md with citations; this script shows only the chemical side.

Writes data/processed/dnp01_outputs_by_type.parquet (ranking by VNC synapses).

Usage: uv run python scripts/dnp01_outputs.py [--refresh] [--top N]
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd
from neuprint import NeuronCriteria as NC
from neuprint import fetch_neurons, fetch_roi_hierarchy, fetch_simple_connections

from drosophila.connectome.cache import REPO_ROOT, cached_frame
from drosophila.connectome.neuprint_client import DATASET, get_client
from drosophila.connectome.partners import roi_weight, summarize_partner_types

GF_TYPE = "DNp01"
PARTNER_COLS = [
    "bodyId", "type", "instance", "somaSide", "superclass", "class", "subclass",
    "exitNerve", "mancType", "status",
]  # fmt: skip
MOTOR_SUPERCLASSES = ["vnc_motor", "vnc_efferent", "efferent_ascending"]
# Classic GF-system types; strings confirmed by querying male-cns:v1.0 on 2026-12-10.
GF_SYSTEM_TYPES = ["TTMn", "PSI", "GFC1", "GFC2", "GFC3", "GFC4", "DLMn a, b", "DLMn c-f"]
DLM_TYPES = ["DLMn a, b", "DLMn c-f"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="ignore the cache and re-query")
    parser.add_argument("--top", type=int, default=25, help="rows of the ranking to print")
    args = parser.parse_args()
    client = get_client()

    # mark_primary=False: otherwise names come back as "LTct*" and match nothing in roiInfo.
    hierarchy = fetch_roi_hierarchy(False, mark_primary=False, format="dict", client=client)
    vnc_rois = sorted(hierarchy["CNS"]["VNC"])
    if not vnc_rois:
        raise RuntimeError("no VNC ROIs found in the ROI hierarchy")

    gf = cached_frame(
        f"neurons_type={GF_TYPE}",
        lambda: fetch_neurons(NC(type=GF_TYPE), client=client)[0],
        refresh=args.refresh,
    )
    labels = {int(b): _gf_label(i) for b, i in zip(gf["bodyId"], gf["instance"], strict=True)}

    def fetch_conn() -> pd.DataFrame:
        df = fetch_simple_connections(NC(type=GF_TYPE), None, client=client)
        df["weight_vnc"] = df["conn_roiInfo"].map(lambda info: roi_weight(info, vnc_rois))
        return df[["bodyId_pre", "bodyId_post", "weight", "weight_vnc", "type_post"]]

    conn = cached_frame(f"conn_downstream_of_type={GF_TYPE}", fetch_conn, refresh=args.refresh)
    partners = cached_frame(
        f"neurons_downstream_of_type={GF_TYPE}",
        lambda: fetch_neurons(NC(bodyId=conn["bodyId_post"].unique().tolist()), client=client)[0][
            PARTNER_COLS
        ],
        refresh=args.refresh,
    )

    print(f"dataset: {DATASET}    focal: {GF_TYPE} {labels}\n")

    # 1. brain vs VNC
    print("Chemical output synapses (to Neurons), brain vs VNC:")
    for body, label in labels.items():
        rows = conn[conn["bodyId_pre"] == body]
        total, vnc = rows["weight"].sum(), rows["weight_vnc"].sum()
        print(f"  {label}: {total} total, {vnc} in VNC ({vnc / total:.1%})")
    print()

    # 2. VNC ranking
    vnc_conn = conn[conn["weight_vnc"] > 0].assign(weight=lambda d: d["weight_vnc"])
    ranking = summarize_partner_types(vnc_conn, partners, labels, direction="downstream")
    print(f"{len(ranking)} downstream types with VNC synapses. Top {args.top}:")
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(ranking.head(args.top).to_string(index=False, float_format="{:.3f}".format))
    print()

    # 3. motor / efferent targets by annotation
    motor = ranking[ranking["superclass"].isin(MOTOR_SUPERCLASSES)]
    print(f"Motor / efferent targets (superclass in {MOTOR_SUPERCLASSES}):")
    print(motor[["rank", "type", "superclass", "n_neurons", "syn_total"]].to_string(index=False))
    print()

    # 4. classic GF system
    direct = conn.groupby("type_post")["weight"].sum()
    print("Classic Giant Fiber system types (chemical synapses from DNp01, all ROIs):")
    for t in GF_SYSTEM_TYPES:
        print(f"  {t:<10} {int(direct.get(t, 0)):>5}")
    psi_to_dlm = cached_frame(
        "conn_PSI_to_DLMn",
        lambda: fetch_simple_connections(NC(type="PSI"), NC(type=DLM_TYPES), client=client)[
            ["bodyId_pre", "bodyId_post", "weight", "type_post"]
        ],
        refresh=args.refresh,
    )
    print("\nPSI -> DLMn (second step of the flight-muscle pathway):")
    print(psi_to_dlm.groupby("type_post")["weight"].agg(["count", "sum"]).to_string())

    out = REPO_ROOT / "data" / "processed" / "dnp01_outputs_by_type.parquet"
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
